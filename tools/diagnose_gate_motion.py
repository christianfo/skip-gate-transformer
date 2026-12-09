"""Diagnose whether skip-gate scalars actually moved during training.

Single checkpoint mode (motion = raw - init):
  python tools/diagnose_gate_motion.py <ckpt_or_dir>

Compare mode (motion = ckpt - baseline; the right way to measure fine-tune motion):
  python tools/diagnose_gate_motion.py <finetune_ckpt> --compare <pretrain_ckpt>

Reports, per layer:
  - raw (pre-softplus) min/max/mean/std for layer_gate_weights[i]
  - signed delta from reference (init OR baseline checkpoint)
  - softplus values
  - residual_scale[i] same treatment

Then a global summary: how many scalars moved >threshold, max |delta|, std of
deltas. Sub-1% moved means params are essentially static relative to the
reference.

Resolution mirrors evaluate.py: accepts a .pt file, a directory containing
best.pt / best_loss.pt / latest.pt / ckpt.pt / model.pt, or a name relative
to OUTPUT_DIR / OUT_DIR.

Handles both bare (`layer_gate_weights.0`) and torch.compile-prefixed
(`_orig_mod.layer_gate_weights.0`) state_dict key names.
"""
import argparse
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def resolve_checkpoint(arg_path: str, out_dir: str) -> Path:
    p = Path(arg_path)
    if not p.exists():
        fb = Path(out_dir) / arg_path
        if fb.exists():
            p = fb
        else:
            print(f"[ERROR] Checkpoint not found: {arg_path}")
            sys.exit(1)
    if p.is_dir():
        for cand in ["best.pt", "best_loss.pt", "latest.pt", "ckpt.pt", "model.pt"]:
            if (p / cand).exists():
                return p / cand
        print(f"[ERROR] No checkpoint file in: {p}")
        sys.exit(1)
    return p


def init_raw_value(shock_init: float) -> float:
    if shock_init > 0:
        return math.log(math.exp(shock_init) - 1.0)
    return -5.0


def summarize_tensor(t: torch.Tensor) -> dict:
    f = t.float().flatten()
    return {
        "n": f.numel(),
        "min": f.min().item(),
        "max": f.max().item(),
        "mean": f.mean().item(),
        "std": f.std().item() if f.numel() > 1 else 0.0,
    }


def _strip_compile_prefix(state: dict) -> dict:
    """torch.compile saves params under `_orig_mod.` prefix. Strip it."""
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        return {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v
                for k, v in state.items()}
    return state


def collect_gate_and_residual(state: dict) -> tuple[dict, dict]:
    state = _strip_compile_prefix(state)
    gates, res = {}, {}
    for name, p in state.items():
        if name.startswith("layer_gate_weights."):
            try:
                idx = int(name.split(".")[1])
            except (IndexError, ValueError):
                continue
            gates[idx] = p
        elif name.startswith("residual_scale."):
            try:
                idx = int(name.split(".")[1])
            except (IndexError, ValueError):
                continue
            res[idx] = p
    return gates, res


def load_checkpoint(path: Path) -> tuple[dict, dict]:
    """Returns (state_dict, config_dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    cfg = ckpt.get("config", {}) or {}
    return state, cfg


def report_global(label: str, all_raw: torch.Tensor, all_delta: torch.Tensor,
                  ref_label: str, ref_value, threshold: float):
    abs_delta = all_delta.abs()
    moved = (abs_delta > threshold).sum().item()
    total = all_raw.numel()
    pct = 100.0 * moved / max(total, 1)

    print(f"=== GLOBAL SUMMARY: {label} ===")
    print(f"  Total scalars:                  {total}")
    ref_disp = f"{ref_value:.4f}" if isinstance(ref_value, float) else str(ref_value)
    print(f"  Reference ({ref_label}):       {ref_disp}")
    print(f"  Raw range now:                  [{all_raw.min().item():.4f}, {all_raw.max().item():.4f}]")
    print(f"  Raw mean / std:                 {all_raw.mean().item():.4f} / {all_raw.std().item():.4f}")
    print(f"  |Δ from ref|  mean / median / max: {abs_delta.mean().item():.4f} / {abs_delta.median().item():.4f} / {abs_delta.max().item():.4f}")
    print(f"  Signed Δ      mean:             {all_delta.mean().item():+.4f}")
    print(f"  Scalars with |Δ| > {threshold:.3f}:       {moved} / {total}  ({pct:.1f}%)")
    print()
    return pct, abs_delta.max().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to .pt file or run directory")
    parser.add_argument("--compare", type=str, default=None,
                        help="Baseline checkpoint (typically the pretrain ckpt that fine-tune started from). "
                             "When set, deltas are computed against baseline values instead of init. "
                             "This is the right way to measure motion during fine-tuning.")
    parser.add_argument("--out-dir", type=str,
                        default=os.environ.get("OUTPUT_DIR", os.environ.get("OUT_DIR", "checkpoints")),
                        help="Used when checkpoint arg is a bare run name")
    parser.add_argument("--threshold", type=float, default=0.05,
                        help="|delta| above which a scalar is considered moved (raw units)")
    parser.add_argument("--per-layer", action="store_true",
                        help="Print per-layer breakdown in addition to summary")
    args = parser.parse_args()

    ckpt_path = resolve_checkpoint(args.checkpoint, args.out_dir)
    print(f"Loading: {ckpt_path}")
    state, cfg = load_checkpoint(ckpt_path)

    shock_init = float(cfg.get("shock_init", 0.0))
    init_residual_scale = float(cfg.get("init_residual_scale", 1.0))
    gate_type = cfg.get("gate_type", "?")
    max_skip = cfg.get("max_router_skip", "?")
    n_layer = cfg.get("n_layer", "?")
    n_embd = cfg.get("n_embd", "?")

    gate_init = init_raw_value(shock_init)
    res_init = init_raw_value(init_residual_scale) if init_residual_scale > 0 else -5.0

    print()
    print(f"Config: L={n_layer}  D={n_embd}  max_skip={max_skip}  gate_type={gate_type}")
    print(f"        shock_init={shock_init}  init_residual_scale={init_residual_scale}")
    print(f"        gate raw-init={gate_init:.4f}  (softplus={F.softplus(torch.tensor(gate_init)).item():.4f})")
    print(f"        residual_scale raw-init={res_init:.4f}  (softplus={F.softplus(torch.tensor(res_init)).item():.4f})")
    print()

    gate_layers, res_layers = collect_gate_and_residual(state)

    if not gate_layers:
        print("[WARN] No layer_gate_weights.* found — is this a gated checkpoint?")
        sys.exit(0)

    # Baseline values for --compare
    baseline_gate_layers, baseline_res_layers = {}, {}
    if args.compare:
        baseline_path = resolve_checkpoint(args.compare, args.out_dir)
        print(f"Baseline: {baseline_path}")
        baseline_state, _ = load_checkpoint(baseline_path)
        baseline_gate_layers, baseline_res_layers = collect_gate_and_residual(baseline_state)
        if not baseline_gate_layers:
            print("[WARN] No layer_gate_weights.* in baseline. Falling back to init-based deltas.")
            args.compare = None
        print()

    def per_scalar_delta(layers, baseline_layers, init_val):
        """Return (all_raw, all_delta) flattened across layers.
        delta = current - baseline (if baseline given) else current - init."""
        raws, deltas = [], []
        for idx, t in layers.items():
            if t.numel() == 0:
                continue
            cur = t.float().flatten()
            raws.append(cur)
            if baseline_layers and idx in baseline_layers:
                bsl = baseline_layers[idx].float().flatten()
                if bsl.numel() == cur.numel():
                    deltas.append(cur - bsl)
                    continue
            deltas.append(cur - init_val)
        return torch.cat(raws), torch.cat(deltas)

    # --- Per-layer breakdown ---
    if args.per_layer:
        ref_word = "baseline" if args.compare else "init"
        print(f"Per-layer gate raw values (Δ = raw - {ref_word}):")
        print(f"  {'L':>3}  {'S':>4}  {'raw min':>9}  {'raw max':>9}  {'raw mean':>9}  {'raw std':>9}  {'|Δ| max':>9}  {'sp mean':>9}")
        for idx in sorted(gate_layers.keys()):
            t = gate_layers[idx]
            if t.numel() == 0:
                continue
            s = summarize_tensor(t)
            if args.compare and idx in baseline_gate_layers and baseline_gate_layers[idx].numel() == t.numel():
                ref = baseline_gate_layers[idx].float().flatten()
                delta = (t.float().flatten() - ref).abs()
            else:
                delta = (t.float().flatten() - gate_init).abs()
            sp_mean = F.softplus(t.float()).mean().item()
            print(f"  {idx:>3d}  {s['n']:>4d}  {s['min']:>9.4f}  {s['max']:>9.4f}  {s['mean']:>9.4f}  {s['std']:>9.4f}  {delta.max().item():>9.4f}  {sp_mean:>9.4f}")
        print()

    # --- Global summary: gates ---
    ref_label = f"baseline ckpt" if args.compare else f"init (shock={shock_init})"
    all_raw, all_delta = per_scalar_delta(gate_layers, baseline_gate_layers if args.compare else None, gate_init)
    pct, max_abs = report_global("layer_gate_weights", all_raw, all_delta,
                                 ref_label, "(varies per scalar)" if args.compare else gate_init, args.threshold)

    if pct < 1.0 and max_abs < 5 * args.threshold:
        if args.compare:
            print("  ⚠️  Gates barely moved from the baseline checkpoint.")
            print("      Fine-tune (or this delta) did not update routing. Check Params/LearningRate_Gates in TB:")
            print("      if absent or equal to trunk LR, args.router_lr_multiplier was 1.0 (recipe inheritance bug).")
        else:
            print("  ⚠️  Gates are essentially static from init — likely never trained.")
    elif pct < 10.0:
        print("  Gates moved on a small subset of scalars — sparse routing change.")
    else:
        print("  Gates moved on a substantial fraction.")
    print()

    # --- Global summary: residual_scale ---
    if res_layers:
        ref_label_r = f"baseline ckpt" if args.compare else f"init (res_scale={init_residual_scale})"
        all_raw_r, all_delta_r = per_scalar_delta(res_layers, baseline_res_layers if args.compare else None, res_init)
        report_global("residual_scale", all_raw_r, all_delta_r,
                      ref_label_r, "(varies per scalar)" if args.compare else res_init, args.threshold)
        sp = F.softplus(all_raw_r)
        print(f"  Softplus range now:             [{sp.min().item():.4f}, {sp.max().item():.4f}]")


if __name__ == "__main__":
    main()
