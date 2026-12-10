"""
Print model config, training hyperparameters, and throughput for one or more runs.

Sources:
  - Model config and step: checkpoints/<run>/latest.pt  (local)
  - Throughput and val loss: G:/My Drive/skip_gate_transformer_outputs/<run>  (TensorBoard)

Usage:
    py tools/run_info.py <run_name> [<run_name> ...]
    py tools/run_info.py --select L96 --select D512
    py tools/run_info.py --list
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from analyze_tb import load_scalars

# Prefer $OUTPUT_DIR when the environment sets it (the notebook's bootstrap
# does), so these tools work wherever the runs actually live. The Windows
# Drive mount stays the fallback for a local session.
DEFAULT_TB_DIR = os.environ.get("OUTPUT_DIR", r"G:\My Drive\skip_gate_transformer_outputs")
DEFAULT_CKPT_DIR = "checkpoints"


def gate_count(n_layer, max_skip):
    return sum(min(i, max_skip) for i in range(n_layer))


def parse_config_from_name(run_name):
    """Best-effort parse of arch params encoded in the run name."""
    import re
    cfg = {}
    m = re.search(r'_L(\d+)_', run_name)
    if m: cfg["n_layer"] = int(m.group(1))
    m = re.search(r'_H(\d+)_', run_name)
    if m: cfg["n_head"] = int(m.group(1))
    m = re.search(r'_emb(\d+)_', run_name)
    if m: cfg["n_embd"] = int(m.group(1))
    m = re.search(r'_steps(\d+)', run_name)
    if m: cfg["max_steps"] = int(m.group(1))
    m = re.search(r'_batch(\d+)', run_name)
    cfg["batch_size"] = int(m.group(1)) if m else "64 (default)"
    # n_context not in run name — infer from embd (project convention: bs=embd)
    if "n_embd" in cfg:
        cfg["n_context"] = f"{cfg['n_embd']} (inferred)"
    m = re.search(r'_skip(\d+)', run_name)
    if m:
        cfg["max_router_skip"] = int(m.group(1))
    else:
        cfg["max_router_skip"] = 0
    m = re.search(r'_shock([\d.]+)', run_name)
    if m: cfg["shock_init"] = float(m.group(1))
    m = re.search(r'_rlr([\d.]+)', run_name)
    if m: cfg["gate_lr_ratio"] = float(m.group(1))
    m = re.search(r'_lres([\d.]+)', run_name)
    if m: cfg["learnable_residual"] = True
    if "_from_" in run_name:
        cfg["pretrained_from"] = run_name.split("_from_")[-1]
    return cfg if cfg else None


def load_checkpoint_config(run_name, ckpt_dir):
    path = os.path.join(ckpt_dir, run_name, "latest.pt")
    if not os.path.exists(path):
        return None, None
    try:
        import torch
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        return ckpt.get("config"), ckpt.get("step")
    except Exception as e:
        return None, None


def load_tb_summary(run_name, tb_dir):
    run_dir = os.path.join(tb_dir, run_name)
    if not os.path.isdir(run_dir):
        return {}
    data = load_scalars(run_dir, show_gates=False)

    result = {}

    val = data.get("Loss/val", [])
    if val:
        result["val_loss_final"] = val[-1][1]
        result["val_step_final"] = val[-1][0]
        result["val_loss_best"]  = min(v for _, v in val)

    train = data.get("Loss/train", [])
    if train:
        result["train_loss_final"] = train[-1][1]

    # Profile: use last few data points and average to smooth out spikes
    for tag, key in [
        ("Profile/Forward_ms",  "fwd_ms"),
        ("Profile/Backward_ms", "bwd_ms"),
        ("Profile/Data_ms",     "data_ms"),
        ("Profile/Optimizer_ms","opt_ms"),
    ]:
        series = data.get(tag, [])
        if series:
            tail = series[-min(5, len(series)):]
            result[key] = sum(v for _, v in tail) / len(tail)

    return result


def format_config(cfg, step, run_name=None):
    source = "checkpoint"
    if cfg is None:
        cfg = parse_config_from_name(run_name) if run_name else None
        source = "name"
    if cfg is None:
        return "  [no checkpoint or parseable name]"

    lines = [f"  Config (from {source}):"]
    arch_keys = ["n_layer", "n_embd", "n_head", "n_context", "vocab_size",
                 "dropout", "max_steps", "batch_size"]
    gate_keys  = ["max_router_skip", "gate_type", "learnable_residual", "shock_init",
                  "gate_lr_ratio", "skip_pattern"]
    for k in arch_keys:
        if k in cfg:
            lines.append(f"    {k:30s} = {cfg[k]}")
    gated = cfg.get("max_router_skip", 0) > 0
    lines.append(f"    {'gated':30s} = {gated}")
    if gated:
        for k in gate_keys:
            if k in cfg:
                lines.append(f"    {k:30s} = {cfg[k]}")
        gc = gate_count(cfg.get("n_layer", 0), cfg.get("max_router_skip", 0))
        lines.append(f"    {'total_gates':30s} = {gc}")
    if step is not None:
        lines.append(f"    {'checkpoint_step':30s} = {step}")
    for k in ["dataset", "pretrained_from"]:
        if k in cfg:
            lines.append(f"    {k:30s} = {cfg[k]}")
    return "\n".join(lines)


def format_tb(tb):
    if not tb:
        return "  [no TensorBoard data found]"
    lines = []

    fwd = tb.get("fwd_ms")
    bwd = tb.get("bwd_ms")
    dat = tb.get("data_ms")
    opt = tb.get("opt_ms")
    if any(v is not None for v in [fwd, bwd, dat, opt]):
        total = sum(v for v in [fwd, bwd, dat, opt] if v is not None)
        itps  = 1000.0 / total if total > 0 else None
        lines.append("  Throughput (avg last 5 profile points):")
        if dat  is not None: lines.append(f"    {'Data_ms':20s} = {dat:.1f}")
        if fwd  is not None: lines.append(f"    {'Forward_ms':20s} = {fwd:.1f}")
        if bwd  is not None: lines.append(f"    {'Backward_ms':20s} = {bwd:.1f}")
        if opt  is not None: lines.append(f"    {'Optimizer_ms':20s} = {opt:.1f}")
        lines.append(f"    {'Total_ms':20s} = {total:.1f}")
        if itps is not None: lines.append(f"    {'it/sec':20s} = {itps:.3f}")

    vf = tb.get("val_loss_final")
    vb = tb.get("val_loss_best")
    tf = tb.get("train_loss_final")
    vs = tb.get("val_step_final")
    if vf is not None:
        lines.append("  Loss:")
        lines.append(f"    {'train (final)':20s} = {tf:.4f}" if tf else "")
        lines.append(f"    {'val (final)':20s} = {vf:.4f}  (step {vs})")
        lines.append(f"    {'val (best)':20s} = {vb:.4f}")
        if tf and vf:
            lines.append(f"    {'train-val gap':20s} = {vf - tf:+.4f}")
    return "\n".join(l for l in lines if l)


def list_runs(tb_dir, ckpt_dir):
    tb_runs   = set(os.listdir(tb_dir))   if os.path.isdir(tb_dir)   else set()
    ckpt_runs = set(os.listdir(ckpt_dir)) if os.path.isdir(ckpt_dir) else set()
    all_runs  = sorted(tb_runs | ckpt_runs)
    for r in all_runs:
        has_tb   = "TB" if r in tb_runs   else "  "
        has_ckpt = "CK" if r in ckpt_runs else "  "
        print(f"  [{has_tb}][{has_ckpt}] {r}")


def discover_runs(tb_dir, ckpt_dir):
    runs = set()
    if os.path.isdir(tb_dir):
        runs.update(os.listdir(tb_dir))
    if os.path.isdir(ckpt_dir):
        runs.update(os.listdir(ckpt_dir))
    return sorted(runs)


def filter_runs(runs, selectors):
    lowered = [s.lower() for s in selectors]
    return [r for r in runs if all(sel in r.lower() for sel in lowered)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("runs", nargs="*", help="Run names to inspect")
    p.add_argument("--select", "-s", action="append", default=[],
                   help="Filter discovered runs by substring (repeatable, ANDed)")
    p.add_argument("--list", action="store_true", help="List available runs and exit")
    p.add_argument("--tb-dir",   default=DEFAULT_TB_DIR)
    p.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    args = p.parse_args()

    if args.list:
        list_runs(args.tb_dir, args.ckpt_dir)
        return

    runs = list(args.runs)
    if not runs:
        runs = discover_runs(args.tb_dir, args.ckpt_dir)
    if args.select:
        runs = filter_runs(runs, args.select)

    if not runs:
        print("No runs found. Use --list to see available runs.")
        return

    for run in runs:
        print(f"\n{'='*70}")
        print(f"  {run}")
        print(f"{'='*70}")
        cfg, step = load_checkpoint_config(run, args.ckpt_dir)
        print(format_config(cfg, step, run_name=run))
        tb = load_tb_summary(run, args.tb_dir)
        print(format_tb(tb))

    print()


if __name__ == "__main__":
    main()
