"""Residual-carry profiles for paper 6.1: alpha_j by layer for the three gated D=512
trunks and the L64 no-gate control, read from their final checkpoints. Source of
docs/figures/alpha_profiles.json, drawn by docs/figures/render_figure_alpha.py.

    python tools/extract_alpha_profiles.py [--output-dir DIR] [--out docs/figures/alpha_profiles.json]

--output-dir defaults to $OUTPUT_DIR, else the local Drive mount. Checkpoints are
memory-mapped, so only the residual scalars are read. Layers are 1-indexed, as the
paper and TensorBoard label them.
"""
import argparse, json, os
from pathlib import Path

import torch
import torch.nn.functional as F

DEFAULT_ROOT = os.environ.get("OUTPUT_DIR", r"G:\My Drive\skip_gate_transformer_outputs")
RUNS = {
    "gated_L32": "wikitext-103_gpt_L32_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5",
    "gated_L64": "wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5",
    "gated_L96": "wikitext-103_gpt_L96_H8_emb512_steps15000_skip64-shock0.5-rlr50.0_lres0.5",
    "control_L64": "wikitext-103_gpt_L64_H8_emb512_steps15000_lres-rlr50.0",
}


def load(root: Path, name: str) -> dict:
    p = root / name / "latest.pt"
    print(f"loading {p} ...", flush=True)
    ck = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    cfg = ck.get("config", {})
    L = int(cfg["n_layer"])
    alpha = []
    for i in range(L):
        a = sd.get(f"residual_scale.{i}")
        alpha.append(None if a is None else F.softplus(a.float()).item())
    assert all(a is not None for a in alpha), f"{name}: residual scalars missing"
    out = {
        "run": name, "step": ck.get("step"), "L": L,
        "max_skip": int(cfg.get("max_router_skip", 0)),
        "init_residual_scale": cfg.get("init_residual_scale"),
        "alpha": alpha,
    }
    print(f"  step={out['step']}  L={L}  max_skip={out['max_skip']}  init={out['init_residual_scale']}  "
          f"median={sorted(alpha)[L // 2]:.4f}  below0.1={sum(a < 0.1 for a in alpha)}/{L}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "figures" / "alpha_profiles.json"))
    args = ap.parse_args()
    root = Path(args.output_dir)
    result = {key: load(root, name) for key, name in RUNS.items()}
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
