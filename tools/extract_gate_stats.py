"""Gate and residual-scalar statistics of the L64 D=512 gated trunk and its
three fine-tunes, read from the checkpoints. Source of paper 6.2 / 6.3 and of
docs/figures/figure_gates_L64.png (via docs/figures/render_figure_gates.py).

    python tools/extract_gate_stats.py [--output-dir DIR] [--out docs/figures/gates_L64.json]

--output-dir defaults to $OUTPUT_DIR, else the local Drive mount. Each
checkpoint's latest.pt (step 15,000) is loaded once. Layers are reported
1-indexed, as the paper and TensorBoard label them; "target layer" i receives
gates from the embedding (first entry of its gate tensor) and from the
innovations at distances 2..R (the rest, in source order).
"""
import argparse, json, os
from pathlib import Path

import torch
import torch.nn.functional as F

DEFAULT_ROOT = os.environ.get("OUTPUT_DIR", r"G:\My Drive\skip_gate_transformer_outputs")
RUNS = {
    "trunk":    "wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5",
    "squad":    "squad1_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103",
    "triviaqa": "triviaqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103",
    "hotpotqa": "hotpotqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103",
}


def load(root: Path, name: str) -> dict:
    p = root / name / "latest.pt"
    print(f"loading {p} ...", flush=True)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    cfg = ck.get("config", {})
    L, R = int(cfg["n_layer"]), int(cfg["max_router_skip"])
    assert cfg.get("skip_pattern", "contiguous") == "contiguous" and not cfg.get("no_residual", False)
    gates, alphas = {}, {}
    for i in range(L):
        g = sd.get(f"layer_gate_weights.{i}")
        if g is None or g.numel() == 0:
            continue
        n_innov = (i - 1) - max(0, i - R)       # contiguous pattern, minimum distance 2
        n_emb = 1 if i >= 1 else 0              # the embedding reaches every layer from the second
        assert g.numel() == n_innov + n_emb, (i, g.numel(), n_innov, n_emb)
        g = g.float()
        emb, innov = (g[0], g[1:]) if n_emb else (None, g)
        gates[i] = {"emb_raw": None if emb is None else emb.item(), "innov_raw": innov.tolist()}
        a = sd.get(f"residual_scale.{i}")
        alphas[i] = None if a is None else a.float().item()
    print(f"  step={ck.get('step')}  L={L} R={R}  gated layers={len(gates)}", flush=True)
    return {"step": ck.get("step"), "L": L, "R": R, "gates": gates, "alpha_raw": alphas}


def summarize(run: dict) -> dict:
    innov = torch.tensor([v for g in run["gates"].values() for v in g["innov_raw"]])
    emb = torch.tensor([g["emb_raw"] for g in run["gates"].values() if g["emb_raw"] is not None])
    allg = torch.cat([innov, emb])
    s_in, s_emb, s_all = F.softplus(innov), F.softplus(emb), F.softplus(allg)
    out = {
        "n_innov": innov.numel(), "n_emb": emb.numel(), "n_all": allg.numel(),
        "all_raw": {"min": allg.min().item(), "max": allg.max().item(), "mean": allg.mean().item(), "std": allg.std().item()},
        "all_sp": {"min": s_all.min().item(), "max": s_all.max().item(), "median": s_all.median().item()},
        "innov_sp": {"min": s_in.min().item(), "max": s_in.max().item(), "median": s_in.median().item(),
                     "frac_lt_0.1": (s_in < 0.1).float().mean().item(), "frac_lt_0.25": (s_in < 0.25).float().mean().item(),
                     "frac_gt_1.5": (s_in > 1.5).float().mean().item(), "frac_gt_1.0": (s_in > 1.0).float().mean().item()},
        "emb_sp": {"min": s_emb.min().item(), "max": s_emb.max().item(), "median": s_emb.median().item(),
                   "frac_gt_1.5": (s_emb > 1.5).float().mean().item()},
        "per_layer": [],
        "innov_values_sp": [round(v, 7) for v in s_in.tolist()],
        "emb_values_sp": [round(v, 6) for v in s_emb.tolist()],
    }
    for i in sorted(run["gates"]):
        g = run["gates"][i]
        si = F.softplus(torch.tensor(g["innov_raw"]))
        a = run["alpha_raw"].get(i)
        empty = si.numel() == 0
        out["per_layer"].append({
            "layer": i + 1, "n_sources": si.numel(),
            "innov_mass": si.sum().item(),
            "innov_mean": None if empty else si.mean().item(),
            "innov_max": None if empty else si.max().item(),
            "emb_gate": None if g["emb_raw"] is None else F.softplus(torch.tensor(g["emb_raw"])).item(),
            "alpha": None if a is None else F.softplus(torch.tensor(a)).item(),
        })
    return out


def motion(ft: dict, trunk: dict) -> dict:
    d = []
    for i, g in ft["gates"].items():
        t = trunk["gates"][i]
        if g["emb_raw"] is not None:
            d.append(g["emb_raw"] - t["emb_raw"])
        d += [a - b for a, b in zip(g["innov_raw"], t["innov_raw"])]
    d = torch.tensor(d).abs()
    ra = torch.tensor([ft["alpha_raw"][i] - trunk["alpha_raw"][i] for i in ft["alpha_raw"] if ft["alpha_raw"][i] is not None]).abs()
    return {"gate_abs_delta_mean": d.mean().item(), "gate_abs_delta_median": d.median().item(), "gate_abs_delta_max": d.max().item(),
            "frac_moved_gt_0.05": (d > 0.05).float().mean().item(), "frac_moved_gt_0.1": (d > 0.1).float().mean().item(),
            "alpha_abs_delta_mean": ra.mean().item(), "alpha_abs_delta_max": ra.max().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "figures" / "gates_L64.json"))
    args = ap.parse_args()
    root = Path(args.output_dir)
    runs = {k: load(root, v) for k, v in RUNS.items()}
    result = {k: {"run": RUNS[k], "step": r["step"], "summary": summarize(r)} for k, r in runs.items()}
    for k in ("squad", "triviaqa", "hotpotqa"):
        result[k]["motion_vs_trunk"] = motion(runs[k], runs["trunk"])
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("wrote", args.out)
    t = result["trunk"]["summary"]
    print("trunk gates:", t["n_all"], "raw", {k: round(v, 3) for k, v in t["all_raw"].items()})
    print("innovation gates (softplus):", {k: round(v, 3) for k, v in t["innov_sp"].items()})
    print("embedding gates (softplus):", {k: round(v, 3) for k, v in t["emb_sp"].items()})
    for k in ("squad", "triviaqa", "hotpotqa"):
        print(k, {kk: round(v, 3) for kk, v in result[k]["motion_vs_trunk"].items()})


if __name__ == "__main__":
    main()
