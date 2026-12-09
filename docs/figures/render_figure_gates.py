"""
Renders the gate-distribution figure for paper 6.2: what the trained L64 D=512
gated trunk did with its gates.

Left: histogram of the 1,722 innovation skip gates (softplus values, log axis).
Right: three small multiples over the target layer, one series each so that no
panel carries two scales: the summed innovation-gate mass entering the layer,
the embedding skip gate, and the residual scalar alpha.

Data: docs/figures/gates_L64.json, written by tools/extract_gate_stats.py from
the trunk's latest.pt (step 15,000). Layers are 1-indexed as TensorBoard labels
them.

Run from anywhere:

    python docs/figures/render_figure_gates.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "gates_L64.json"
OUT_PNG = HERE / "figure_gates_L64.png"
OUT_PDF = HERE / "figure_gates_L64.pdf"

BLUE, ORANGE, GREY = "#1f77b4", "#ff7f0e", "#7f7f7f"   # the paper's three series colours, fixed order
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"


def main():
    d = json.loads(DATA.read_text(encoding="utf-8"))["trunk"]
    s = d["summary"]
    per = s["per_layer"]
    layers = np.array([p["layer"] for p in per])
    mass = np.array([p["innov_mass"] for p in per])
    emb = np.array([np.nan if p["emb_gate"] is None else p["emb_gate"] for p in per])
    alpha = np.array([np.nan if p["alpha"] is None else p["alpha"] for p in per])
    innov = np.array(s["innov_values_sp"])

    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.35], hspace=0.12, wspace=0.28)
    ax_h = fig.add_subplot(gs[:, 0])
    ax_m = fig.add_subplot(gs[0, 1])
    ax_e = fig.add_subplot(gs[1, 1], sharex=ax_m)
    ax_a = fig.add_subplot(gs[2, 1], sharex=ax_m)

    for ax in (ax_h, ax_m, ax_e, ax_a):
        ax.set_axisbelow(True)
        ax.grid(True, color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=INK, labelsize=9)

    # (a) histogram, log-spaced bins
    lo = max(innov.min(), 1e-7)
    bins = np.logspace(np.log10(lo), np.log10(innov.max() * 1.05), 40)
    ax_h.hist(innov, bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
    ax_h.set_xscale("log")
    ax_h.axvline(0.5, color=INK, linewidth=1.6, linestyle=(0, (4, 2)), zorder=3)
    ax_h.text(0.5, ax_h.get_ylim()[1] * 0.97, " init 0.5", color=INK, fontsize=9, va="top", ha="left")
    ax_h.set_xlabel("innovation skip gate (softplus value)", color=INK, fontsize=10)
    ax_h.set_ylabel("gates", color=INK, fontsize=10)
    f01, f15 = s["innov_sp"]["frac_lt_0.1"], s["innov_sp"]["frac_gt_1.5"]
    ax_h.set_title(f"(a) {len(innov):,} innovation gates: {f01:.0%} below 0.1, {f15:.0%} above 1.5",
                   color=INK, fontsize=10, loc="left")

    # (b) small multiples over the target layer
    common = dict(linewidth=1.8, marker="o", markersize=2.8)
    ax_m.plot(layers, mass, color=BLUE, **common)
    ax_m.set_ylabel("innovation-gate\nmass into layer", color=INK, fontsize=9)
    ax_m.set_title("(b) per target layer, L64 D=512 trunk", color=INK, fontsize=10, loc="left")
    ax_e.plot(layers, emb, color=ORANGE, **common)
    ax_e.set_ylabel("embedding\nskip gate", color=INK, fontsize=9)
    ax_a.plot(layers, np.clip(alpha, 1e-3, None), color=GREY, **common)
    ax_a.set_yscale("log")
    ax_a.set_ylim(8e-4, 3)
    ax_a.set_yticks([1e-3, 1e-2, 1e-1, 1])
    ax_a.set_yticklabels(["0.001", "0.01", "0.1", "1"])
    ax_a.set_ylabel("residual scalar\nalpha (log)", color=INK, fontsize=9)
    ax_a.set_xlabel("target layer", color=INK, fontsize=10)
    ax_a.set_xticks([2, 10, 20, 30, 40, 50, 60, 64])
    for ax in (ax_m, ax_e):
        plt.setp(ax.get_xticklabels(), visible=False)
    ref = dict(color=INK, linewidth=1.2, linestyle=(0, (4, 2)), zorder=3)
    n_src = np.array([p["n_sources"] for p in per])
    ax_m.plot(layers, 0.5 * n_src, **ref)            # mass at initialization: 0.5 per source
    for ax in (ax_e, ax_a):
        ax.axhline(0.5, **ref)                       # the initial gate value

    fig.savefig(OUT_PNG, dpi=160, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print("Wrote", OUT_PNG)
    print("Wrote", OUT_PDF)


if __name__ == "__main__":
    main()
