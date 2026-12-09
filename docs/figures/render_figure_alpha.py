"""
Renders the residual-carry figure for paper 6.1: alpha_j by layer for the gated
D=512 trunks at L in {32, 64, 96}, one panel per depth, with the L64 no-gate
control of 5.5.1 overlaid on the L64 panel.

Data: docs/figures/alpha_profiles.json, written by tools/extract_alpha_profiles.py
from each run's latest.pt (step 15,000). Layers are 1-indexed.

Run from anywhere:

    python docs/figures/render_figure_alpha.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "alpha_profiles.json"
OUT_PNG = HERE / "figure_alpha_profiles.png"
OUT_PDF = HERE / "figure_alpha_profiles.pdf"

BLUE, GREY = "#1f77b4", "#7f7f7f"          # the paper's gated and vanilla series colours
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
FLOOR = 1e-3                                # closed carries are drawn at the floor of the log axis
PANELS = [("gated_L32", "(a) Gated, L=32"),
          ("gated_L64", "(b) Gated, L=64, with the no-gate control"),
          ("gated_L96", "(c) Gated, L=96")]


def main():
    d = json.loads(DATA.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.6), sharey=True)
    ref = dict(color=INK, linewidth=1.0, linestyle=(0, (4, 2)), zorder=1)
    for ax, (key, title) in zip(axes, PANELS):
        r = d[key]
        L = r["L"]
        x = np.arange(1, L + 1)
        y = np.clip(np.array(r["alpha"], dtype=float), FLOOR, None)
        ax.set_axisbelow(True)
        ax.grid(True, color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=INK, labelsize=9)
        if key == "gated_L64":
            c = np.clip(np.array(d["control_L64"]["alpha"], dtype=float), FLOOR, None)
            ax.plot(x, c, color=GREY, marker="D", markersize=2.6, linewidth=1.4,
                    linestyle=(0, (3, 1.5)), label="no gates (control)", zorder=2)
            ax.axhline(1.0, **ref)
            ax.text(L + 0.6, 1.0, "init 1.0", color=INK, fontsize=8, va="center")
        ax.plot(x, y, color=BLUE, marker="o", markersize=2.8, linewidth=1.6, label="gated", zorder=3)
        ax.axhline(0.5, **ref)
        ax.text(L + 0.6, 0.5, "init 0.5", color=INK, fontsize=8, va="center")
        ax.set_yscale("log")
        ax.set_ylim(FLOOR * 0.8, 40)
        ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10])
        ax.set_yticklabels(["0.001", "0.01", "0.1", "1", "10"])
        ax.set_xlim(0.5, L + 0.5)
        step = {32: 4, 64: 8, 96: 12}[L]
        ax.set_xticks([1] + list(range(step, L + 1, step)))
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        if key == "gated_L64":
            ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=8.5)
    axes[1].set_ylabel("residual carry alpha_j (log; below 0.001 drawn at 0.001)", color=INK, fontsize=9)
    axes[2].set_xlabel("layer j", color=INK, fontsize=10)
    fig.tight_layout(h_pad=1.0)
    fig.savefig(OUT_PNG, dpi=160, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print("Wrote", OUT_PNG)
    print("Wrote", OUT_PDF)


if __name__ == "__main__":
    main()
