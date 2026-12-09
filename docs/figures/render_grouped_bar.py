"""
Shared renderer for topology-vs-width-vs-depth clustered bar charts.

Each figure script (render_figure1.py, render_figure_triviaqa.py, ...) handles
its own data loading, then calls render() with dataset-specific parameters.

V768_F1 values may be None at any depth; those slots render as hatched
"not run" placeholder stubs automatically.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


V512_COLOR = "#888888"
G512_COLOR = "#1f77b4"
V768_COLOR = "#ff7f0e"
INSIDE_TEXT = "white"


def render(
    data: Dict[int, Dict[str, Optional[float]]],
    depths: List[int],
    ylabel: str,
    ylim: Tuple[float, float],
    param_labels: Dict[str, Dict[int, Optional[str]]],
    out_png: Path,
    out_pdf: Path,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Render and save a topology-vs-width-vs-depth bar chart.

    Args:
        data: {L: {"V512_F1": float, "G512_F1": float, "V768_F1": float|None}}
        depths: ordered list of L values to show (sets number of bar groups)
        ylabel: y-axis label string
        ylim: (lo, hi) y-axis bounds
        param_labels: {series: {L: annotation|None}} where series ∈ {V512, G512, V768}.
            None suppresses the in-bar annotation (use for missing or placeholder bars).
        out_png: output PNG path
        out_pdf: output PDF path
        figsize: figure size in inches. Defaults to (10, 5.2) for ≥3 depth groups
            and (8, 5.2) for ≤2.
    """
    if figsize is None:
        figsize = (10, 5.2) if len(depths) >= 3 else (8, 5.2)

    ylim_lo, ylim_hi = ylim
    v512 = [data[L]["V512_F1"] for L in depths]
    g512 = [data[L]["G512_F1"] for L in depths]
    v768 = [data[L]["V768_F1"] for L in depths]

    x = np.arange(len(depths))
    bar_w = 0.27

    fig, ax = plt.subplots(figsize=figsize)

    # V512 and G512 — always fully populated.
    bars_v512 = ax.bar(x - bar_w, v512, bar_w,
                       color=V512_COLOR, edgecolor="black", linewidth=0.4)
    bars_g512 = ax.bar(x,          g512, bar_w,
                       color=G512_COLOR, edgecolor="black", linewidth=0.4)

    for bars, vals in [(bars_v512, v512), (bars_g512, g512)]:
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    # V768 — solid bar where data exists, hatched stub where None.
    stub_h = (ylim_hi - ylim_lo) * 0.15
    for i, L in enumerate(depths):
        v = v768[i]
        xpos = x[i] + bar_w
        if v is not None:
            ax.bar(xpos, v, bar_w, color=V768_COLOR, edgecolor="black", linewidth=0.4)
            ax.text(xpos, v + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
        else:
            ax.bar(xpos, stub_h, bar_w, bottom=ylim_lo,
                   facecolor="#f0f0f0", edgecolor="#aaaaaa",
                   linewidth=0.8, hatch="////")
            ax.text(xpos, ylim_lo + stub_h + 0.3,
                    "not run", ha="center", va="bottom",
                    fontsize=7.5, color="#888888", style="italic")

    # In-bar parameter annotations (white text, anchored near bar bottom).
    inside_y = ylim_lo + 0.6
    for i, L in enumerate(depths):
        for offset, key in zip([-bar_w, 0, bar_w], ["V512", "G512", "V768"]):
            label = param_labels.get(key, {}).get(L)
            if label is None:
                continue
            ax.text(x[i] + offset, inside_y, label,
                    ha="center", va="bottom", fontsize=9, color=INSIDE_TEXT,
                    linespacing=0.95)

    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(ylim_lo, ylim_hi)
    ax.set_yticks(np.arange(ylim_lo, ylim_hi + 1, 5))
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_xticks(x)
    ax.set_xticklabels([rf"$L={L}$" for L in depths], fontsize=11)
    ax.tick_params(axis="x", length=0)

    # Explicit proxy patches so the legend is always complete, even when
    # a V768 bar is absent or rendered as a placeholder.
    legend_handles = [
        mpatches.Patch(facecolor=V512_COLOR, edgecolor="black", linewidth=0.4,
                       label=r"Vanilla $D{=}512$"),
        mpatches.Patch(facecolor=G512_COLOR, edgecolor="black", linewidth=0.4,
                       label=r"Gated $D{=}512$ (ours)"),
        mpatches.Patch(facecolor=V768_COLOR, edgecolor="black", linewidth=0.4,
                       label=r"Vanilla $D{=}768$"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", framealpha=0.95, fontsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"Wrote {out_png}")
    print(f"Wrote {out_pdf}")
