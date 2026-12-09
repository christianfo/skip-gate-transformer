"""
Renders the TriviaQA topology-vs-width figure for the paper.

Three configurations at L ∈ {64, 96}, WikiText-103 pretrain → TriviaQA rc:
  - Vanilla D=512        (baseline)
  - Gated D=512 (ours)   (skip-gate intervention)
  - Vanilla D=768        (50% width increase)

Notable: at L=64 widening to D=768 *hurts* on TriviaQA (vanilla D=768 < vanilla
D=512), the reverse of what SQuAD shows; at L=96 it helps. The gated advantage
over vanilla D=512 grows with depth (+3.17 pp at L=64, +14.04 pp at L=96); over
vanilla D=768 it is +11.23 and +2.99 pp.

Both D=768 values are hardcoded below (they sit in their own section of
eval_results.md, not in the depth table this script parses).

Run from anywhere:

    python docs/figures/render_figure_triviaqa.py

Outputs PNG + PDF to docs/figures/. Rendering logic lives in render_grouped_bar.py.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_md_parser import parse_table_by_anchor  # noqa: E402
from render_grouped_bar import render              # noqa: E402


OUT_PNG = HERE / "figure_triviaqa_topology_vs_width.png"
OUT_PDF = HERE / "figure_triviaqa_topology_vs_width.pdf"

DEPTHS = [64, 96]

# Vanilla D=768 F1 at each depth. None → hatched "not run" placeholder.
# Hardcoded because the D=768 rows live in their own single-row sections rather
# than in the depth table this script parses — so they do NOT follow
# eval_results.md automatically. Source: "### L64 D=768, canonical (limit=3000,
# answerable-only, ~1629 scored)", scored at the final checkpoint: L64 2026-09-20,
# L96 2026-10-14 (backlog 24).
V768_F1 = {64: 37.52, 96: 49.15}

# Parameter annotations — architectural derivations, hardcoded.
PARAM_LABELS = {
    "V512": {64: "(baseline)", 96: "(baseline)"},
    "G512": {64: "+2,873\nparams", 96: "+5,184\nparams"},
    "V768": {64: "+265 M\nparams", 96: "+391 M\nparams"},
}


def load_data():
    depth = parse_table_by_anchor(
        anchor="### Depth-scaling on TriviaQA (canonical methodology)",
        columns=["L", "Vanilla F1", "Gated F1"],
    )
    data = {}
    for L in DEPTHS:
        if L not in depth:
            raise RuntimeError(
                f"L={L} missing from TriviaQA depth-scaling table in eval_results.md"
            )
        data[L] = {
            "V512_F1": depth[L]["Vanilla F1"],
            "G512_F1": depth[L]["Gated F1"],
            "V768_F1": V768_F1[L],
        }
    return data


if __name__ == "__main__":
    data = load_data()
    print("Parsed from docs/eval_results.md:")
    for L in DEPTHS:
        d = data[L]
        v768_str = f"{d['V768_F1']:.2f}" if d["V768_F1"] is not None else "not run"
        print(f"  L={L:3d}: V512={d['V512_F1']:5.2f}  G512={d['G512_F1']:5.2f}  V768={v768_str}")
    render(
        data=data,
        depths=DEPTHS,
        ylabel="TriviaQA rc F1 (%)",
        ylim=(30, 60),
        param_labels=PARAM_LABELS,
        out_png=OUT_PNG,
        out_pdf=OUT_PDF,
    )
