"""
Renders the HotpotQA topology-vs-width figure for the paper.

Three configurations at L in {64, 96}, WikiText-103 pretrain -> HotpotQA distractor:
  - Vanilla D=512        (baseline)
  - Gated D=512 (ours)   (skip-gate intervention)
  - Vanilla D=768        (50% width increase)

Unlike TriviaQA, nothing moves with depth here: the gated gain is about 5 pp at
both depths and the wider baseline trails gated D=512 at both (by 2.47 pp at L=64,
5.28 pp at L=96). Absolute F1 sits at SQuAD's level, so this is the cross-task
figure whose numbers are easiest to read.

All three series are parsed from the HotpotQA depth table in docs/eval_results.md;
nothing is hardcoded except the parameter annotations.

Run from anywhere:

    python docs/figures/render_figure_hotpotqa.py

Outputs PNG + PDF to docs/figures/. Rendering logic lives in render_grouped_bar.py.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_md_parser import parse_table_by_anchor  # noqa: E402
from render_grouped_bar import render              # noqa: E402


OUT_PNG = HERE / "figure_hotpotqa_topology_vs_width.png"
OUT_PDF = HERE / "figure_hotpotqa_topology_vs_width.pdf"

DEPTHS = [64, 96]

ANCHOR = "### Depth-scaling and topology vs. width on HotpotQA (canonical methodology, 2026-10-13)"

# Parameter annotations - architectural derivations, hardcoded.
PARAM_LABELS = {
    "V512": {64: "(baseline)", 96: "(baseline)"},
    "G512": {64: "+2,873\nparams", 96: "+5,184\nparams"},
    "V768": {64: "+265 M\nparams", 96: "+391 M\nparams"},
}


def load_data():
    depth = parse_table_by_anchor(
        anchor=ANCHOR,
        columns=["L", "Vanilla F1", "Gated F1", "Vanilla D=768 F1"],
    )
    data = {}
    for L in DEPTHS:
        if L not in depth:
            raise RuntimeError(
                f"L={L} missing from the HotpotQA depth table in eval_results.md"
            )
        data[L] = {
            "V512_F1": depth[L]["Vanilla F1"],
            "G512_F1": depth[L]["Gated F1"],
            "V768_F1": depth[L]["Vanilla D=768 F1"],
        }
    return data


if __name__ == "__main__":
    data = load_data()
    print("Parsed from docs/eval_results.md:")
    for L in DEPTHS:
        d = data[L]
        print(f"  L={L:3d}: V512={d['V512_F1']:5.2f}  G512={d['G512_F1']:5.2f}  V768={d['V768_F1']:5.2f}")
    render(
        data=data,
        depths=DEPTHS,
        ylabel="HotpotQA distractor F1 (%)",
        ylim=(50, 70),
        param_labels=PARAM_LABELS,
        out_png=OUT_PNG,
        out_pdf=OUT_PDF,
    )
