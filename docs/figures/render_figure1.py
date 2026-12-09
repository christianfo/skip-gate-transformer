"""
Renders Figure 1 (SQuAD: topology vs. width vs. depth) for the paper.

Three configurations at L ∈ {32, 64, 96}, WikiText-103 pretrain → SQuAD 1.1:
  - Vanilla D=512        (baseline)
  - Gated D=512 (ours)   (skip-gate intervention)
  - Vanilla D=768        (50% width increase)

Run from anywhere:

    python docs/figures/render_figure1.py

Outputs PNG + PDF to docs/figures/. Rendering logic lives in render_grouped_bar.py.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_md_parser import parse_table_by_anchor  # noqa: E402
from render_grouped_bar import render              # noqa: E402


OUT_PNG = HERE / "figure1_topology_vs_width.png"
OUT_PDF = HERE / "figure1_topology_vs_width.pdf"

DEPTHS = [32, 64, 96]

# Parameter annotations — architectural derivations, hardcoded.
# Update if the model spec (L, S_w, D) changes.
PARAM_LABELS = {
    "V512": {32: "(baseline)", 64: "(baseline)", 96: "(baseline)"},
    "G512": {32: "+1,497\nparams",   64: "+2,873\nparams", 96: "+5,184\nparams"},
    "V768": {32: "+139 M\nparams", 64: "+265 M\nparams", 96: "+391 M\nparams"},
}


def load_data():
    depth = parse_table_by_anchor(
        anchor="### Depth-scaling summary at D=512",
        columns=["L", "Vanilla F1", "Gated F1"],
    )
    topo = parse_table_by_anchor(
        anchor="### Topology vs Width (D=512 gated vs D=768 vanilla, limit=1000)",
        columns=["L", "Vanilla D=768 F1"],
    )
    data = {}
    for L in DEPTHS:
        if L not in depth or L not in topo:
            raise RuntimeError(
                f"L={L} missing from one of the source tables in eval_results.md"
            )
        data[L] = {
            "V512_F1": depth[L]["Vanilla F1"],
            "G512_F1": depth[L]["Gated F1"],
            "V768_F1": topo[L]["Vanilla D=768 F1"],
        }
    return data


if __name__ == "__main__":
    data = load_data()
    print("Parsed from docs/eval_results.md:")
    for L in DEPTHS:
        d = data[L]
        print(f"  L={L:3d}: V512={d['V512_F1']:5.2f}  G512={d['G512_F1']:5.2f}  "
              f"V768={d['V768_F1']:5.2f}")
    render(
        data=data,
        depths=DEPTHS,
        ylabel="SQuAD 1.1 F1 (%)",
        ylim=(40, 68),
        param_labels=PARAM_LABELS,
        out_png=OUT_PNG,
        out_pdf=OUT_PDF,
    )
