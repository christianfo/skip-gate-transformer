# Figure specs

Rendering specs for paper figures. Each entry has: target placement,
underlying data, visual mockup, axis/styling spec, caption draft, and
rendering notes. Once a figure is rendered to PNG/SVG and committed,
the entry can be marked ✅ but kept for later regeneration.

---

## Figure 1: Topology vs. Width vs. Depth (proposed teaser)

**Target placement.** §1 Introduction, immediately after the empirical-result paragraph (currently line 27). Would push the existing Skip-Gate Architecture diagram from Figure 1 to Figure 2.

**Status.** ✅ rendered — `docs/figures/figure1_topology_vs_width.png` / `.pdf`

**Underlying data.** Parsed from `docs/eval_results.md` by `render_figure1.py` at render time; the parameter labels are hardcoded there (1,497 / 2,873 / 5,184 added parameters, LayerNorm included).

**Visual mockup (ASCII):**

```
 SQuAD F1 (%)
  65 ┤                                                                  ▓ 62.81
     │                                       ▓ 60.66                    ▓
  60 ┤                                       ▓                          ▓
     │                                       ▓                          ▓
     │           ▓ 57.73                     ▓                          ▓
     │           ▓                           ▓        ▓ 56.17           ▓
  55 ┤           ▓                           ▓        ▓                 ▓
     │           ▓                           ▓        ▓                 ▓
     │           ▓             ▓ 50.11       ▓        ▓                 ▓        ▓ 52.79
  50 ┤           ▓             ▓             ▓        ▓        ▓ 52.17  ▓        ▓        ▓ 50.36
     │           ▓             ▓             ▓        ▓        ▓        ▓        ▓        ▓
     │   ▓ 46.40 ▓             ▓             ▓        ▓        ▓        ▓        ▓        ▓
  45 ┤   ▓       ▓             ▓             ▓        ▓        ▓        ▓        ▓        ▓
     │   ▓       ▓             ▓             ▓        ▓        ▓        ▓        ▓        ▓
     │   ▓       ▓             ▓             ▓        ▓        ▓        ▓        ▓        ▓
  40 ┤   ▓       ▓             ▓             ▓        ▓        ▓        ▓        ▓        ▓
     └──┬────────┬─────────────┬─────────────┬────────┬────────┬────────┬────────┬────────┬──
         V512    G512          V768          V512     G512     V768     V512     G512     V768
        (127M) (+461)        (+139M)       (228M)  (+1.8k)  (+265M)  (329M)  (+4.1k)  (+391M)
        └──────────────── L=32 ────────────────┘ └──────── L=64 ────────┘ └────── L=96 ──────┘
```

**Encoding.**
- **X-axis:** 9 bars in 3 grouped clusters (L=32, L=64, L=96). Within each cluster: Vanilla D=512 → Gated D=512 → Vanilla D=768.
- **Y-axis:** SQuAD 1.1 F1 (%). Range: 40–65, with gridlines at 5-pp intervals.
- **Bar value labels:** above each bar (F1 %, two decimals).
- **Parameter annotations:** below each bar in subscript-size font. Format: `V512 (127M)` / `G512 (+461)` / `V768 (+139M)` — making the scalar-vs-millions contrast immediately visible.
- **Cluster labels:** below the parameter row, centred under each L group.

**Colour spec.**
- Vanilla D=512: medium grey (`#808080` or similar) — the baseline reference
- **Gated D=512: paper accent colour (blue, e.g. `#1f77b4`)** — the proposed intervention, visually emphasised
- Vanilla D=768: muted orange (`#ff7f0e` or similar) — the alternative route

**Other styling.**
- No bar borders or thin (0.5 pt) dark borders to define edges
- Slight gap between bars within a group; larger gap between L groups
- Legend in top-left or top-right, three entries matching colours
- Sans-serif font (Helvetica / Arial) consistent with the rest of the paper

**Caption (draft):**

> Figure 1: **Skip gates beat a 50% width increase at every depth.** SQuAD 1.1 F1 for three configurations at each depth $L \in \{32, 64, 96\}$: Vanilla $D{=}512$ baseline (grey), Gated $D{=}512$ (blue, ours; +1,497 / +2,873 / +5,184 parameters), and Vanilla $D{=}768$ (orange; +139 / +265 / +391 M parameters). The gated model with under 0.002% added parameters exceeds the wider baseline at every depth, by +8.48, +4.53 and +10.35 pp F1.

**Rendering.**
- Script: `docs/figures/render_figure1.py` (matplotlib).
- Run from anywhere: `python docs/figures/render_figure1.py`. The script parses F1 values from `docs/eval_results.md` (via `docs/figures/eval_md_parser.py`) so re-runs stay in sync with the canonical numbers; parameter annotations are hardcoded (architectural derivations, not measurements).
- Outputs: `docs/figures/figure1_topology_vs_width.png` (markdown preview) and `.pdf` (LaTeX submission).
- Update trigger: re-run after any change to the "Depth-scaling summary at D=512" or "Topology vs Width" tables in `docs/eval_results.md`.

---

## Figure TriviaQA: Topology vs. Width vs. Depth on TriviaQA

**Target placement.** §6.4 (Cross-task validation on TriviaQA), alongside the prose about the depth-amplification pattern and the "widening hurts" finding.

**Status.** ✅ rendered, both depths complete (L=96 D=768 scored 2026-10-14).

**Underlying data.** The D=512 columns are parsed from the TriviaQA depth table in `docs/eval_results.md`; the D=768 values (37.52 / 49.15) are hardcoded in `render_figure_triviaqa.py`.


**Caption (draft):**

> Figure 5: **TriviaQA rc F1 at $L \in \{64, 96\}$.** Vanilla $D{=}512$ (grey), Gated

**Rendering.**
- Script: `docs/figures/render_figure_triviaqa.py`.
- Run: `python docs/figures/render_figure_triviaqa.py`.
- Outputs: `docs/figures/figure_triviaqa_topology_vs_width.png` and `.pdf`.
- Update trigger: set `V768_F1[96]` in the script when L=96 D=768 vanilla TriviaQA is evaluated, then re-run.

---

## Figure 2: Skip-Gate Architecture

Already exists as `figures/Transformer-Graph-Architecture.svg` (referenced in paper.md §3.1).

**Status.** ✅ rendered. Caption updated (2026-06-25) to mention the embedding source at depth 0; renumbered Figure 1 → Figure 2 (2026-06-26) when topology vs. width chart became Figure 1.

---

## How to use this file

- Add a new entry per planned figure (data → mockup → spec → caption → rendering notes).
- Mark `✅ rendered` once the figure is committed; keep the spec for future regeneration.
- Link to the rendered file's path so others (or future-you) can find both the asset and the spec that produced it.

## Figure 6: HotpotQA counterpart, and Figure 4: gate distribution

Rendered by `render_figure_hotpotqa.py` (all three series parsed from the HotpotQA depth table in `eval_results.md`) and `render_figure_gates.py` (from `gates_L64.json`, written by `tools/extract_gate_stats.py`). Captions:

> Figure 6: **HotpotQA distractor F1 at $L \in \{64, 96\}$.** Same layout as Figure 5. The

> (Figure 4 caption in `paper.md` §6.2.)

## Figure 3: residual carry by layer

Rendered by `render_figure_alpha.py` from `alpha_profiles.json`, written by
`tools/extract_alpha_profiles.py` from the final checkpoints of the three gated D=512
trunks and the L64 no-gate control (the residual-only run of paper 5.5.1). Three panels,
one per depth, alpha_j on a log axis floored at 0.001, the control overlaid on the L64
panel, dashed lines at the initial values 0.5 and 1.0.

> (Figure 3 caption in `paper.md` 6.1.)
