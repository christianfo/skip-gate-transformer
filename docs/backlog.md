# Backlog

One row per thing to launch or fix, in the order I'd do them. Update the status
box as each lands, and put the number in `docs/eval_results.md` — this file tracks
*intent*, never results.

`[ ]` not started · `[~]` running · `[x]` done · `[-]` dropped (say why)

Commands for every run below are in `Notebooks/colab_paper_runbook.ipynb`, in the
section named in the *Where* column. Canonical eval flags per dataset are in
`eval_results.md` § "How to add a row".

Checked 2026-09-15: every `train.py` run the notebook launches, resolved to its
directory name and looked up on Drive; every `evaluate.py` target looked up in
`eval_results.md` and `evaluation_results.txt`. The list below is what that
check left over.

---

## The list

Ordered by what the paper needs, not by when it came up. Items keep their
original numbers so the notes below still refer to them.

### Landed

| # | | Action | Result |
|---|---|---|---|
| 1–2 | `[x]` | Hybrid pattern, pre-train + fine-tune scored | 3.6946 / 55.51 F1 |
| 2a–2d | `[x]` | Checkpoint rule settled: final step, fixed budget; 20 fine-tunes re-scored | note I |
| 8 | `[x]` | Gated L64 SQuAD at its final step | 60.34 F1 |
| 15 | `[x]` | Contiguous-63 (every predecessor) | 60.92 F1 / 3.6523 |

### 1. The draft cites things that do not exist — no compute

Each of these is a section making a claim from runs that are gone, or a notebook
cell that does not match the run it names. Cheapest way to raise the draft's
floor.

| # | | Action | Cost | Where |
|---|---|---|---|---|
| 6 | `[x]` | §5.5 nores restated on the L64 D512 pair — 3.6557 / 59.44 F1 after the head fix (was 3.6628 / 59.24); the residual is not load-bearing | none | §5.5, note L |
| 7 | `[x]` | §5.4's D=256 row dropped with its narrow-stream sentence; the vanilla D=768 column added instead. Item 20 brings it back if wanted | none | §5.4, note A |
| 26 | `[x]` | §5.5 gate parameterization re-measured at L64 D512 — vector keeps 45% of the gain at 319x the parameters and 2.4x the step time; projection gates removed from the code | ~4.7 h | §5.5 |
| 5 | `[x]` | ctx=1024 control now names the run that exists; all five §6.4 controls resolve | none | §6.4, note K |

### 2. The draft is blocked on a measurement

| # | | Action | Cost | Where |
|---|---|---|---|---|
| 9–11 | `[x]` | Residual-only at α init 1.0 — 50.87 F1, 1.30 pp *below* vanilla; the throttle contributes nothing alone, and α stays near 1 without gates | Residual-only at α init **1.0**: pre-train, SQuAD fine-tune, score. The α=0.5 attempt (2026-09-22) did not train — 0.5^k attenuation with no gates to carry signal, recorded in §5.5 — the last ⏳ in the draft, and the one that apportions §5.2's gain between routing and the α throttle | ~4.5 h | §5.5 |
| 12 | `[x]` | Gated OpenWebText pre-train (15k), done 2026-10-11: **3.6299 against vanilla 3.7286 (−0.0987)**; WikiText gap at L64 is −0.1222 | done | §6.5, note D |
| 2e | `[x]` | TriviaQA L64 D=768 at its final step — 37.52 F1; every quoted run now on one rule | ~5 min | §6.4, note I |
| 13 | `[ ]` | Delete the 3 held noeg OpenWebText runs — unblocked by 12 (2026-10-11); nothing cites them any more | none | — |

### 3. Writing

| # | | Action | Where |
|---|---|---|---|
| W1 | `[x]` | §7 Implementation, written 2026-11 (PR #65) | §7 |
| W2 | `[x]` | Abstract and §1 final pass, done in PR #65 | abstract, §1 |
| W3 | `[x]` | §2, §4, §5.1, §5.3, §5.5, §5.6, §6 editing pass, done in PR #65 | all |
| W4 | `[x]` | References check: every entry cited, every citation listed, author lists complete (PR #65) | references |
| W5 | `[x]` | Streamlining pass: cut explanation down to question → evidence → verdict throughout, using §5.5's no-residual subsection as the model (~20 lines: one question, the equation, the table, three sentences). Mechanism detail and superseded-claim bookkeeping belong in `eval_results.md`, not the paper | all 🟡 |
| W6 | `[x]` | Done 2026-11-13. Number the §5.5 subsections — 5.5.1 nores, 5.5.2 learnable residual, 5.5.3 scalar vs vector, 5.5.4 skip pattern, 5.5.5 embedding source — in the paper and in the runbook, which mirrors the paper's numbering. Then retarget the bare “§5.5” cross-references (§4, §3.3, §3.5, §6.1 and others) at the subsection each one means. Requested 2026-09-29 | §5.5, runbook |
| W7 | `[x]` | Runbook: the banner that closes Part 0 is now a top-level heading, so it shows in Colab's table of contents and the README can name it (2026-11-12) | runbook |
| W8 | `[x]` | Dashes review of the paper, done in PR #65: no em-dash left in prose | all |
| W9 | `[-]` | Kept for a reviewer response, not for this submission. | Second architecture figure for §3.3: a source-by-target gate matrix (layers on both axes, a cell per gate) showing the contiguous band of width R−1, the embedding column, and the §5.5 sparse patterns on the same axes. Rendered by a script in `docs/figures/` from `model._get_skip_sources`, so it cannot drift from the code. Figure 2 stays as the per-layer mechanism view | ⚪ |
| W10 | `[x]` | README pass for the public repo, done on `fix/repo-triage` (2026-11-12): points at the paper instead of replicating it | README |
| W11 | `[x]` | Repo audit before open-sourcing, done on `fix/repo-triage` (2026-11-12): the delete / archive / move lists in `code_cleanup_backlog.md` applied, one commit per group | repo |
| W12 | `[x]` | Done 2026-11-14: every number in the abstract, §1, §5.2, §5.3, §5.4 and §6.4 traced to `eval_results.md` and the raw log, derived values recomputed, parameter counts re-derived from `params.py`; one correction (§6.4 L96 vanilla TriviaQA loss 3.49 to 3.48). LR audit from the TensorBoard curves of all 55 paper runs on Drive: fine-tunes 1e-5, pre-trains 3e-4, no exception. Second trace 2026-11-22 after PRs #69 and #70, covering what they added or moved: the §5.1 checkpoint-rule paragraph, the §5.5.1 loss column, §5.5.2, §5.5.4, §5.6, §5.7, §6.1 (table, Figure 3 data, fine-tune medians), §6.2, the abstract and contributions, Appendix A. Three corrections: §1 pointed at §4 for the construction (now §3); §5.1 quoted 51.26 / 51.93 F1 for the L64 vanilla run, scores of the rebuilt fine-tune in the raw log rather than of the run the tables cite (52.17), so only the 0.67 pp difference measured on identical weights is kept; §6.1 said no fine-tune moves a mid-depth carry by more than 0.09 where the measured maximum is 0.091 (now 0.1). Appendix A's gated backward (338 ms, 2.43x) is the profiling harness figure, 1 ms under the wall-clock row in `triton_perf_analysis.md` (339, 2.44x); left as is. Was: every number in the abstract, §1, §5.2, §5.3, §5.4, §6.4 against `eval_results.md` (last full check 2026-11-11, PR #65) | all |
| W13 | `[x]` | Done 2026-11-14 on `feat/paper-latex`: `docs/tex/build_paper.py` generates `paper_body.tex` and `refs.bib` from `paper.md` and compiles `main.tex` (25 pages, no errors or undefined references); `--arxiv` writes the upload bundle, which compiles on its own. The items below are rules in the script, so `paper.md` stays the single source. Was: the §5.2 HTML table to `tabular` with `multicolumn`; the references list to BibTeX and `cite`; `$D{=}512$` spacing; figure paths; `§x.y` references to `Cref`; markdown emphasis; unicode (≈, ≤, →, ⌊⌋, α, Δ) under the chosen engine | all |
| W14 | `[x]` | LICENSE file, MIT, covering code, paper and figures; README says so (2026-11-13). CC BY for the paper is an arXiv upload choice, separate from the repo | repo |
| W15 | `[ ]` | `paper.md` stays readable on GitHub after the TeX port, since that is where readers coming from the repo will open it: check the figures render, the captions sit at the figure's width (the README's single-cell table layout does that where GitHub strips `style`), and the math and the §5.2 HTML table display. After W13 | paper.md |

### 4. What a reviewer will ask for

| # | | Action | Cost | Where |
|---|---|---|---|---|
| 22 | `[x]` | Multi-seed the headline, done 2026-10-03: seeds 2–5 of the L64 D512 pair, pre-train + SQuAD. **Gated − vanilla F1 over five seeds: +8.10 ± 3.25 (sd), 5.6 SE of the mean, positive on every seed**; loss gap −0.080 ± 0.039 (n=4). Seed-to-seed sd of gated F1 (3.2 pp) exceeds the evaluation SE (1.5 pp). The seed-3 and seed-5 gated checkpoints were lost at the end of their sessions (numbers stand; see `eval_results.md` “Seeds at L64 D512”). The re-anchoring zone is seed-dependent and tracks F1 on the three surviving trunks | done | §5.2, note G |
| 31 | `[x]` | State-vs-innovation routing ablation — **closed 2026-10-05 as ill-posed.** Both arms diverged by step 400 (summed states compound ×1.5 per layer); the deeper problem is that with a residual carry a state already contains every earlier state, so additive state routing double-counts by construction, and normalising the states (branch `fix/route-states-normalise`, not merged) would only hide it. The argument is now made in §4 and §3.1 instead. Future work, not for this paper: a DenseFormer-style variant where a gated weighted average of states *replaces* the carry (identity init), ~1 day of code + ~9 h. `--route-states` and its code were removed (2026-10-05) rather than kept as a degenerate control. Delete the two `_states` dirs on Drive | closed | §4, §3.1 |
| 32 | `[x]` | nores rerun on the fixed model, done 2026-10-02: **3.6557 / 59.44 F1 / 49.30 EM** against the dead-last-block pair's 3.6628 / 59.24 / 49.40. The dead block had cost 0.007 nats and 0.2 pp; §5.5 restated, readings unchanged. Old directories kept as `_nores_old` | done | §5.5 |
| 24 | `[x]` | L96 D=768 on TriviaQA, done 2026-10-14: **49.15 F1 / 43.28 EM**, against gated D=512's 52.14 (+2.99 pp, 2.5 SE). The figure no longer prints "not run". Vanilla D=768 rises from L64 (37.52) where vanilla D=512 falls, so the D=768 row is not a clean depth control on this task | done | §6.4 |
| 34 | `[x]` | HotpotQA at L96 (vanilla and gated D=512) and vanilla D=768 at L64 and L96, done 2026-10-13: **gated 65.21 against vanilla 60.20 at L96 (+5.01 pp), against +4.74 at L64**; vanilla D=768 scores 62.11 at L64 and 59.93 at L96, so gated D=512 beats the wider baseline by +2.47 (1.7 SE) and +5.28 pp (3.5 SE). No depth amplification and no vanilla collapse: HotpotQA behaves like SQuAD, not TriviaQA. Logged in `eval_results.md` | done | §6.4 |
| 16 | `[-]` | Kept for a reviewer response, not for this submission. | Budget-matched Contiguous-16 and Contiguous-11 | ~9 h | §5.5, note M |
| 25 | `[-]` | Kept for a reviewer response, not for this submission. | 3-epoch fine-tune control at L64 (vanilla D512, gated D512, vanilla D768) — the budget is ~11 epochs against a 2–3 epoch convention | ~2 h | §5.1, note O |
| 27 | `[x]` | Reach-limited-embedding head-to-head at L64 D512 (`exp/windowed-embedding`) — **3.6378 loss / 58.19 F1 against 3.6709 / 60.34**: better pre-training, −2.15 pp F1 (~1.4 SE). The deep embedding band at L42–49 is load-bearing for extraction and is not a window-edge relay: skip63 opens it just as hard with every layer reachable. The unlimited embedding stays; no gated run is redone. §3.5 counts to be corrected (473 / 1,849 / 4,160) and the run reported in §5.5 | done 2026-09-26 | §3.5, §5.5 |
| 28 | `[x]` | TriviaQA rc and HotpotQA from the reach-limited trunk — **49.53 vs 48.75** and **64.12 vs 64.58 F1**: +0.78 and −0.46 pp, both within a standard error. The 2.15 pp SQuAD cost does not carry across tasks; three-task mean −0.61 pp. The embedding stays unlimited on reproducibility and cost grounds, not quality. §5.5 rewritten to say so. Logged 2026-09-29 | done | §5.5 |
| 29 | `[x]` | Validity check, done 2026-09-29: the canonical L64 TriviaQA fine-tune re-run in place on current code (June directory removed, same trunk, recipe and seed), final step — **48.75 F1 / 41.38 EM against the June 48.81 / 42.05**, within 0.06 pp F1. June validated; the rerun is now the checkpoint on Drive and the canonical row. Derived numbers updated (TriviaQA Δ +3.17 at L64; reach-limited +0.78; three-task mean −0.61) | ~2.5 h | §5.5, §6.4 |
| 30 | `[x]` | Embedding-source ablation (`feat/no-embedding-source`, `--no-embedding-source`, `_noemb`), done 2026-10-01. **Depth-dependent.** L64, three tasks: a wash (60.41 / 49.89 / 63.73 against 60.34 / 48.75 / 64.58, all under 1 SE; trunk 0.017 nats better without). L32: load-bearing — 3.7416 / 52.79 against 3.6916 / 58.35, −5.56 pp F1 (3.7 SE), reproducing the June no-eg run (3.7424 / 52.36). L96: carries pre-training (3.6767 vs 3.6054, +0.071 nats) but not fine-tuning (SQuAD 62.64 vs 62.93, TriviaQA 50.82 vs 52.14). Decision: the source stays, the architecture is as trained, stage 3 (retraining the ablations without it) cancelled; §5.5 becomes one ablation with a depth axis | done | §3.3, §5.5 |

### 5. Code hygiene — blocks the two runs below it

| # | | Action | Cost | Where |
|---|---|---|---|---|
| 3 | `[x]` | `--gate-type` in the run name — vector adds `-vec`, scalar unmarked (PR #53) | code + test | note J |
| 4 | `[-]` | Kept for a reviewer response, not for this submission. | Put a non-default fine-tune `--lr` in the run name | code + test | note J |
| 33 | `[x]` | Training-log verbosity, done 2026-11-13 (`--verbose`, branch `feat/log-verbosity`): a normal level (recipe echo, checkpoint events, eval lines) and a verbose one (config dump, dataloader fast-forward, compile notes, per-step profile), so pasted logs stay readable | code | — |
| 14 | `[x]` | Vector gate pre-train + fine-tune at L64 D512, scored | ~4.7 h | §5.5 |
| 17 | `[-]` | Kept for a reviewer response, not for this submission. | Gated TriviaQA fine-tune at LR 5e-5, and score it (**after 4**) | ~2.5 h | §6.4 |

### 6. Beyond the paper

| # | | Action | Cost | Where |
|---|---|---|---|---|
| 18 | `[x]` | TriviaQA fine-tune from the gated OpenWebText trunk, done 2026-10-11: **49.93 F1 against vanilla 33.19 (+16.74 pp)**; vanilla re-scored under the canonical protocol. Web pre-training costs vanilla 12.4 pp on TriviaQA and the gated model nothing | done | §6.5 |
| 19 | `[x]` | SQuAD fine-tunes from both OpenWebText 15k trunks, done 2026-10-12: **vanilla 55.18 / gated 64.14 F1 (+8.96 pp)** against +8.17 on WikiText-103; web pre-training lifts both arms by 3–4 pp and leaves the gap unchanged | done | §6.5 |
| 20 | `[-]` | Kept for a reviewer response, not for this submission. | Gated L96 D=256 pre-train, if §5.4's row is to return | ~3 h | §5.4, note A |
| 21 | `[-]` | Kept for a reviewer response, not for this submission. | Gated OpenWebText 25k pre-train | ~4 h | §6.5, note D |
| 23 | `[-]` | Kept for a reviewer response, not for this submission. | EXP-5 — width generalisation at D=256, L32/L64 | ~16 h | — |

### 7. Positioning — from the 2026-09-22 related-work re-survey

The re-survey (branch `fix/related-work-2026-refresh`; `related_research.md`)
established that the mechanism is prior art from 2023 and the contribution is
the regime: width isolated from depth, 32–96 blocks, scored after fine-tuning.
These items make the draft say that. P-items are writing; M-items are CPU
measurements with `tools/compare_residual_scales.py` on TensorBoard logs.

| # | | Action | Where |
|---|---|---|---|
| P1 | `[x]` | Title, settled 2026-11-12: "Gated Skip Connections Substitute for Width in Deep Transformers". Standard vocabulary only; "skip gates" is introduced in the abstract as the short name | title |
| P2 | `[-]` | Dropped 2026-11-13: the abstract was settled in the final pass leading on dilution and the width comparison; the regime argument is §4's closing paragraph. | Abstract and §1 contributions: lead on the regime and the §5.4 dissociation, not on parameter count or the gate mechanism. Folds into W2 | abstract, §1 |
| P3 | `[x]` | Done: §5.3 states the dissociation as a claim, §5.4 adds the third angle, Zhao et al. cited in §3. | §5.4: promote the loss/F1 dissociation from aside to claim; cite Zhao et al. (2026), who find the same gap class at 1–3B | §5.4 |
| P4 | `[-]` | Dropped 2026-11-13: interpretation the final pass cut the paper down to avoid. | §3.2 + §3.4: one training-dynamics story — VA's 100× routing LR as independent corroboration of the boost during pretraining; the α=0.5 no-gates half-life of 1.4 layers; the softplus-saturation hypothesis reconciling shock-init with DenseFormer's zero-init | §3.2, §3.4 |
| P5 | `[x]` | Done in substance (DenseFormer dilation, AttnRes coarsening); ELMo left out. | §4, two clauses: ELMo (2018) as the origin of softmax-weighted layer combination; how the family pays for dense aggregation — DenseFormer sparsifies, AttnRes coarsens to 10 sources at 48B, we keep the dense window and attack the kernel (§3.3 found sparsifying costs quality) | §4 |
| P6 | `[-]` | Dropped 2026-11-13: fp8 stays as our measurement in §5.6, reviewed in the final pass. | §5.6: demote fp8 innovation storage to an implementation note — Block AttnRes and its Table 1 own the memory-cost analysis | §5.6 |
| P7 | `[x]` | Done: repo URL in the page-1 header, Zhao caution in §4, scale limit stated in §6.5. | §6.5: Zhao et al. caution on scale and noise floor, with the repo named as the way to check at a larger budget. Page-1 footnote with the repo URL | §6.5, p.1 |
| P8 | `[x]` | §6.1 rewritten 2026-09-24 on the canonical profiles, anchored on the control; Gromov et al. cited. 🟡 for review. The §5.5 nores cross-ref is provisional until that run is re-measured | §6.1 |

| # | | Action | Cost | Where |
|---|---|---|---|---|
| M1 | `[x]` | Per-layer α for canonical gated L64 (skip42) — max 1.535 **at L64**, ramp 0.063 / 0.504 / 1.535 over L62–64. The control ramps too (1.00 → 1.66), so the discriminator is the middle collapse, not the end. Logged 2026-09-24 | done | §6.1 |
| M2 | `[x]` | L32 and L96 — shape holds; collapsed fraction flat at 61–67%, not growing; L96 has a second residual island at L61–66 (L66 = 4.26). No §5.3 corroboration | done | §6.1, §5.3 |
| M3 | `[x]` | Fine-tuning inherits (medians match to 3 dp). Δα < 0.05 holds through L13–60 (max 0.09), fails at open layers — TriviaQA moves L4 by 0.31. §6.3's claim needs that qualifier | done | §6.1, §6.3 |
| M4 | `[x]` | Folded into W12. | LR audit (`CLAUDE.md`, Research / Data Quality) before any number from 22, 12/19 or 25 enters a cross-run table | minutes | — |

Existing items the re-survey moves up: **22** (multi-seed) is the cheapest
credibility multiplier against Zhao et al.'s noise-floor standard — consider
L64 only first (~10 h). **12 + 19** (gated OpenWebText trunk, SQuAD from it) is
the one larger-data point that turns "small-data artifact?" from an objection
into a stated limitation.

**The shortest path to a reviewable draft:** section 1 (an afternoon of editing),
then launch 9–12 overnight (~7 h) and write §7 while they run. That clears the
last ⏳ and every "cites a deleted run". Section 4 is then a judgement call about
how much n=1 bothers you; multi-seed is the single highest-value run left and the
only one that changes how the results read rather than what they say.

---

## Notes

**J — two flags that change a run do not change its name.** Checked against
`run_names.run_name_from_args` on 2026-09-15:

- `--gate-type vector` produces exactly the scalar name. The §5.5 vector run at
  L32 would therefore resume from — or overwrite — the L32 D512 gated trunk that
  §5.2 reports. `--gate-type mlp` is safe; it adds `rank{R}-mlp`.
- A fine-tune's `--lr` is not in the name. The notebook's "lr=5e-5" control
  resolves to the same directory as its "rlr=1" control, which exists, so the
  LR control would silently resume a finished run. The existing vanilla LR runs
  carry a hand-added `_lr5e-5` / `_lr1e-5` suffix; the gated ones were noeg and
  are deleted.

Fix in `run_names.py` with a test each, keeping every existing canonical name
unchanged (default gate type and default LR add nothing). Do not launch 14 or 17
before this.

**K — the ctx=1024 gated run is the rlr=1 variant.** Drive has
`triviaqa_gpt_L64_H8_emb512_ctx1024_steps15000_skip42-shock0.5_lres0.5_from_wikitext-103`,
scored in `evaluation_results.txt`. The notebook's control adds the multiplier,
so it names `..._skip42-shock0.5-rlr50.0_lres0.5_...`, which does not exist, and
the registry self-check asserts that name against `eval_results.md`, which does
not record it. §6.3 shows the multiplier has no measurable fine-tune effect, so
match the notebook to the run rather than retrain.

**L — §5.5's nores paragraph cites deleted runs; a current pair already exists.**
The paper reports nores "at L=96, D=256", against a gated D=256 baseline that was
a no-embedding-gate checkpoint and is gone. Drive has, fully built and scored:

| | pre-train loss | SQuAD F1 |
|---|---:|---:|
| gated (learned α) | 3.6709 | 60.66 |
| nores (α = 0) | 3.6630 | 59.17 |

That reverses the paper's direction on loss (nores is 0.008 nats *better*) while
losing 1.5 pp F1 — at the noise band, and the same loss/F1 split §5.5's skip
pattern shows. Before restating, confirm the nores pair is the current
architecture: it trained 2026-06-07 under the name `_nores_emb-gate`, so check
its gate count is 1,785 (not 1,786, which would mean the pre-PR#34 L0→L1 gate).

**A — §5.4's D=256 row is dropped, not lost.** Its 3.8693 came from a
no-embedding-gate checkpoint deleted 2026-09-09, and it sat in a column headed
"Gated Loss". It was the only support for the sentence that the gated advantage
grows as the residual stream narrows, so both went (2026-09-22). §5.4 now shows
the three D=512 pairs plus the vanilla D=768 column, all current-architecture and
all reproducible. The row stays in `eval_results.md`, flagged, as a record of what
was measured.

Item 20 rebuilds the gated L96 D=256 run (~3 h) if the narrow-stream claim is
wanted back; the vanilla side is still on Drive, so it is one run, not two.

**D — OpenWebText has no gated run, and the held noeg ones are now unreadable.**
Its only skip-gate runs were noeg. Three were held because paper §6.1 cites the
OpenWebText pre-train checkpoint for the residual-scalar pattern — but since
`include_embedding_skip` was removed on 2026-09-16, current code cannot load
them at all (it refuses them with a pointer to an older commit). §6.1's citation
therefore rests on what is already recorded until item 12 replaces it. Item 13
deletes them whenever convenient:

- `openwebtext_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_no-eg`
- `openwebtext_gpt_L64_H8_emb512_steps25000_skip42-shock0.5-rlr50.0_lres0.5_no-eg`
- `triviaqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_no-eg_from_openwebtext`

The 25k run (item 21) restores the schedule-exhaustion check, and the fine-tunes
(18, 19) the downstream comparison — `eval_results.md` still reports both from
noeg. The paper itself only needs item 12.

**N — done: the window saturates at the default.** Contiguous-63 (1,953 gates,
13% above the default) scored 61.02 F1 against 60.66 — 0.24 SE, no gain — while
posting the best pre-train loss of any L64 D=512 run, 3.6523. §3.3's window is
therefore at the plateau, and the loss/F1 split holds at the top of the range as
well as the bottom. §5.5, §3.3 and `eval_results.md` are updated.

**O — the fine-tune budget is ~11 epochs, four times the convention.** 15,000
steps at batch 64 over SQuAD's 87,599 examples is ~960,000 example presentations;
BERT-era extractive recipes use 2–3 epochs. Nothing about it is unfair — every
architecture gets the identical budget — and the long tail is not wasted: D768
gains 3 pp of F1 between its val-loss minimum at step 5,500 and step 15,000, so
stopping early would have penalised the wide baseline. But the paper says "we
fixed this protocol", not "we checked it", and a reviewer who knows SQuAD will
ask.

The check is one L64 triple — vanilla D512, gated D512, vanilla D768 — fine-tuned
~4,100 steps (3 epochs) from the same trunks, then scored. Either outcome is
worth having: the gated advantage holding at a conventional budget closes the
question, and the advantage *growing* with budget is a finding in its own right —
that gated models keep converting fine-tuning into F1 where the baseline has
stalled, which is what the D768 curve already hints at. Pre-training has no
equivalent gap; §6.5 already states its ~10%-of-Chinchilla position.

**M — the skip-pattern comparison is not budget-matched.** §5.5 now credits the
two non-contiguous patterns with more F1 gain per gate than either contiguous
window, and says why that could be a budget effect: if returns diminish, any
smaller pattern looks more efficient. Each has a contiguous window of almost the
same size — Contiguous-16 (825 gates) against Custom (836), Contiguous-11 (575)
against Hybrid (572). If those match their partners on F1, the §5.5 reach claim
goes; if they fall short, it stands on a controlled comparison. Item 15 is the
more valuable of the two pattern questions: it tests a sentence that is still in
§1, while this one defends a per-gate claim §1 no longer makes. Both are
`pattern_run(skip=16)` / `pattern_run(skip=11)` in the notebook's skip-pattern
cell; not yet listed there. Contiguous-11 alone is the cheaper half if compute is
tight — Hybrid is the most efficient point.

**I — settled: the final checkpoint, at a fixed budget.** Four runs had no
`best.pt`, only `latest.pt` — trained 2026-05-12 to 05-15, the week when `best.pt`
saving was reverted — so §5.2's L64 row compared a gated model at its validation
minimum against baselines at their last step. Both L64 vanilla fine-tunes were
rebuilt (item 2a), which made the comparison measurable rather than assumed.

Measured on identical weights, the rules differ by 0.67 pp F1 at L64 D=512 and
3.05 pp at L64 D=768. The asymmetry is the reason for the decision: every
fine-tune reaches its loss minimum before step 15,000, but wide baselines reach it
earliest (L64 D=768 at 5,500, L96 D=768 at 6,500) and gated models latest (L64 at
11,000), so scoring at the minimum takes the most from the configuration the
topology-vs-width claim is measured against. A fixed budget takes nothing from
anyone, and it is the protocol §5.1 already describes — identical steps, schedule
and optimizer.

All 20 fine-tunes the paper quotes were re-scored at their last step on
2026-09-19; `eval_results.md`, §5.1, §5.2, §5.3, §5.5, §6.4, §6.5 and both figures
follow it. Conclusions are unchanged: gated F1 still rises strictly with depth,
vanilla still retreats at L96, and gated still beats the wider baseline at every
depth. Two second-order findings came out of it — §5.5's sparse patterns reorder
under the rule change, which is now stated there as a limit on resolution rather
than papered over; and generative decoding is not bit-reproducible, moving F1 by
0.11 pp on SQuAD and 0.20 pp on HotpotQA when a checkpoint is re-scored under an
identical command.

Item 2e is the remainder: TriviaQA L64 D=768 was not in the sweep, so that single
row is still at the validation minimum and `eval_results.md` flags the one
sentence that compares against it.

**G — every headline number is n=1.** §5.2 and §5.3 report no uncertainty, and
the outline lists multi-seed validation as a section that was never run. Two
extra seeds turns "+8.49 pp" into "+8.49 ± x". A single-seed 8-point gap is
dismissible; a seeded one is not.

---

## Not action items

Checkpoints with a `best.pt` that appear nowhere in the results docs. They are
historical variants — `_gate-0-1` is the pre-PR#34 architecture with the
redundant L0→L1 gate, `_missing_tb` marks a lost TensorBoard log — kept so the
inventory is complete, not because each deserves a row.

| L | D | skip | best.pt step | checkpoint |
|--:|--:|--:|--:|---|
| 64 | 512 | 42 | 14000 | `hotpotqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5_lres0.5_from_wikitext-103_gate-0-1` |
| 32 | 512 | 0 | 8000 | `squad1_gpt_L32_H8_emb512_steps20000_from_wikitext-103` |
| 64 | 512 | 42 | 11000 | `squad1_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103_gate-0-1` |
| 64 | 512 | 42 | 15000 | `triviaqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5_lres0.5_from_wikitext-103_gate-0-1` |
| 64 | 512 | 42 | 15000 | `triviaqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5_lres0.5_missing_tb_from_wikitext-103_gate-0-1` |
| 32 | 512 | 32 | 7000 | `wikitext-103_gpt_L32_H8_emb512_steps15000_skip32-shock0.5-rlr50.0_lres0.5` |
| 64 | 512 | 42 | 7500 | `wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.0` |
| 64 | 512 | 42 | 15000 | `wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_gate-0-1` |
| 64 | 512 | 42 | 15000 | `wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_missing_tb` |

Plus the three held noeg runs in note D, which should not be scored.

`best.pt step` is where validation loss bottomed out, not where the run ended —
read completion from `latest.pt` or the TensorBoard scalars before calling a run
partial.

---

## Regenerating the inventory

Run with Drive mounted (Colab) or attached (Windows `G:`):

```python
import os
ROOT = "/content/drive/MyDrive/skip_gate_transformer_outputs"   # or the G: path
docs = open("docs/eval_results.md", encoding="utf-8").read() \
     + open("docs/evaluation_results.txt", encoding="utf-8").read()
runs = sorted(d for d in os.listdir(ROOT) if os.path.isdir(f"{ROOT}/{d}"))
unscored = [r for r in runs
            if os.path.exists(f"{ROOT}/{r}/best.pt") and r not in docs]
print(f"{len(runs)} dirs, {len(unscored)} never mentioned in the results docs")
for r in unscored:
    print("  ", r)
```

Architecture reads off the name (`_skip{N}`, `-shock`, `-rlr`, `_lres`), but
verify anything load-bearing against `ckpt["config"]` — the D=256 family was
relabelled `_no-eg` long after training, a name in the docs may not match a
directory on Drive, and note J lists two flags the name does not record at all.
