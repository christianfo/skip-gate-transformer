# Evaluation Results (source of truth)

Canonical `evaluate.py` numbers used in the paper. Anything quoted in
`paper.md` or `README.md` should ultimately trace back to a row here.

## Methodology

**LR audit, 2026-11-14.** Peak `Params/LearningRate_Trunk` read from the TensorBoard events of every run the paper's tables rest on (9 trunks, 21 fine-tunes, the OpenWebText pair and its 4 fine-tunes, the seed runs): every fine-tune 1e-5, every pre-train 3e-4. The seed-3 and seed-5 gated runs have no events on Drive (checkpoints lost, see Seeds at L64 D512).

- **Tool:** `evaluate.py` (auto-detects dataset from saved config)
- **Checkpoint selection:** `latest.pt`, the final step (the rule since 2026-09; every
  canonical row below was scored or re-scored under it). Pass the file path: given a run
  name instead, the evaluator picks `best.pt`.
- **Sample budget:** `--limit 1000` unless noted. SQuAD subset F1 has standard
  error ~5 pp at limit=100; ~2 pp at limit=500; ~1.5 pp at limit=1000. Training-time eval at limit=100
  is **not** a source of truth — it is noisy and biased optimistic on the gated
  side (we observed +10 pp F1 inflation at L96 D=256 limit=100 vs limit=500).
- **WikiText-103 val loss:** evaluate.py uses `wikitext-103-raw-v1` (matches training preprocessing).
  Numbers before 2026-05-25 used `wikitext-103-v1` (processed) and are superseded; all pretrain
  rows below reflect the corrected raw-v1 evaluation.
- **Hardware:** RTX PRO 6000 Blackwell unless noted.

### Methodology decisions recorded 2026-06-10 – 2026-06-12

**Shuffled evaluation (from 2026-06-10).** All QA datasets are shuffled with seed 42
before `--limit` is applied. Pre-shuffle numbers used the unshuffled head of each
dataset, which for TriviaQA was systematically easier (+4–8 pp F1 bias observed). All
canonical numbers in this file reflect the shuffled evaluation. Pre-shuffle numbers are
archived in `docs/evaluation_results.txt` and are superseded.

**Unified QA scorer (from 2026-06-10).** `evaluate.py` and the train.py in-training
TB metric both call `eval_qa.generate_and_score()` — the single source of truth for
EM/F1. This eliminates the max-over-aliases vs single-canonical divergence that caused
TB/evaluate discrepancy in earlier runs (root-caused 2026-06-09). Both callers use
`eval_qa.load_qa_eval_rows()` with the same seed and limit, guaranteeing the same row
population.

**TriviaQA canonical metric (from 2026-06-11): `--limit 3000 --answerable-only`.**
TriviaQA rc uses distant supervision: the answer is in the full Wikipedia article but
often not in the ~480-token truncated context window. Rows where no answer alias appears
as a substring of the truncated context are noise for the extraction task — on those rows
all models are equally unable to extract, diluting the gate-effect signal. The canonical
metric filters to extraction-tractable rows only. At ctx=512, approximately 1629 of 2686
context-bearing rows from a 3000-sample pool pass the filter (~61%). Standard error at
n≈1629 is ~1.0 pp. Full-set numbers (not answerable-filtered) are archived in
`docs/evaluation_results.txt`. In-training TB metric: use `--eval-samples 300
--eval-answerable-only` so ~200 rows survive the filter per eval step.

**HotpotQA canonical metric: `--limit 1000`, shuffled.** HotpotQA's gold-first context
reordering means ~100% of rows are extraction-tractable; `--answerable-only` changes
nothing on this dataset and is not used.

---

## Generalization summary (L64 D512, 15k pretrain + 15k fine-tune)

"Gated" = skip gates + embedding gates, the architecture throughout. The
no-embedding-gate variant is retired: its checkpoints were deleted 2026-09-09
and its numbers are kept only in the per-config sections below, marked, as a
record of what was run. Do not cite them.

All numbers use the shuffled + unified-scorer evaluation (2026-06-10 methodology). TriviaQA uses `--limit 3000 --answerable-only` (n≈1629 scored). SQuAD and HotpotQA use `--limit 1000`.

**Checkpoint rule (2026-09-19): the last step, not the validation minimum.** Every
fine-tune here reaches its val-loss minimum before step 15,000, so the two rules
give different numbers and must not be mixed within a table. The minimum is not
reached at the same point by every architecture — wide baselines peak earliest
(L64 D=768 at step 5,500, L96 D=768 at 6,500) and gated models latest (L64 at
11,000) — so selecting on val loss would take the most from the configuration the
topology-vs-width claim is measured against: 3.05 pp of F1 at L64 D=768. A fixed
budget takes nothing from anyone. Score with `evaluate.py <dir>/latest.pt`;
passing a run name selects `best.pt` instead.

Two sources of spread to keep in mind when reading small differences: generative
decoding is not bit-reproducible (the same checkpoint re-scored moved 0.11 pp F1
on SQuAD, 0.20 pp on HotpotQA), and at n=1000 the F1 standard error is ~1.5 pp.

| Pretrain | Task | Vanilla F1 | Gated F1 | Δ vanilla→gated | Vanilla EM | Gated EM | Δ EM |
|---|---|---:|---:|---:|---:|---:|---:|
| WikiText-103 | SQuAD 1.1 | 52.17% | 60.34% | +8.17 pp | 41.90% | 50.70% | +8.80 pp |
| WikiText-103 | TriviaQA rc (extractable) | 45.58% | 48.75% | +3.17 pp | 39.04% | 41.38% | +2.34 pp |
| WikiText-103 | HotpotQA distractor | 59.84% | 64.58% | +4.74 pp | 46.00% | 51.30% | +5.30 pp |
| OpenWebText | SQuAD 1.1 | 55.18% | 64.14% | **+8.96 pp** | 44.70% | 55.00% | +10.30 pp |
| OpenWebText | TriviaQA rc (extractable) | 33.19% | 49.93% | **+16.74 pp** | 25.91% | 43.34% | +17.43 pp |

**OpenWebText corpus control (2026-10-11).** The gated arm now exists: trunk, SQuAD and
TriviaQA fine-tunes under the canonical recipe and the final-step rule (backlog 12, 18,
19). The retired noeg runs are superseded and can be deleted (backlog 13). Both tasks, both arms, one protocol.

---

## WikiText-103 Pretraining (val loss, limit=50 chunks)

All runs at context=512. EXP-2 (L32 step-count rerun) is complete — L32 now at 15k steps matching L64/L96.

### Pretraining summary table

| L | D | Vanilla Loss | Vanilla PPL | Gated Loss | Gated PPL | Δ Loss | Pretrain Steps |
|--:|--:|-------------:|------------:|-----------:|----------:|-------:|----------------|
| 32 | 512 | 3.7903 | 44.27 | 3.6916 | 40.11 | −0.0987 | 15k ✅ |
| 32 | 768 | 3.6892 | 40.01 | — (no ckpt) | — | — | 15k ✅ |
| 32 | 512 | 3.7298 | 41.67 | 3.6708 | 39.28 | −0.0590 | 20k (archived) |
| 32 | 768 | 3.6401 | 38.10 | — (no ckpt) | — | — | 20k (archived) |
| 64 | 512 | 3.7931 | 44.39 | 3.6709 | 39.29 | −0.1222 | 15k |
| 64 | 768 | 3.6386 | 38.04 | — (no ckpt) | — | — | 15k |
| 96 | 256 | 4.0386 | 56.75 | 3.8693 | 47.91 | −0.1693 | 15k ⚠️ gated side is a no-embedding-gate checkpoint, deleted 2026-09-09; dropped from §5.4 |
| 96 | 512 | 3.7879 | 44.16 | 3.6054 | 36.80 | −0.1825 | 15k |
| 96 | 768 | 3.7813 | 43.87 | — (no ckpt) | — | — | 15k |

Note: "Gated Loss" = gated (post-PR#34) throughout. Noeg reference values: L32 3.7424 (Δ −0.0479), L96 3.6697 (Δ −0.1182). No L64 noeg pretrain was run.

**Key finding — gated D=512 vs vanilla D=768 in pretraining:**
At L64, vanilla D=768 (3.6386) beats gated D=512 (3.6709) by 0.032 nats. At L96, this
reverses: gated D=512 (3.6054) beats vanilla D=768 (3.7813) by 0.1759 nats. The pretrain
equivalence does not hold cleanly at any single depth, but the fine-tuning F1 advantage
of gated D=512 over vanilla D=768 is consistent at all depths (§5.2). Pretraining loss
and fine-tuning F1 dissociate here — see §6 analysis.

**Gated pretrain benefit grows monotonically with depth.** At D=512 the gated Δ vs vanilla progression is −0.0987 (L32) → −0.1222 (L64) → −0.1825 (L96): monotonically growing benefit. The noeg progression (L32/L96 only; no L64 noeg pretrain run) showed saturation (−0.0479 → −0.1182); adding embedding gates removes that saturation. At D=256, L96 noeg reaches −0.1693, suggesting the gated benefit is larger when the residual stream is narrowest — i.e., when the dilution bottleneck is tightest. See `archive/paper_outline.md` §6 note on the pretrain/finetune dissociation.

### Detailed pretrain rows

| Checkpoint | Val Loss | PPL | Top-1 Acc | Top-5 Acc |
|---|---:|---:|---:|---:|
| wikitext-103_gpt_L32_H8_emb256_steps20000_skip21-shock0.5-rlr50.0_lres0.5 | 4.0303 | 56.28 | 35.74% | 57.12% |
| wikitext-103_gpt_L32_H8_emb512_steps15000 | 3.7903 | 44.27 | 38.18% | 59.51% |
| wikitext-103_gpt_L32_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5_noeg *(noeg)* | 3.7424 | 42.20 | 38.40% | 60.13% |
| wikitext-103_gpt_L32_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5 *(gated, post-PR#34)* | 3.6916 | 40.11 | 38.87% | 60.44% |
| wikitext-103_gpt_L32_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_noemb_lres0.5 *(no embedding source)* | 3.7416 | 42.16 | 38.43% | 60.14% |
| wikitext-103_gpt_L32_H8_emb768_steps15000 | 3.6892 | 40.01 | 39.26% | 60.97% |
| wikitext-103_gpt_L32_H8_emb512_steps20000 *(archived)* | 3.7298 | 41.67 | 38.73% | 60.45% |
| wikitext-103_gpt_L32_H8_emb512_steps20000_skip21-shock0.5-rlr50.0_lres0.5 *(archived)* | 3.6708 | 39.28 | 39.34% | 61.05% |
| wikitext-103_gpt_L32_H8_emb768_steps20000 *(archived)* | 3.6401 | 38.10 | 40.60% | 62.08% |
| wikitext-103_gpt_L64_H8_emb512_steps15000 | 3.7931 | 44.39 | 38.58% | 59.85% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_seed2 *(seed 2)* | 3.7967 | 44.55 | 38.56% | 59.93% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_seed3 *(seed 3)* | 3.7499 | 42.52 | 38.89% | 60.05% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_seed4 *(seed 4)* | 3.7646 | 43.15 | 38.63% | 60.21% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_seed5 *(seed 5)* | 3.7365 | 41.95 | 38.80% | 60.41% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5 *(gated, post-PR#34)* | 3.6709 | 39.29 | 39.74% | 61.23% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_seed2 *(gated, seed 2)* | 3.7281 | 41.60 | 39.09% | 60.64% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_seed3 *(gated, seed 3)* | 3.6507 | 38.50 | 39.71% | 61.18% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_seed4 *(gated, seed 4)* | 3.7333 | 41.82 | 39.27% | 61.07% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_seed5 *(gated, seed 5; checkpoint lost before evaluation)* | — | — | — | — |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5 *(half-reach window)* | 3.6879 | 39.96 | 39.27% | 60.62% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_custom:2,3,4,5,6,7,8,9,10,13,15,16,17,18,19,36_lres0.5 *(data-mined, 16 distances)* | 3.6950 | 40.24 | 39.27% | 60.86% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_hybrid_lres0.5 *(hand-designed, 11 distances)* | 3.6946 | 40.23 | 39.06% | 60.72% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip63-shock0.5-rlr50.0_lres0.5 *(every predecessor)* | 3.6523 | 38.56 | 39.57% | 61.46% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_nores *(no residual carry)* | 3.6557 | 38.70 | 39.72% | 61.29% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-vec-shock0.5-rlr50.0_lres0.5 *(vector gates)* | 3.7126 | 40.96 | — | — |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_rlemb_lres0.5 *(reach-limited embedding)* | 3.6378 | 38.01 | 39.53% | 61.37% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_noemb_lres0.5 *(no embedding source)* | 3.6536 | 38.61 | 39.42% | 61.36% |
| wikitext-103_gpt_L64_H8_emb512_steps15000_lres0.5-rlr50.0 *(learnable residual at 0.5, no gates — did not train)* | 7.5330 | — | — | — |
| wikitext-103_gpt_L64_H8_emb512_steps15000_lres-rlr50.0 *(learnable residual at 1.0, no gates)* | 3.7975 | 44.59 | — | — |
| wikitext-103_gpt_L64_H8_emb768_steps15000 | 3.6386 | 38.04 | 40.32% | 62.05% |
| wikitext-103_gpt_L96_H8_emb256_steps15000 | 4.0386 | 56.75 | 35.56% | 56.29% |
| wikitext-103_gpt_L96_H8_emb256_steps15000_skip64-shock0.5-rlr50.0_lres0.5 | 3.8693 | 47.91 | 36.93% | 58.05% |
| wikitext-103_gpt_L96_H8_emb512_steps15000 | 3.7879 | 44.16 | 38.96% | 60.34% |
| wikitext-103_gpt_L96_H8_emb512_steps15000_skip64-shock0.5-rlr50.0_lres0.5_noeg *(noeg, old, pre-naming-switch)* | 3.6697 | 39.24 | 39.92% | 61.42% |
| wikitext-103_gpt_L96_H8_emb512_steps15000_skip64-shock0.5-rlr50.0_lres0.5 *(gated, post-PR#34)* | 3.6054 | 36.80 | 40.07% | 61.78% |
| wikitext-103_gpt_L96_H8_emb512_steps15000_skip64-shock0.5-rlr50.0_noemb_lres0.5 *(no embedding source)* | 3.6767 | 39.51 | 40.04% | 61.34% |
| wikitext-103_gpt_L96_H8_emb768_steps15000 | 3.7813 | 43.87 | 38.71% | 60.28% |

---

## OpenWebText Pretraining (val loss, limit=50 chunks)

L64 D=512, context=512. The loader takes the first 500 MB of OpenWebText (~125M tokens), matching WikiText-103's size, so this compares corpus type at equal budget. Gated (2026-10-11) is the current architecture; the noeg rows are the retired one, kept for the 25k schedule check only.

| L | D | Vanilla Loss | Vanilla PPL | Gated Loss | Gated PPL | Δ Loss | Pretrain Steps |
|--:|--:|-------------:|------------:|-----------:|----------:|-------:|----------------|
| 64 | 512 | 3.7286 | 41.62 | **3.6299** | 37.71 | **−0.0987** | 15k (gated, 2026-10-11) |
| 64 | 512 | 3.7286 | 41.62 | 3.6507 | 38.50 | −0.0779 | 15k (noeg, retired) |
| 64 | 512 | 3.5881 | 36.17 | 3.5283 | 34.07 | −0.0598 | 25k (noeg, retired) |

**vs WikiText-103 L64 D512 (15k):** Δ = −0.1222. The OpenWebText gated gap (−0.0987) is 19% smaller in absolute nats; the noeg-era figure of 36% is retired.

**Schedule-exhaustion ruled out (noeg runs; not repeated with the current architecture):** extending pretrain to 25k steps does NOT widen the gated/vanilla gap. The gap actually narrows slightly (−0.0779 → −0.0598) because vanilla improves more from extra training (−0.1405 nats) than gated does (−0.1224 nats). Gates saturate faster than the base model on this corpus — the smaller OpenWebText gap is structural, not an under-training artifact.

Note: val losses are on different val sets (OpenWebText vs WikiText-103) — absolute values are not comparable across datasets.

### Detailed pretrain rows

| Checkpoint | Val Loss | PPL | Top-1 Acc | Top-5 Acc |
|---|---:|---:|---:|---:|
| openwebtext_gpt_L64_H8_emb512_steps15000 | 3.7286 | 41.62 | 36.09% | 56.88% |
| openwebtext_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5 *(gated, 2026-10-11)* | 3.6299 | 37.71 | 37.04% | 57.98% |
| openwebtext_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_no-eg *(noeg, retired)* | 3.6507 | 38.50 | 36.73% | 57.78% |
| openwebtext_gpt_L64_H8_emb512_steps25000 | 3.5881 | 36.17 | 37.77% | 58.68% |
| openwebtext_gpt_L64_H8_emb512_steps25000_skip42-shock0.5-rlr50.0_lres0.5_no-eg *(noeg, retired)* | 3.5283 | 34.07 | 38.22% | 59.01% |

### TriviaQA rc fine-tune from OpenWebText (L64 D512, canonical: limit=3000, answerable-only, 1629 scored, final step)

| Run | EM | F1 | Val Loss (all) [LS=0.1] | Val Loss (ans only) [LS=0.1] | Scored | Source |
|---|---:|---:|---:|---:|---:|---|
| Vanilla L64 H=8 D=512, 15k steps (from OpenWebText) | 25.91% | 33.19% | 5.8029 | 3.5656 | 1629 | `evaluate.py` 2026-10-11 (re-score) |
| **Gated L64 H=8 D=512 skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps (from OpenWebText)** | **43.34%** | **49.93%** | 5.6120 | 2.9343 | 1629 | `evaluate.py` 2026-10-11 |

**Δ gated vs vanilla:** +17.43 pp EM, +16.74 pp F1 (~13 SE). Against the WikiText-103 pair
(45.58 → 48.75, +3.17): web pre-training costs the vanilla model 12.4 pp on TriviaQA and
costs the gated model nothing (49.93 against 48.75). The old-protocol table (limit=1000,
825 scored, noeg gated) read 32.41 / 35.06 and is retired.

Checkpoint names:
- `triviaqa_gpt_L64_H8_emb512_steps15000_from_openwebtext`
- `triviaqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_openwebtext`

### SQuAD 1.1 fine-tune from OpenWebText (L64 D512, limit=1000, final step)

| Run | EM | F1 | Val Loss (all) [LS=0.1] | Val Loss (ans only) [LS=0.1] | Scored | Source |
|---|---:|---:|---:|---:|---:|---|
| Vanilla L64 H=8 D=512, 15k steps (from OpenWebText) | 44.70% | 55.18% | 5.7148 | 2.7439 | 1000 | `evaluate.py` 2026-10-12 |
| **Gated L64 H=8 D=512 skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps (from OpenWebText)** | **55.00%** | **64.14%** | 5.7135 | 2.3553 | 1000 | `evaluate.py` 2026-10-11 |

**Δ gated vs vanilla:** +10.30 pp EM, +8.96 pp F1 (~6 SE), against +8.80 / +8.17 on WikiText-103.
Web pre-training lifts both arms on SQuAD (vanilla 52.17 → 55.18, gated 60.34 → 64.14) and the
gap is unchanged within noise. With TriviaQA (+16.74 against +3.17), the corpus control says the
gated gain is not WikiText-specific: it holds on web text, and on TriviaQA it is larger there.

Checkpoint name: `squad1_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_openwebtext`



---

## SQuAD v1.1 fine-tune from WikiText-103 pretrain

### Depth-scaling summary at D=512 (limit=1000)

| L  | Vanilla F1 | Gated F1 | Δ F1  | Vanilla EM | Gated EM | Δ EM  | Vanilla Val Loss | Gated Val Loss | Δ Loss |
|---:|-----------:|---------:|------:|-----------:|---------:|------:|-----------------:|---------------:|-------:|
| 32 |     47.44% |   58.35% |+10.91 |     37.70% |   48.10% |+10.40 |           2.8378 |         2.5309  | −0.3069  |
| 64 |     52.17% |   60.34% | +8.17 |     41.90% |   50.70% | +8.80 |           2.7731 |         2.4333  | −0.3398  |
| 96 |     51.06% |   62.93% |+11.87 |     40.80% |   53.00% |+12.20 |           2.7371 |         2.3678  | −0.3693  |

"Gated" = post-PR#34 default architecture throughout. All from shuffled `evaluate.py`, seed-42, limit=1000.

**Reading:** gated F1 gap: +10.91 (L32) → +8.17 (L64) → +11.87 (L96) pp.
All at 15k pretrain steps, context=512.

**Key dissociation (§6 Analysis):** fine-tune val loss is monotonically improving with
depth for both vanilla and gated — deeper models are better at next-token prediction.
Yet vanilla F1 does not monotonically improve with depth (L32 47.44% → L64 52.17% → L96 51.06%); gated F1 does (58.35% → 60.34% → 62.93%). This dissociation has a clean mechanistic explanation:

- **Vanilla L96 struggles** because 96 layers of transformation without shortcuts progressively dilutes the raw token features needed to pinpoint spans. The model gets better at language modeling (val loss keeps improving) but loses the positional sharpness needed for extraction.
- **Gated fixes exactly this** — direct paths from the raw embedding bypass the over-processing, so extractive F1 increases strictly with depth even as the base model gets too deep for vanilla to handle.

The non-monotonic vanilla F1 is therefore evidence *for* the mechanism, not a confound: the problem the gates are solving becomes more acute with depth. The Δ pattern (+10.91 → +8.17 → +11.87 pp) reflects this — L64 vanilla is still strong enough that the gate advantage is compressed; L96 vanilla degrades, so the gate rescues more performance.
The gated val-loss advantage on answer tokens is consistent across depth (−0.31 at L32, −0.34 at L64, −0.37 at L96), growing at L96 where gated models leverage the extra capacity most.

### Seeds at L64 D512 (backlog 22; seeds 2–3 on 2026-10-02, 4–5 on 2026-10-03)

Four more seeds of the headline pair, pre-train and SQuAD, same recipe as the
canonical seed (1337); the seed sets the initialisation and the data order. Final
step, `evaluate.py`; LR audited from the logs (fine-tune 1e-5, warmup 1000, on all
eight). Only the vanilla seed-2 trunk was interrupted (runtime death at step 6,500,
resumed). The seed-5 gated pre-train loss is missing: its trunk checkpoint was gone
before `evaluate.py` reached it (see *Checkpoints* below).

| seed | vanilla loss | gated loss | Δ loss | vanilla F1 | gated F1 | Δ F1 | vanilla EM | gated EM | Δ EM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1337 (canonical) | 3.7931 | 3.6709 | −0.122 | 52.17 | 60.34 | +8.17 | 41.90 | 50.70 | +8.80 |
| 2 | 3.7967 | 3.7281 | −0.069 | 48.28 | 53.55 | +5.27 | 38.30 | 44.40 | +6.10 |
| 3 | 3.7499 | 3.6507 | −0.099 | 50.51 | 61.12 | +10.61 | 39.10 | 50.30 | +11.20 |
| 4 | 3.7646 | 3.7333 | −0.031 | 52.81 | 57.31 | +4.50 | 42.60 | 48.30 | +5.70 |
| 5 | 3.7365 | lost | — | 48.42 | 60.38 | +11.96 | 38.50 | 50.50 | +12.00 |
| **mean ± sd** | 3.768 ± 0.026 | 3.696 ± 0.040 (n=4) | **−0.080 ± 0.039 (n=4)** | 50.44 ± 2.08 | 58.54 ± 3.15 | **+8.10 ± 3.25** | 40.08 ± 2.00 | 48.84 ± 2.57 | **+8.76 ± 2.87** |

Reading. The gap is positive on every seed, on loss and on both task metrics; the
paired mean of +8.1 pp F1 has a standard error of 1.45 pp over five seeds (5.6 SE),
so the headline survives seeding. Seed-to-seed spread is large: 3.2 pp of gated F1
and 3.3 pp of paired gap, against a 1.5 pp evaluation standard error, so training
noise dominates evaluation noise at this scale and single-run gaps under about 5 pp
should not be read as real. The gated arm spreads more than the vanilla one (3.2
against 2.1 pp). Seeds 2 and 4, the two weak gated draws (53.55, 57.31), are also the
two with the worst gated pre-training loss (3.728, 3.733): within one architecture
loss and F1 move together; the dissociation the paper reports is between
architectures. The canonical seed sits near the middle on every column, so the
paper's single-seed tables are representative; §5.7 carries the seeded gap and §5.2 quotes it as its
uncertainty.

*Gate distributions across seeds.* Of the three gated trunks whose checkpoints
survive (1337, 2, 4), the re-anchoring zone at targets 42–49 that §5.5 and §6.1
describe is present in full in 1337 (embedding gate 1.81, innovation mass 26.4,
α 0.104), partially in seed 4 (1.31, 22.3, 0.565 with the residual far more open),
and absent in seed 2 (0.66, 14.4, 0.011), which instead has the reach-limited
model's structure almost number for number (embedding gates 0.72 at targets 31–41,
α 0.155 through the middle). F1 orders the same way: 60.34, 57.31, 53.55. So the
zone is seed-dependent, not a property of the architecture or of the reach, and on
three trunks a stronger zone goes with a better model. That is suggestive, not
established; §5.5 and §6.1 are reworded to say the zone is what the canonical trunk
built and that seeds vary.

*Checkpoints.* The seed-3 and seed-5 gated trunk and fine-tune directories were
empty on Drive after their sessions ended (seed 3 found 2026-10-02; seed 5's trunk
was already missing when its own `evaluate.py` ran, `[SKIP] Checkpoint not found`,
while the fine-tune evaluated from the runtime's cache). In both batches the lost
pair was the last one written before the runtime shut down, which fits Colab's
Drive mount losing write-back data that has not finished uploading when the
runtime is torn down; the runbook now flushes the mount after every training
launch. The F1 and EM numbers are the `evaluate.py` record and stand; the seed-5
gated pre-training loss is unrecoverable and the loss statistics above use four
seeds.

### Topology vs Width (D=512 gated vs D=768 vanilla, limit=1000)

A gated D=512 model vs a vanilla model with 50% more width (~2.25× more parameters):

| L  | Gated D=512 F1 | Vanilla D=768 F1 | Δ F1  | Gated D=512 EM | Vanilla D=768 EM | Δ EM  |
|---:|---------------:|-----------------:|------:|---------------:|-----------------:|------:|
| 32 |         58.35% |           49.87% | +8.48 |         48.10% |           40.10% | +8.00 |
| 64 |         60.34% |           55.81% | +4.53 |         50.70% |           45.20% | +5.50 |
| 96 |         62.93% |           52.58% | +10.35 |         53.00% |           42.30% | +10.70 |

**Reading:** gated D=512 beats vanilla D=768 at every depth — a model with <4K extra
scalar parameters outperforms one with ~50% more parameters. All at 15k pretrain, context=512.
Gated D=512 F1 is monotonically increasing with depth (58.35% → 60.34% → 62.93%).
The Δ vs vanilla D=768 is not monotonic (+8.48 → +4.53 → +10.35 pp F1) because vanilla D=768
F1 is anomalously high at L64 (55.81% vs 49.87% at L32 and 52.58% at L96).
Note: in pretraining loss, vanilla D=768 leads gated D=512 at L32/L64, but gated D=512
overtakes vanilla D=768 at L96 (3.6054 vs 3.7813). Fine-tuning F1 favours gated at all
depths — pretraining parity is not required for the topology-vs-width finding.

---

### L96 D=768

| Run | EM | F1 | Limit | Pretrain | Fine-tune | Source |
|---|---|---|---|---|---|---|
| Vanilla L96 H=8 D=768, 15k steps | 42.30% | 52.58% | 1000 | wikitext-103 15k steps | squad1 15k steps | `evaluate.py` 2026-05 |

Best checkpoint: step 6500 (val loss 2.5155).

Checkpoint name: `squad1_gpt_L96_H8_emb768_steps15000_from_wikitext-103`

**Topology vs width at L96:** gated D=512 (62.93%) beats vanilla D=768 (52.58%) by **+10.35 pp F1**, +10.70 pp EM. Noeg D=512 (59.07%) beats D=768 by +6.28 pp F1.

---

### L96 D=512

| Run | EM | F1 | Val Loss (ans only) [LS=0.1] | Limit | Source |
|---|---:|---:|---:|---:|---|
| Vanilla L96 H=8 D=512, 15k steps | 40.80% | 51.06% | 2.7371 | 1000 | `evaluate.py` 2026-09-19 |
| Gated no-eg L96 H=8 D=512 skip=64, shock=0.5, lres=0.5, 15k steps | 48.70% | 59.07% | 2.4445 | 1000 | `evaluate.py` 2026-06-18 |
| **Gated L96 H=8 D=512 skip=64, shock=0.5, lres=0.5, 15k steps *(post-PR#34)*** | **53.00%** | **62.93%** | 2.3678 | 1000 | `evaluate.py` 2026-09-19 |
| Gated L96 H=8 D=512 **no embedding source** (no embedding skip gates at all), skip=64, shock=0.5, lres=0.5, 15k steps | 52.20% | 62.64% | 2.4452 | 1000 | `evaluate.py` 2026-10-01 |

**Δ no-eg vs vanilla:** +8.60 pp EM, +8.71 pp F1.
**Δ gated vs vanilla:** +12.70 pp EM, +12.45 pp F1. ← canonical new-architecture number.
**Δ gated vs noeg:** +4.10 pp EM, +3.74 pp F1.

⚠️ **Vanilla discrepancy:** old vanilla (2026-05) showed 47.68% F1 vs new 51.06% — +2.68 pp gap on the same checkpoint. Cause: evaluation methodology change (2026-06-10 shuffle). The 2026-05 number used the unshuffled first-N head of SQuAD; the 2026-06-18 number uses seed-42 shuffle. Fine-tune LR was 1e-5 in both cases. Old number superseded.

Checkpoint names:
- `squad1_gpt_L96_H8_emb512_steps15000_from_wikitext-103`
- `squad1_gpt_L96_H8_emb512_steps15000_skip64-shock0.5-rlr50.0_lres0.5_no-eg_from_wikitext-103`
- `squad1_gpt_L96_H8_emb512_steps15000_skip64-shock0.5-rlr50.0_lres0.5_from_wikitext-103`

### L96 D=512 (archived, 2026-05 runs)

⚠️ Pre-shuffle evaluation (unshuffled first-N SQuAD rows). Same checkpoints as above; superseded by 2026-06-18 shuffled re-evaluation.

| Run | EM | F1 | Limit | Source |
|---|---:|---:|---:|---|
| Vanilla L96 H=8 D=512, 15k steps | 37.70% | 47.68% | 1000 | `evaluate.py` 2026-05 |
| Gated (no-eg) L96 H=8 D=512 skip=64, shock=0.5, gates-lr-mult=50, lres=0.5, 15k steps | 48.90% | 59.12% | 1000 | `evaluate.py` 2026-05 |

### L96 D=256

| Run | EM | F1 | Limit | Pretrain | Fine-tune | Source |
|---|---|---|---|---|---|---|
| Vanilla L96 H=8 D=256, 15k steps | 22.00% | 31.33% | 1000 | wikitext-103 15k steps | squad1 15k steps lr=5e-6 | `evaluate.py` 2026-05 |
| Gated L96 H=8 D=256 skip=64 (contig), shock=0.5, gates-lr-mult=50, learn-residual init=0.5, 15k steps | 33.80% | 43.20% | 1000 | wikitext-103 15k steps | squad1 15k steps lr=5e-6 | `evaluate.py` 2026-05 |

**Δ gated vs vanilla:** +11.80 pp EM, +11.87 pp F1.

Checkpoint names:
- `squad1_gpt_L96_H8_emb256_steps15000_from_wikitext-103`
- `squad1_gpt_L96_H8_emb256_steps15000_skip64-shock0.5-rlr50.0_lres0.5_from_wikitext-103`

### L64 D=768

| Run | EM | F1 | Limit | Pretrain | Fine-tune | Source |
|---|---|---|---|---|---|---|
| Vanilla L64 H=8 D=768, 15k steps | 45.20% | 55.81% | 1000 | wikitext-103 15k steps | squad1 15k steps | `evaluate.py` 2026-09-19 |

Checkpoint name: `squad1_gpt_L64_H8_emb768_steps15000_from_wikitext-103`

Note: vanilla D=768 F1 (56.17%) is within 3.53 pp of gated D=512 (59.70%), supporting
the topology-vs-width claim.

### L64 D=512

| Run | EM | F1 | Val Loss (all) [LS=0.1] | Val Loss (ans only) [LS=0.1] | Scored | Source |
|---|---:|---:|---:|---:|---:|---|
| Vanilla L64 H=8 D=512, 15k steps | 41.90% | 52.17% | 6.4609 | 2.7731 | 1000 | `evaluate.py` 2026-09-19 |
| Vanilla L64 H=8 D=512, 15k steps, **seed 2** | 38.30% | 48.28% | 6.3492 | 2.7842 | 1000 | `evaluate.py` 2026-10-02 |
| Vanilla L64 H=8 D=512, 15k steps, **seed 3** | 39.10% | 50.51% | 6.4199 | 2.7901 | 1000 | `evaluate.py` 2026-10-02 |
| Vanilla L64 H=8 D=512, 15k steps, **seed 4** | 42.60% | 52.81% | 6.3230 | 2.7519 | 1000 | `evaluate.py` 2026-10-03 |
| Vanilla L64 H=8 D=512, 15k steps, **seed 5** | 38.50% | 48.42% | 6.4305 | 2.8078 | 1000 | `evaluate.py` 2026-10-03 |
| Gated (no-eg) L64 H=8 D=512 skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps *(pre-shuffle ref)* | 49.90% | 59.70% | — | — | 1000 | `evaluate.py` 2026-05 |
| **Gated L64 H=8 D=512 skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps** | **50.70%** | **60.34%** | 6.4004 | 2.4333 | 1000 | `evaluate.py` 2026-09-19 |
| Gated L64 H=8 D=512 skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps, **seed 2** | 44.40% | 53.55% | 6.3255 | 2.5256 | 1000 | `evaluate.py` 2026-10-02 |
| Gated L64 H=8 D=512 skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps, **seed 3** | 50.30% | 61.12% | 6.3987 | 2.4409 | 1000 | `evaluate.py` 2026-10-02 |
| Gated L64 H=8 D=512 skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps, **seed 4** | 48.30% | 57.31% | 6.4384 | 2.4293 | 1000 | `evaluate.py` 2026-10-03 |
| Gated L64 H=8 D=512 skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps, **seed 5** | 50.50% | 60.38% | 6.4094 | 2.4438 | 1000 | `evaluate.py` 2026-10-03 |
| Gated L64 H=8 D=512 **skip=21** (half reach), shock=0.5, rlr=50, lres=0.5, 15k steps | 48.00% | 57.94% | 6.6995 | 2.4721 | 1000 | `evaluate.py` 2026-09-19 |
| Gated L64 H=8 D=512 **custom** (16 mined distances), shock=0.5, rlr=50, lres=0.5, 15k steps | 48.10% | 57.70% | 6.5695 | 2.4758 | 1000 | `evaluate.py` 2026-09-19 |
| Gated L64 H=8 D=512 **hybrid** (distances 2–8, 12, 18, 27, 40), shock=0.5, rlr=50, lres=0.5, 15k steps | 46.10% | 55.51% | 6.5261 | 2.5434 | 1000 | `evaluate.py` 2026-09-19 |
| Gated L64 H=8 D=512 **skip=63** (every predecessor), shock=0.5, rlr=50, lres=0.5, 15k steps | 50.80% | 60.92% | 6.5180 | 2.4507 | 1000 | `evaluate.py` 2026-09-19 |
| Gated L64 H=8 D=512 **nores** (no residual carry, no α), skip=42, shock=0.5, rlr=50, 15k steps | 49.30% | 59.44% | 6.4851 | 2.4677 | 1000 | `evaluate.py` 2026-10-02 |
| Gated L64 H=8 D=512 **vector gates** (one per dimension), skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps | 46.30% | 55.87% | 6.5417 | 2.5246 | 1000 | `evaluate.py` 2026-09-22 |
| Gated L64 H=8 D=512 **reach-limited embedding** (embedding limited to the pattern's reach), skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps | 48.20% | 58.19% | 6.4225 | 2.4759 | 1000 | `evaluate.py` 2026-09-26 |
| Gated L64 H=8 D=512 **no embedding source** (no embedding skip gates at all), skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps | 50.10% | 60.41% | 6.3060 | 2.4724 | 1000 | `evaluate.py` 2026-09-30 |
| **Residual only** L64 H=8 D=512 (learnable α init 1.0, no skip gates), 15k steps | 39.50% | 50.87% | 6.4902 | 2.7504 | 1000 | `evaluate.py` 2026-09-23 |
| ↳ same ckpt, bf16 innovations (`SKIP_FP8_INNOV=0`) | 50.40% | 60.52% | 6.3916 | 2.4318 | 1000 | `evaluate.py` 2026-07-27 |
| ↳ same ckpt, **fp8** innovations (`SKIP_FP8_INNOV=1`) | 50.60% | 60.57% | 6.3919 | 2.4305 | 1000 | `evaluate.py` 2026-07-27 |
| Gated **sparse** L64 H=8 D=512 skip=21 (Contiguous-21), shock=0.5, rlr=50, lres=0.5, 15k steps | 48.00% | 57.94% | 6.6995 | 2.4721 | 1000 | `evaluate.py` 2026-09-19 |

**Δ gated vs vanilla:** +8.90 pp EM, +8.49 pp F1 (~8.5 SE — highly significant).

**Half-reach window (skip=21) — the loss/F1 dissociation, measured.** At 49% of the
edges (~20 sources per layer against ~41), contiguous-21 keeps almost all of the
gated advantage on every loss-like metric and barely half of it on the task:

| Metric | Vanilla | Contiguous-21 | Contiguous-42 | Gain retained |
|---|---:|---:|---:|---:|
| Pre-train val loss | 3.7931 | 3.6879 | 3.6709 | 86.1% |
| Fine-tune val loss (answer tokens) | 2.7731 | 2.4721 | 2.4333 | 88.6% |
| SQuAD EM | 41.90% | 48.00% | 50.70% | 69.3% |
| SQuAD F1 | 52.17% | 57.94% | 60.34% | 70.6% |

**Data-mined pattern (16 distances, 836 gates).** 57.70 F1 / 48.10 EM / 2.4758
answer-token val loss. Against contiguous-21 it is −0.24 pp F1 and +0.10 pp EM
using **20% fewer gates** (836 against 1,050) — indistinguishable on quality at
n=1000, where the F1 standard error is ~1.5 pp. The defensible statement is
*equal quality at a smaller budget*. Per 100 gates it retains 8.10 pp of F1 gain
against contiguous-21's 6.72 and the dense default's 5.81.

⚠️ **The order of these two flips with the scoring rule.** At the val-loss minimum
Custom led Contiguous-21 by 0.56 pp; at the last step Contiguous-21 leads by 0.24.
Decode is not bit-reproducible either — the same checkpoint re-scored moved 0.11 pp.
Nothing separates these two patterns on quality; only the gate count does.

**Hand-designed pattern (11 distances, 572 gates).** 55.51 F1 / 46.10 EM / 2.5434
answer-token val loss; pre-train 3.6946. Per 100 gates it retains **7.15** pp of F1
gain — ahead of both contiguous windows, behind Custom's 8.10. Both non-contiguous
patterns pair a dense short-range block with a few long distances (reach 40 and
36); contiguous-21 stops at 21. On pre-training loss Hybrid and Custom are
identical (3.6946 vs 3.6950) at 572 against 836 gates, while F1 separates them by
2.19 pp — about 1.5 standard errors, and the one gap in this table that survives
a change of scoring rule.

All four patterns on every metric (gain retained relative to contiguous-42):

| Metric | Hybrid (572) | Custom (836) | Contiguous-21 (1,050) | Contiguous-63 (1,953) |
|---|---:|---:|---:|---:|
| Pre-train val loss | 80.6% | 80.3% | 86.1% | 115.2% |
| Fine-tune val loss (answer tokens) | 67.6% | 87.5% | 88.6% | 94.9% |
| SQuAD EM | 47.7% | 70.5% | 69.3% | 101.1% |
| SQuAD F1 | 40.9% | 67.7% | 70.6% | 107.1% |
| F1 gain per 100 gates | 7.15 | 8.10 | 6.72 | 5.48 |

Fine-tune answer loss orders the patterns as F1 does; pre-train loss does not — it
puts Custom and Hybrid level and Contiguous-63 ahead of the dense default, neither
of which holds on the task.

**Residual only (learnable α init 1.0, no gates).** 50.87 F1 / 39.50 EM /
2.7504 answer-token loss; pre-train 3.7975. That is 1.30 pp of F1 *below* vanilla
(0.87 SE) with pre-training loss unchanged — the throttle contributes nothing on
its own, and §5.2's +8.17 pp belongs to the routing.

The learned α profiles are the more interesting output
(`tools/compare_residual_scales.py`, step 14,999):

| | mean | median | below 0.1 | L1–8 | max |
|---|---:|---:|---:|---:|---:|
| gated (skip42) | 0.166 | 0.014 | 43/64 | 0.62 | 1.53 |
| residual only | 1.270 | 0.969 | 0/64 | 3.28 | 18.05 |

Same parameter, same LR multiplier, opposite regimes. α collapses in the gated
model because the gates give the carry somewhere to hand off to; with no gates it
stays near 1 through the middle and amplifies early layers instead — the model's
only remaining way to keep token identity alive across 64 layers. This is the
control §6.1's collapse claim previously lacked.

**Per-layer α profiles — every canonical depth, and the L64 fine-tunes (2026-09-24).**
`tools/compare_residual_scales.py --buckets 16`, step 14,999, TensorBoard only, read from
`G:\My Drive\skip_gate_transformer_outputs` locally (no Colab needed). Layers 1-indexed as
TensorBoard labels them.

*Depth.* The three-part shape — early layers at or above init, a collapsed middle, a ramp
over the last two or three layers — holds at every depth. The collapsed fraction does not
grow with depth; it sits near two-thirds at all three.

| run | median | < 0.1 | < 0.01 | max (layer) | layers > 1.0 | last three |
|---|---:|---:|---:|---:|---|---|
| L32 skip21 | 0.038 | 21/32 (66%) | 13/32 | 2.73 (L1) | 1, 9, 24, 32 | 0.000, 0.167, 1.332 |
| L64 skip42 | 0.014 | 43/64 (67%) | 30/64 | 1.53 (L64) | 4, 6, 64 | 0.063, 0.504, 1.535 |
| L96 skip64 | 0.021 | 59/96 (61%) | 45/96 | 4.26 (L66) | 4, 5, 6, 7, 8, 66, 85, 94, 95, 96 | 1.177, 1.051, 1.393 |
| L64 residual only (control) | 0.968 | 0/64 (0%) | 0/64 | 18.05 (L1) | 1, 2, 3, 4, 5, 6, 7, 22, 28, 31, 32, 34, 36, 51, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64 | 1.341, 1.510, 1.655 |

*Task.* Fine-tuning inherits the pretrain profile; medians and collapsed counts match to the
third decimal. The old "Δα < 0.05 at every depth" holds through the collapsed middle and
fails at the layers that stay open.

| run | median | < 0.1 | max | max \|Δα\| vs trunk | layers \|Δα\| > 0.05 | max \|Δα\| in L13–60 |
|---|---:|---:|---:|---:|---:|---:|
| pretrain trunk | 0.0142 | 43/64 | 1.535 | — | — | — |
| SQuAD 1.1 | 0.0131 | 43/64 | 1.595 | 0.171 (L63) | 8/64 | 0.091 |
| TriviaQA rc | 0.0141 | 44/64 | 1.670 | 0.312 (L4) | 11/64 | 0.077 |
| HotpotQA | 0.0136 | 43/64 | 1.534 | 0.115 (L63) | 6/64 | 0.087 |

What this changes in §6.1's account, point by point:

1. **The collapse needs the gates and is depth-consistent.** 61–67% of layers below 0.1 at
   every gated depth against 0/64 in the control, whose middle sits flat at 0.92–0.98.
2. **The end ramp is real but is not the discriminator.** L64 goes 0.063 → 0.504 → 1.535
   over its last three layers, which drift cannot produce — but the control ramps too
   (1.00 → 1.66 over L57–64). What differs between the two is the middle, not the end.
3. **The collapsed fraction is flat in depth**, not "75% of depth" and not growing. There is
   no corroboration of §5.3 here; instead, a fixed third of the layers keeps a residual at
   every depth.
4. **The middle is not uniform, and the early region is not a smooth transition.** L96 has
   a second island of residual at L61–66, and its L66 = 4.26 is the largest α measured
   anywhere. L64's first six layers run 0.84, 0.00, 0.35, 1.27, 0.29, 1.02 — several well
   above init, one fully closed — and L96's L4–8 run 3.3, 2.8, 2.0, 1.5, 1.1.
5. **The layer-0 ≈ 50 artefact was never a config quirk.** The control reproduces it as
   L1 = 18.05: with no gates, a deep model amplifies the embedding at its first layer to keep
   token identity alive. With embedding gates, L1 = 0.84. That is the cleanest statement of
   what the embedding gates do.
6. **Task adaptation lives in the open layers.** Through L13–60 the three tasks stay within
   0.08–0.09 of the trunk at every layer. TriviaQA moves L4 by 0.31 and L6 by 0.26; SQuAD and
   HotpotQA move L63 by 0.12–0.17.

Raw bucket means (16 buckets), for the record:
```
L32 skip21     L1-2 1.367  L3-4 0.471  L5-6 0.544  L7-8 0.117  L9-10 0.708  L11-12 0.017  L13-14 0.004  L15-16 0.002  L17-18 0.056  L19-20 0.024  L21-22 0.073  L23-24 1.326  L25-26 0.015  L27-28 0.000  L29-30 0.001  L31-32 0.750
L64 skip42     L1-4 0.615  L5-8 0.620  L9-12 0.302  L13-16 0.073  L17-20 0.213  L21-24 0.020  L25-28 0.006  L29-32 0.000  L33-36 0.003  L37-40 0.011  L41-44 0.179  L45-48 0.036  L49-52 0.058  L53-56 0.000  L57-60 0.000  L61-64 0.526
L96 skip64     L1-6 1.474  L7-12 0.846  L13-18 0.338  L19-24 0.138  L25-30 0.172  L31-36 0.003  L37-42 0.000  L43-48 0.000  L49-54 0.243  L55-60 0.000  L61-66 0.855  L67-72 0.104  L73-78 0.005  L79-84 0.070  L85-90 0.207  L91-96 0.634
L64 control    L1-4 5.511  L5-8 1.048  L9-12 0.918  L13-16 0.843  L17-20 0.886  L21-24 0.922  L25-28 0.945  L29-32 0.958  L33-36 0.954  L37-40 0.957  L41-44 0.957  L45-48 0.963  L49-52 0.976  L53-56 1.004  L57-60 1.054  L61-64 1.426
L64 SQuAD      L1-4 0.575  L5-8 0.587  L9-12 0.277  L13-16 0.065  L17-20 0.215  L21-24 0.021  L25-28 0.005  L29-32 0.000  L33-36 0.003  L37-40 0.010  L41-44 0.124  L45-48 0.035  L49-52 0.057  L53-56 0.000  L57-60 0.000  L61-64 0.587
L64 TriviaQA   L1-4 0.492  L5-8 0.483  L9-12 0.241  L13-16 0.070  L17-20 0.223  L21-24 0.022  L25-28 0.007  L29-32 0.000  L33-36 0.003  L37-40 0.012  L41-44 0.152  L45-48 0.032  L49-52 0.052  L53-56 0.000  L57-60 0.000  L61-64 0.553
L64 HotpotQA   L1-4 0.570  L5-8 0.579  L9-12 0.276  L13-16 0.064  L17-20 0.219  L21-24 0.021  L25-28 0.006  L29-32 0.000  L33-36 0.003  L37-40 0.011  L41-44 0.133  L45-48 0.036  L49-52 0.061  L53-56 0.000  L57-60 0.000  L61-64 0.556
```

**Learnable residual at 0.5 without gates — did not train (2026-09-22).** Loss
10.93 → 7.61 by step 2,500, then flat at 7.53 through step 15,000 (vanilla: 3.79).
Every `ResidualScale/L*` tag ends within 0.001 of its 0.5 initialisation. With no
gates the only inter-layer path is `x = 0.5*x + innov`, attenuating an innovation
by 0.5^k over k layers — a half-life of ~1.4 layers — so a 64-layer model behaves
like a 2-layer one, and the gradient reaching the residual scalars vanishes with
the signal. Not a training bug: the configuration is pathological at this depth.
The attribution ablation uses α init 1.0 instead (`_lres-rlr50.0`).

**Vector gates (one per dimension, skip=42).** 55.87 F1 / 46.30 EM / 2.5246
answer-token loss; pre-train 3.7126. Against the scalar default that is −4.47 pp
F1 and 0.042 nats worse on pre-training — retaining 45% of the gain over vanilla
at 319x the gate parameters (915,008 against 2,873).

It is also 2.4x slower per step: 1,180 ms against 498 (fwd 690 against 140, bwd
470 against 339), from each run's profiler scalars in TensorBoard. Part of that is
implementation — the layer-fused Triton kernel covers scalar gates only
(`model.py`, `fused_layer_kernel and gate_type == "scalar"`), so vector gates fall
back to one launch per source. The scalar figure is corroborated by the skip=63
run from a later session at 520 ms/step; the May vanilla D=512 run reads 1,235
ms/step on older hardware and is not comparable.

**Reach-limited embedding (`--reach-limited-embedding`; the embedding limited to the pattern's reach).**
58.19 F1 / 48.20 EM / 2.4759 answer-token loss; pre-train 3.6378. Against the
canonical trunk (embedding unlimited) that is **−2.15 pp F1** (−2.50 EM, +0.043 answer-token
loss) with pre-training loss **0.033 nats better** (3.6378 against 3.6709) — the
§5.4 dissociation again, from one flag. For scale, 0.033 nats is what 50% more
width buys at this depth (§5.4: 3.6386 at D=768), and that too loses on F1.

Every run to date exposed the embedding to every layer regardless of the window:
`_get_skip_sources` applied only the minimum distance to source −1, so at L64/skip42
the embedding fed targets 1–63. The flag applies the maximum too (targets 1–41).
The trained default model opens its embedding gates beyond the reach hardest at
targets 42–49 (0-based; layers 43–50 as TensorBoard labels them) — reaching 3.1 against an initialisation of 0.5, then closed (median 0.009). That band sits exactly at
the skip42 window edge, which first read as a relay compensating for the window.
The every-predecessor run says otherwise: skip63, where every earlier innovation
is directly reachable from those layers, opens the same band just as hard
(targets 42–49 mean 1.69, max 2.61, against 1.81 / 3.08 for skip42; L50–63 closed in
both). The band is a depth effect — the model re-anchors on token identity at
about two-thirds depth — and layer-to-layer edges do not substitute for it. Where
they do substitute is earlier: skip63's L1–41 embedding gates average 0.65 against
skip42's 1.05. Removing the deep route helps language modelling; what it does to
extraction depends on the task (below).

Set beside skip63 the SQuAD trade is stark. Cutting the 22 embedding gates at targets
42–63 (layers 43–64) costs 2.15 pp F1; adding 231 layer-to-layer gates (skip63 over
skip42) returns +0.58 pp, within noise. Pre-training loss orders the three the other
way round — reach-limited 3.6378 < skip63 3.6523 < canonical 3.6709 — and F1 the reverse.

**Cross-task (2026-09-29).** TriviaQA rc and HotpotQA fine-tuned from the same two
trunks, final step:

| task | reach-limited | unlimited (canonical) | Δ F1 | n | Δ in SE |
|---|---:|---:|---:|---:|---:|
| SQuAD 1.1 | 58.19 | 60.34 | −2.15 | 1000 | 1.4 |
| TriviaQA rc | 49.53 | 48.75 | +0.78 | 1629 | 0.6 |
| HotpotQA | 64.12 | 64.58 | −0.46 | 1000 | 0.3 |

The SQuAD cost does not carry across tasks: TriviaQA moves the other way and HotpotQA
is flat, both inside a standard error, and the three-task mean is −0.61 pp. The
reading is therefore narrower than the SQuAD run suggested: the deep embedding route
is one the trained model opens hard at two-thirds depth and that skip63 cannot
substitute for, but removing it has no consistent downstream cost — the 2.15 pp on
SQuAD is a single-seed result that the other two tasks do not reproduce. What is
consistent is the pre-training side: limiting the reach improves loss by 0.033 nats.

**Gate distributions, unlimited vs reach-limited (2026-09-29).** Read from the two trunk
checkpoints (`latest.pt`, step 15,000); the SQuAD fine-tunes reproduce every number below
to two decimals, so this is what pre-training built. Targets 0-based; softplus values;
gates initialised at 0.5.

| | unlimited | reach-limited |
|---|---:|---:|
| embedding skip gate, mean over targets 1–10 | 3.54 | 1.50 |
| embedding skip gate, targets 31–41 (last within reach) | 0.22 | 0.71 |
| embedding skip gate, targets 42–49 | 1.81 (peak 3.08) | — |
| innovation-gate mass per target, targets 1–20 / 21–41 | 3.1 / 7.1 | 3.7 / 8.4 |
| innovation-gate mass per target, targets 42–49 | **26.4** | 14.2 |
| innovation-gate mass per target, targets 50–63 | 16.0 | 16.0 |
| longest innovation gate (distance 42), mean over targets 42–63 | 0.28 | 0.17 |
| innovation gate mean at distances 2–5 / 31–41 | 0.58 / 0.31 | 0.68 / 0.23 |
| residual scalar α, targets 0–7 | 0.62 | **1.90** |
| residual scalar α, targets 20–41 | 0.019 | 0.059 |
| residual scalar α, targets 42–49 | 0.104 | 0.001 |
| residual scalar α, targets 60–63 | 0.53 | 0.64 |
| α below 0.1 | 43/64 | 42/64 |

Reading. The unlimited model builds a re-anchoring zone at targets 42–49: the embedding
gates open there to a mean of 1.8, the residual re-opens (the §6.1 island), and
innovation-gate mass peaks at 26 against ~16 deeper in. The reach-limited model has
nothing there — α 0.001, half the innovation mass, no embedding route — and does not
substitute with its longest gates, which are lower. It compensates earlier and more
locally: the residual three times as open over targets 0–7, the embedding gates three
times as open just before the reach ends, a fifth more innovation mass over 1–41, and
mass shifted toward short distances. With a mid-network re-anchor available the model
lets the residual go early and re-injects token identity at two-thirds depth; without
one it keeps the residual carrying identity from the input. Two different solutions,
indistinguishable downstream on two of three tasks. Corollary: the §6.1 α island at
two-thirds depth is embedding-induced — it exists where the embedding re-enters and is
absent in the model that has no embedding route there.

**Decision (2026-09-29, disclose and recommend).** The unlimited reach is how the
implementation was built — the code applied only the minimum skip distance to the
embedding source — not the intended design, which treats the embedding as an ordinary
source of the pattern. The paper reports every result on the architecture as trained
and says so; it recommends the principled form for future work, which this ablation
finds equivalent within noise on fine-tuned quality, better on pre-training loss, and
uniform across patterns. Not retraining (9 headline / 32 cited runs) for a null result.
§3.5's counts are corrected to the built form (63 embedding skip gates at L64; totals
473 / 1,849 / 4,160). Branch `exp/windowed-embedding`; SQuAD 2026-09-26, TriviaQA and
HotpotQA 2026-09-29.

**No embedding source (2026-09-30, backlog 30, stage 1: L64, three tasks).** The third arm of the
embedding question: `--no-embedding-source` drops the source entirely — no embedding
skip gates, no `skip_emb_ln` — so the residual stream is the only route for token
identity and the skip gates route innovations only. Same recipe otherwise
(`feat/no-embedding-source`, `_noemb`). Final step:

| L64 D512 | embedding skip gates | pre-train loss | SQuAD F1 | TriviaQA rc F1 | HotpotQA F1 |
|---|---:|---:|---:|---:|---:|
| no embedding source (`_noemb`) | 0 | 3.6536 | 60.41 | 49.89 | 63.73 |
| reach-limited (`_rlemb`) | 41 | 3.6378 | 58.19 | 49.53 | 64.12 |
| unlimited (canonical) | 63 | 3.6709 | 60.34 | 48.75 | 64.58 |
| vanilla | — | 3.7931 | 52.17 | 45.58 | 59.84 |
| Δ none − unlimited | | −0.017 nats | +0.07 (0.05 SE) | +1.14 (0.9 SE) | −0.85 (0.6 SE) |

*n = 1,000 / 1,629 / 1,000; SE ≈ 1.5 / 1.2 / 1.5 pp. EM: SQuAD 50.10 / 48.20 / 50.70; TriviaQA 42.85 / 43.09 / 41.38; HotpotQA 49.70 / 50.20 / 51.30.*

At L64 the embedding source contributes nothing measurable on any of the three tasks:
without it the model is +0.07 / +1.14 / −0.85 pp F1 against the canonical, every gap
under one standard error, three-task mean +0.12 pp, and it pre-trains 0.017 nats
better. The innovation skip gates and the residual-stream gates carry the whole gated
gain over vanilla on their own (+8.24 / +4.31 / +3.89 pp). Against the reach-limited
arm the picture is the same on TriviaQA and HotpotQA; only SQuAD separates the arms,
where the reach-limited model is −2.15 pp below both others (1.4 SE), suggestive and
not established. The historical no-embedding-gate deltas (+6.0 pp at L32, +3.9 at
L96; pre-PR#34, `best.pt`, checkpoints gone) were confounded — the L32 pair bundles
the residual-init change, the others compare across architectures and scoring rules —
and the one clean June pair, SQuAD L64, was already flat (59.70 vs 60.34).

**Stage 2 (2026-10-01): L32 and L96 without the source.** Same recipe, final step;
canonical (embedding unlimited) in the second column of each pair.

| depth | pre-train loss, none / canonical | Δ | SQuAD F1, none / canonical | Δ (SE) | TriviaQA F1, none / canonical | Δ (SE) |
|---|---:|---:|---:|---:|---:|---:|
| L32 | 3.7416 / 3.6916 | **+0.050** | 52.79 / 58.35 | **−5.56 (3.7)** | — | — |
| L64 | 3.6536 / 3.6709 | −0.017 | 60.41 / 60.34 | +0.07 (0.05) | 49.89 / 48.75 | +1.14 (0.9) |
| L96 | 3.6767 / 3.6054 | **+0.071** | 62.64 / 62.93 | −0.29 (0.2) | 50.82 / 52.14 | −1.32 (1.1) |

*EM, none / canonical: L32 SQuAD 43.20 / 48.10; L96 SQuAD 52.20 / 53.00; L96 TriviaQA
44.38 / 45.92. HotpotQA at L64 is in the stage-1 table (63.73 / 64.58).*

Reading. The embedding source is depth-dependent. At L32 it is load-bearing: without
it the trunk loses 0.050 nats and SQuAD loses 5.56 pp, 3.7 SE — and the numbers land
on the June no-embedding-gate run almost exactly (3.7424 / 52.36), so the June L32
finding was real and not the residual-init confound. At L96 it carries pre-training
(0.071 nats, the largest trunk gap in this file) but not fine-tuned quality (−0.29 and
−1.32 pp, both inside noise). At L64 it does nothing on any of three tasks, and the
trunk is marginally better without it — though the canonical L64 trunk (3.6709) is
the weakest of the six L64 D=512 gated trunks in the pre-train table (skip63 3.6523,
rlemb 3.6378, nores 3.6557), so some of the L64 null is where that one draw sits.
Vanilla at L32 is 47.44 F1: without the source the gated L32 model keeps +5.35 pp of
its +10.91 pp gain; the other half is the embedding route.

**Residual profiles without the source (2026-10-01, trunks, `latest.pt`).** Every depth
rebuilds the §6.1 control's surge at layer 1: α₁ = 44.6 / 49.7 / 55.5 at L32 / L64 / L96
against 2.73 / 0.84 / 0.70 in the canonical trunks; α₂–α₄ then collapse (0.69, 0.03,
0.09 at L32), so the amplified embedding survives only through the first layers'
innovations, which the gates route like any other source. Collapsed fraction (α < 0.1)
0.53 / 0.61 / 0.65 without against 0.66 / 0.67 / 0.61 with. Innovation-gate mass per
target: L32 4.2 without vs 6.1 with (−31%); L64 10.1 vs 11.0; L96 17.2 vs 17.4. Reading:
the proxy route through early innovations substitutes for the embedding at 64 and 96
layers; at 32 the gates open a third less and quality falls.

**Decision (2026-10-01).** The source stays. The stop rule fired at L32, so the paper's
architecture is as trained — the embedding is a skip-gate source — and the nine
headline runs and the §5.5 ablations stand. The embedding story becomes one ablation
with a depth axis: the embedding route is what a shallow gated model needs to reach
its quality; a deep one builds the equivalent from innovations alone (§6.1's
re-anchoring zone) and uses the route only for pre-training. The reach-limited arm
(L64 only: 58.19 / 49.53 / 64.12) stays as the second row of the L64 table; it no
longer carries a recommendation. `--no-embedding-source` and `--reach-limited-embedding`
stay as ablation flags, default off. Stage 3 (retraining the ablations without the
source) is cancelled. `backlog.md` 30 closed.

**Routing states instead of innovations (backlog 31, closed 2026-10-05).** A flag that made the
gates read each layer's post-residual state instead of its innovation, L64 D512, canonical
recipe otherwise. Both arms diverged by step 400: summed states compound about 1.5× per layer
(stream norm 2.6e8 at layer 63 against 44 for innovations, at init), because with a residual
carry a state already contains every earlier state and additive routing re-adds it once per
source. Ill-posed rather than ill-conditioned, so not rerun; the argument is in paper §4 and
§3.1, the flag and its code were removed, and a DenseFormer-style variant (a gated weighted
average of states *replacing* the carry) is future work. Full account in `backlog.md` 31.

**No residual carry (nores).** 59.44 F1 / 49.30 EM / 2.4677 answer-token loss, with
pre-training loss 0.015 nats *better* than the gated default (3.6557 against 3.6709).
Removing the residual entirely, not shrinking α but deleting it, costs 0.90 pp of F1,
which is 0.6 SE, and retains 89% of the gated model's gain over vanilla. The gate
recipe is unchanged; with no carry the minimum skip distance drops to 1, the embedding
gate becomes the only route into layer 0, and the output head is one more gate target
that reads the final window through its own gates. This supersedes `paper_experiments.md`
EXP-9's "residual is load-bearing; worst", which was a mid-training judgement.

*Rerun on the fixed model (2026-10-02, backlog 32).* The first nores pair (3.6628 /
59.24 F1 / 49.40 EM, 2026-09-20) was trained with the head reading the input to the
last block, so that block never trained (PR #60). Rerun from scratch with the head as
gate target 64: 3.6557 / 59.44 / 49.30. The dead block had cost 0.007 nats and 0.2 pp;
every reading above is unchanged.

**Every predecessor (skip=63, 1,953 gates).** 60.92 F1 / 50.80 EM, i.e. +0.58 pp F1
over the default window at 13% more gates — 0.39 SE, no gain.
Pre-train loss, by contrast, keeps improving: 3.6523 is the best of any L64 D=512
configuration measured, 0.019 nats below the default. So the window saturates on
the task well before it saturates on language modelling, and §3.3's
`floor(2L/3)` sits at the plateau rather than at an arbitrary point. Per 100 gates
it retains 5.48 pp against the default's 5.81 — among contiguous windows,
efficiency peaks at the default rather than at the smallest, so a sparse pattern
is not automatically the efficient one. Budget-matched controls — Contiguous-16
(825 gates) and Contiguous-11 (575) — remain the clean test of the non-contiguous
patterns' per-gate advantage; see `backlog.md`.

Its pre-training loss is 0.017 nats off the dense model — indistinguishable for
practical purposes — while its F1 is 3.73 pp lower. Choosing a skip pattern on
loss therefore systematically overstates how well it will do the task, which is
why §5.5's pattern comparison is run through fine-tuning
rather than on pre-training loss alone.

All-token val loss for contiguous-21 (6.6942) is *worse* than vanilla's (6.4633) —
the only row here where that happens. The sparse run is a poorer next-token
predictor overall while still extracting better than vanilla.

The retained-mass proxy (`tools/score_skip_patterns.py`) predicted ~78% recovery
for contiguous-21 from 72.9% retained gate mass. It is calibrated against pretrain
loss, where it is sound but conservative (actual 86.1%); against F1 it over-predicts
by ~21 points. Pick patterns with it; never quote it as an F1 estimate.


**fp8 inference A/B — quality-neutral.** Same checkpoint, fp8 vs bf16 innovation storage at inference: +0.20 pp EM, +0.05 pp F1, answer-token loss unchanged (2.4305 vs 2.4318). At n=1000 the EM standard error is ±1.6 pp, so the deltas are ~0.13 SE — indistinguishable, and fp8 is the marginally-higher one on all three metrics (no systematic drop). Confirms fp8 innovation storage is lossless in practice (e4m3 on layernormed innovations). It is applied **by default at inference** (GPU, no-grad) and auto-disabled during training / on CPU (fp8 has no backward); `SKIP_FP8_INNOV=0` force-disables. Its purpose is a +15–18% batched forward latency win — see `docs/triton_perf_analysis.md` §4.

Checkpoint names:
- `squad1_gpt_L64_H8_emb512_steps15000_from_wikitext-103`
- `squad1_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103`
- `squad1_gpt_L64_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5_from_wikitext-103`
- `squad1_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_custom:2,3,4,5,6,7,8,9,10,13,15,16,17,18,19,36_lres0.5_from_wikitext-103`
- `squad1_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_hybrid_lres0.5_from_wikitext-103`
- `squad1_gpt_L64_H8_emb512_steps15000_skip63-shock0.5-rlr50.0_lres0.5_from_wikitext-103`

### L32 D=768

| Run | EM | F1 | Limit | Pretrain | Fine-tune | Source |
|---|---|---|---|---|---|---|
| Vanilla L32 H=8 D=768, 15k steps | 41.80% | 52.33% | 500 | wikitext-103 **20k steps** | squad1 15k steps | `evaluate.py` 2026-05 |

Checkpoint name: `squad1_gpt_L32_H8_emb768_steps15000_from_wikitext-103`

Note: vanilla D=768 F1 (52.33%) is below gated D=512 (55.84%), consistent with
the topology-vs-width pattern at L32.

### L32 D=512

| Run | EM | F1 | Limit | Pretrain | Fine-tune | Source |
|---|---|---|---|---|---|---|
| Vanilla L32 H=8 D=512, 15k steps | 41.80% | 51.94% | 500 | wikitext-103 **20k steps** | squad1 15k steps | `evaluate.py` 2026-05 |
| Gated L32 H=8 D=512 skip=21 (contig), shock=0.5, gates-lr-mult=50, learn-residual init=0.5, 15k steps | 46.20% | 55.84% | 500 | wikitext-103 **20k steps** | squad1 15k steps | `evaluate.py` 2026-05 |

**Δ gated vs vanilla:** +4.40 pp EM, +3.90 pp F1.

⚠️ **Methodology note:** L32 pretrain ran for **20k steps** while L64 and L96 pretrain
ran for **15k steps**. See `docs/paper_experiments.md` EXP-2 for the rerun plan.

Checkpoint names:
- `squad1_gpt_L32_H8_emb512_steps15000_from_wikitext-103`
- `squad1_gpt_L32_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5_from_wikitext-103`

---

## TriviaQA rc fine-tune from WikiText-103 pretrain (EXP-7)

Evaluates task generalization: same WikiText-103 L64 pretrain checkpoints as the SQuAD
runs, fine-tuned on TriviaQA rc instead. TriviaQA rc uses Wikipedia passages guaranteed
to contain the answer — structurally similar to SQuAD but harder (open-domain, multiple
valid aliases). F1/EM use max score over all `normalized_aliases`.

**Evaluation note (updated 2026-06-11):** TriviaQA uses distant supervision — the answer
is in the full Wikipedia article but often not in the ~480-token truncated context window.
Canonical evaluation: `--limit 3000 --answerable-only` (seed-42 shuffle, filter to rows
where any alias appears in the truncated context). At ctx=512 approximately 1629 of 2686
context-bearing rows pass the filter (~61%). Standard error ≈ 1.0 pp. This isolates
extraction ability from parametric recall. An additional 314 rows (of 3000) have no
Wikipedia context at all and are always skipped. Pre-2026-06-11 numbers used an
unshuffled first-N subset and no answerable filter — they are archived below and superseded.

### L64 D=512, canonical numbers (limit=3000, answerable-only, ~1629 scored)

| Run | EM | F1 | Val Loss (all) [LS=0.1] | Val Loss (ans only) [LS=0.1] | Scored | Source |
|---|---:|---:|---:|---:|---:|---|
| Vanilla L64 H=8 D=512, 15k steps | 39.04% | 45.58% | 6.7839 | 3.1237 | 1629 | `evaluate.py` 2026-09-19 |
| Gated (no-eg) L64 H=8 D=512 skip=42, shock=0.5, lres=0.5, 15k steps | 40.52% | 48.03% | 6.3849 | 3.0761 | 1629 | `evaluate.py` 2026-06-11 |
| **Gated L64 H=8 D=512 skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps *(post-PR#34)*** | **41.38%** | **48.75%** | 6.4037 | 3.0306 | 1629 | `evaluate.py` 2026-09-29 |
| Gated L64 H=8 D=512 **no embedding source** (no embedding skip gates at all), skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps | 42.85% | 49.89% | 6.4326 | 3.0310 | 1629 | `evaluate.py` 2026-09-30 |

**Δ gated vs vanilla:** +2.34 pp EM, +3.17 pp F1 (~2.6 SE — significant).
**Δ gated (no-eg) vs vanilla:** +1.48 pp EM, +2.45 pp F1 (~2.0 SE).
**Δ gated vs noeg:** +0.86 pp EM, +0.72 pp F1 (~0.6 SE — marginal).
Val losses confirm ranking: gated (3.0306) < noeg (3.0761) < vanilla (3.1237) on answer tokens.

**Validity rerun (2026-09-29, backlog 29).** The gated fine-tune was re-run in place on current
code — June run directory removed, same trunk, same recipe, same seed — and scored at the
final step: 48.75% F1 / 41.38% EM against the June checkpoint's 48.81% / 42.05% (final-step
re-score of 2026-09-19). Within 0.06 pp F1; the June result is validated and the rerun is now
the checkpoint on Drive, so it is the row above. Every derived number in this file uses it.

Checkpoint names:
- `triviaqa_gpt_L64_H8_emb512_steps15000_from_wikitext-103`
- `triviaqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5_lres0.5_no-eg_from_wikitext-103`
- `triviaqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103` *(canonical gated, post-PR#34, rlr=50)*
- `triviaqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5_lres0.5_from_wikitext-103` *(rlr=1.0 variant: 42.17% EM / 48.96% F1 — within noise)*

**SQuAD reference (same pretrain checkpoint):** vanilla 52.17% F1 / gated 60.34% F1 (Δ +8.17 pp).
TriviaQA answerable-only Δ (+3.44 pp) is smaller than SQuAD (+8.49 pp) at L64 — consistent with
TriviaQA being harder (open-domain, long alias lists, harder passage alignment). At L96 this gap closes.

### L64 D=512 vs D=768, archived pre-2026-06-11 (unshuffled, no answerable filter)

⚠️ These used the unshuffled first-N head (biased easier) and no answerable filter. Superseded by the canonical table above. Kept for reference only.

| Run | EM | F1 | Scored | Source |
|---|---:|---:|---:|---|
| Vanilla L64 H=8 D=512, 15k steps | 26.67% | 31.92% | 825 | `evaluate.py` 2026-05 |
| Gated L64 H=8 D=512 skip=42, shock=0.5, rlr50, lres=0.5, 15k steps | 30.42% | 36.20% | 825 | `evaluate.py` 2026-05 |
| Vanilla L64 H=8 D=768, 15k steps | 32.36% | 37.93% | 825 | `evaluate.py` 2026-05 |

### D=768 vanilla at L64 and L96, canonical (limit=3000, answerable-only, ~1629 scored)

| Run | EM | F1 | Val Loss (all) [LS=0.1] | Val Loss (ans only) [LS=0.1] | Scored | Source |
|---|---:|---:|---:|---:|---:|---|
| Vanilla L64 H=8 D=768, 15k steps | 30.51% | 37.52% | 6.5319 | 3.4049 | 1629 | `evaluate.py` 2026-09-20 |
| Vanilla L96 H=8 D=768, 15k steps | 43.28% | 49.15% | 6.6339 | 3.0024 | 1629 | `evaluate.py` 2026-10-14 |

Checkpoint names: `triviaqa_gpt_L64_H8_emb768_steps15000_from_wikitext-103`,
`triviaqa_gpt_L96_H8_emb768_steps15000_from_wikitext-103` (backlog 24, done 2026-10-14).

**Topology vs width:** at L64, gated D=512 (48.75% F1) beats vanilla D=768 (37.52% F1) by
**+11.23 pp F1**, +10.87 pp EM. At L96, gated D=512 (52.14%) beats vanilla D=768 (49.15%) by
**+2.99 pp F1** (2.5 SE), +2.64 pp EM. The wider baseline moves the other way from the
D=512 one with depth: vanilla D=512 falls 45.58 → 38.10 while vanilla D=768 rises
37.52 → 49.15, so on TriviaQA the two vanilla rows are not ordered the same way at the
two depths. One seed per cell; answer-token loss (3.40 → 3.00) agrees with the D=768 rise.
Strikingly, vanilla D=768 scores *below* vanilla D=512 (45.43% F1) — widening actually hurts on TriviaQA at L64.
This contrasts with SQuAD, where vanilla D=768 (56.17%) outperforms vanilla D=512 (52.17% F1) by +4 pp.

### L96 D=512, canonical (limit=3000, answerable-only, ~1629 scored)

| Run | EM | F1 | Val Loss (all) [LS=0.1] | Val Loss (ans only) [LS=0.1] | Scored | Source |
|---|---:|---:|---:|---:|---:|---|
| Vanilla L96 H=8 D=512, 15k steps | 30.76% | 38.10% | 6.8161 | 3.4794 | 1629 | `evaluate.py` 2026-09-19 |
| **Gated L96 H=8 D=512 skip=64, shock=0.5, rlr=50, lres=0.5, 15k steps** | **45.92%** | **52.14%** | 6.4352 | 2.9666 | 1629 | `evaluate.py` 2026-09-13 |
| Gated L96 H=8 D=512 **no embedding source** (no embedding skip gates at all), skip=64, shock=0.5, rlr=50, lres=0.5, 15k steps | 44.38% | 50.82% | 6.3813 | 2.9839 | 1629 | `evaluate.py` 2026-10-01 |

**Δ gated vs vanilla:** +15.22 pp EM, +14.12 pp F1.

Checkpoint names:
- `triviaqa_gpt_L96_H8_emb512_steps15000_from_wikitext-103`
- `triviaqa_gpt_L96_H8_emb512_steps15000_skip64-shock0.5-rlr50.0_lres0.5_from_wikitext-103`

### L96 D=512, archived pre-2026-06-23 (limit=500, 392 scored)

⚠️ Pre-canonical evaluation (small sample, no answerable filter, pre-shuffle, old architecture). Superseded by canonical section above.

| Run | EM | F1 | Val Loss (all) [LS=0.1] | Val Loss (ans only) [LS=0.1] | Scored | Pretrain | Fine-tune | Source |
|---|---:|---:|---:|---:|---:|---|---|---|
| Vanilla L96 H=8 D=512, 15k steps | 25.26% | 29.79% | 6.5404 | 3.6252 | 392 | wikitext-103 15k steps | triviaqa rc 15k steps lr=1e-5 | `evaluate.py` 2026-05 |
| Gated L96 H=8 D=512 skip=64 (contig), shock=0.5, gates-lr-mult=50, learn-residual init=0.5, 15k steps | 28.57% | 34.62% | 6.4398 | 3.5668 | 392 | wikitext-103 15k steps | triviaqa rc 15k steps lr=1e-5 | `evaluate.py` 2026-05 |

**Δ gated vs vanilla (archived):** +3.31 pp EM, +4.83 pp F1.

### Depth-scaling on TriviaQA (canonical methodology)

| L  | Vanilla F1 | Gated F1 | Δ F1 | Vanilla D=768 F1 | Gated − D=768 | Sample | Notes |
|---:|-----------:|---------:|-----:|-----------------:|--------------:|--------|-------|
| 64 | 45.58% | 48.75% | +3.17 | 37.52% | +11.23 | 1629 scored (limit=3000 answerable-only) | Post-PR#34, rlr=50, 2026-09-29 rerun (rlr=1.0 variant: 48.96%, val-min rule) |
| 96 | 38.10% | 52.14% | +14.04 | 49.15% | +2.99 | 1629 scored (limit=3000 answerable-only) | Gated post-PR#34, rlr=50; D=768 done 2026-10-14 |

The figure renderer (`docs/figures/render_figure_triviaqa.py`) parses the first three columns
of this table; the D=768 values are hardcoded in it and must be kept in step with this row.

Reach-limited embedding variant at L64 (§5.5 ablation, same trunk pair): **49.53% F1 / 43.09% EM**,
1629 scored, final step, `evaluate.py` 2026-09-29 — +0.78 pp over the unlimited 48.75%. See the
Reach-limited embedding entry under §5.5 for the three-task comparison.

**Reading:** TriviaQA shows the **same depth-amplification pattern as SQuAD** at L96.
Vanilla F1 *falls* from L64 to L96 (45.58% → 38.10%, −7.48 pp); gated F1 *rises*
(48.75% → 52.14%, +3.39 pp). The Δ expands from +3.17 pp at L64 to +14.04 pp at L96.
Vanilla degrades more severely on TriviaQA than on SQuAD with depth (−7.48 pp vs −1.11 pp),
consistent with TriviaQA's exact-match alias scoring being more sensitive to residual-stream
dilution of token identity features. Supersedes the earlier "no amplification" conclusion
from pre-canonical 2026-05 runs (limit=500, no answerable filter, old architecture, smaller Δ numbers).

Both rows use rlr=50 for consistency with all other depth-scaling runs. The rlr=1.0 variant at L64 gives 48.96% F1 (Δ +3.53 pp) — within noise.

### LR sweep at L64 D=512 (exploratory, limit=500, 392 scored)

Tests whether the gated/vanilla gap depends on the fine-tune LR. **Not a paper-recipe
candidate** — included to document the LR-regime sensitivity we observed.

| LR | Vanilla F1 | Gated F1 | Δ F1 | Notes |
|---:|---:|---:|---:|---|
| 1e-5 | 25.77% | 31.39% | +5.62 | No detectable overfitting; best.pt ≈ step 15k. |
| 5e-5 | 35.77% | 36.68% | +0.91 | Non-trivial overfitting after step 6–8k; best.pt = val-loss minimum (may not coincide with F1 peak). |

**Reading (with caveats below):** at lr=1e-5 the gated win is +5.62 pp F1. At lr=5e-5
vanilla gains +10.0 pp F1 from the LR boost while gated gains only +5.3 pp, collapsing
the Δ to +0.91 pp — within the limit=500 standard error (~2 pp), i.e. statistically
indistinguishable from zero.

**Important caveats — do not over-interpret:**

1. **`best.pt` is val-loss-selected, not F1-selected.** At lr=5e-5 the val-loss minimum
   may coincide with the F1 peak by luck, not by design. The vanilla F1 number here may
   be artificially favourable.
2. **lr=5e-5 overfits substantially** — train loss drops while val loss rises after
   ~6-8k steps. The model is partially memorizing, not generalizing. Not a viable
   fine-tune recipe.
3. **Sample size SE.** The +0.91 pp Δ is noise-bound; would need limit=1000 rescoring
   to confirm.

Checkpoint names (lr=5e-5):
- `triviaqa_gpt_L64_H8_emb512_steps15000_from_wikitext-103_lr5e-5`
- `triviaqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103_lr5e-5_no_lrm`

---

## SQuAD L96 D=512 cross-reference at limit=500

Spot-check of the canonical L96 D=512 SQuAD numbers at smaller sample, for consistency
with the TriviaQA limit=500 runs above.

| Run | EM | F1 | Val Loss (all) [LS=0.1] | Val Loss (ans only) [LS=0.1] | Sample | Source |
|---|---:|---:|---:|---:|---:|---|
| Vanilla L96 H=8 D=512, 15k steps | 39.20% | 50.33% | 6.3091 | 2.7507 | 500 | `evaluate.py` 2026-05 |
| Gated L96 H=8 D=512 skip=64 (contig), shock=0.5, gates-lr-mult=50, learn-residual init=0.5, 15k steps | 48.40% | 59.46% | 6.2282 | 2.4393 | 500 | `evaluate.py` 2026-05 |

**Δ at limit=500:** +9.20 pp EM, +9.13 pp F1. Consistent with the canonical limit=1000
value (Δ = +11.44 pp F1) within sample-subset variance.

**Cross-task contrast at matched (L96, limit=500):** SQuAD Δ = +9.13 pp F1 vs
TriviaQA Δ = +4.83 pp F1. Same model, same depth, same evaluation budget — the gated
benefit on SQuAD is roughly **2× larger** than on TriviaQA at L96.

---

## Skip-pattern ablation (L96 D=256) — ARCHIVED, superseded

⚠️ **Superseded and removed from the paper.** This family has no embedding gates
(the runs predate the default), so it does not measure the architecture the paper
advocates, and it reports pre-training loss only. §5.5 now runs the comparison at
L64 D=512 with embedding gates and SQuAD F1 — see `paper_experiments.md` EXP-11.
Retained here as a record of what was run; do not cite these numbers.

All runs share the same config (shock=0.5, gates-lr-mult=50, learnable-residual init=0.5)
and differ only in skip pattern. Val loss measured on WikiText-103 val set (limit=50 chunks).
Step times measured on RTX PRO 6000 Blackwell with the layer-fused Triton kernel,
except contig-64 which is a pre-fusion baseline (⏳ re-measure pending).

| Pattern | Sources/layer | Val loss | Δ vs vanilla | % of contig-64 gain | Step time |
|---|---:|---:|---:|---:|---|
| Vanilla | 0 | 4.0386 | — | — | 207 ms |
| Hybrid (sparse) | 12 | 3.9532 | −0.0854 | 50.4% | 280 ms |
| Custom (data-mined, sparse) | 16 | ⏳ | ⏳ | ⏳ | 291 ms |
| Contig-32 (dense, half-reach) | ~30 | 3.9053 | −0.1333 | 78.7% | 352 ms |
| Contig-64 (dense, full-reach) | ~63 | 3.8693 | −0.1693 | 100% | ⏳ |

### Checkpoint names

| Pattern | Checkpoint |
|---|---|
| Vanilla | `wikitext-103_gpt_L96_H8_emb256_steps15000` |
| Hybrid | `wikitext-103_gpt_L96_H8_emb256_steps15000_skip64-shock0.5-rlr50.0_hybrid_lres0.5` |
| Custom | `wikitext-103_gpt_L96_H8_emb256_steps15000_skip64-shock0.5-rlr50.0_custom 2,3,4,5,6,7,8,9,10,11,12,13,60,61,62,63_lres0.5` |
| Contig-32 | `wikitext-103_gpt_L96_H8_emb256_steps15000_skip32-shock0.5-rlr50.0_lres0.5` |
| Contig-64 | `wikitext-103_gpt_L96_H8_emb256_steps15000_skip64-shock0.5-rlr50.0_lres0.5` |

---

## L32 D=512 and D=768 — 15k steps, context=512 (EXP-2 rerun)

These runs resolve the step-count confound (L32 was previously at 20k, L64/L96 at 15k).
All three are now at 15k steps. Note: context=512 here vs context=256 for L64/L96 — the
depth-scaling comparison carries a residual context-length confound until L64/L96 are
rerun at context=512 or L32 at context=256.

### Pretraining (wikitext-103, 15k steps, context=512)

| Checkpoint | Val Loss | PPL | Top-1 Acc | Top-5 Acc |
|---|---:|---:|---:|---:|
| wikitext-103_gpt_L32_H8_emb512_steps15000 | 3.7903 | 44.27 | 38.18% | 59.51% |
| wikitext-103_gpt_L32_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5 | 3.7424 | 42.20 | 38.40% | 60.13% |
| wikitext-103_gpt_L32_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5_emb-gate *(old arch, with L0→L1 gate)* | 3.7094 | 40.83 | 38.70% | 60.56% |
| wikitext-103_gpt_L32_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5 *(post-PR#34, no L0→L1 gate)* | 3.6916 | 40.11 | 38.87% | 60.44% |
| wikitext-103_gpt_L32_H8_emb768_steps15000 | 3.6892 | 40.01 | 39.26% | 60.97% |

Δ noeg vs vanilla D=512: −0.0479 loss. Δ gated (post-PR#34) vs vanilla: −0.0987 loss (Δ gated old arch: −0.0809). Removing the redundant L0→L1 gate adds a further −0.0178 on top. Δ gated (post-PR#34) vs noeg: −0.0508.
residual_scale_0 collapsed from ~45 to ~1.8 under the gated model, confirming the L0 spike was compensating for the structural
exclusion of base_emb from the gate routing.
Note: vanilla D=768 (3.6892) leads gated D=512 (3.7424) by 0.053 nats — the pretrain
equivalence does not hold at L32. Fine-tuning F1 still favours gated (+5.94 pp).

### Fine-tuning (SQuAD 1.1, from 15k context=512 pretrain)

| Run | EM | F1 | Val Loss (ans only) [LS=0.1] | Limit | Source |
|---|---:|---:|---:|---:|---|
| Vanilla L32 H=8 D=512 | 37.70% | 47.44% | 2.8378 | 1000 | `evaluate.py` 2026-09-19 |
| Gated no-eg L32 H=8 D=512 skip=21, shock=0.5, lres=0.5 | 42.70% | 52.36% | — | 1000 | `evaluate.py` 2026-05 |
| **Gated L32 H=8 D=512 skip=21, shock=0.5, lres=0.5 *(post-PR#34)*** | **48.10%** | **58.35%** | **2.5309** | 1000 | `evaluate.py` 2026-09-19 |
| Gated L32 H=8 D=512 **no embedding source** (no embedding skip gates at all), skip=21, shock=0.5, lres=0.5 | 43.20% | 52.79% | 2.6444 | 1000 | `evaluate.py` 2026-10-01 |
| Vanilla L32 H=8 D=768 | 40.10% | 49.87% | 2.7510 | 1000 | `evaluate.py` 2026-09-19 |

**Δ gated vs vanilla:** +11.60 pp EM, +11.33 pp F1.
**Δ gated vs noeg:** +5.40 pp EM, +5.37 pp F1.
**Topology vs width:** gated D=512 (58.35%) beats vanilla D=768 (49.87%) by +8.48 pp F1.

Checkpoint names:
- `squad1_gpt_L32_H8_emb512_steps15000_from_wikitext-103` (vanilla)
- `squad1_gpt_L32_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5_from_wikitext-103` (gated, post-PR#34)

- `squad1_gpt_L32_H8_emb768_steps15000_from_wikitext-103`

### Archived: 20k context=256 pretrain fine-tunes (superseded by above)

| Run | EM | F1 | Limit | Source |
|---|---|---|---|---|
| Vanilla L32 H=8 D=512 (_20kpre) | 42.00% | 52.04% | 500 | `evaluate.py` 2026-05 |
| Gated L32 H=8 D=512 skip=21 (_20kpre) | 46.00% | 55.71% | 500 | `evaluate.py` 2026-05 |
| Vanilla L32 H=8 D=768 (_20kpre) | 41.60% | 52.06% | 500 | `evaluate.py` 2026-05 |

Checkpoint names:
- `squad1_gpt_L32_H8_emb512_steps15000_from_wikitext-103_20kpre`
- `squad1_gpt_L32_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5_from_wikitext-103_20kpre`
- `squad1_gpt_L32_H8_emb768_steps15000_from_wikitext-103_20kpre`

---

## HotpotQA distractor fine-tune from WikiText-103 pretrain

Multi-hop QA: 10 paragraphs per question (2 gold + 8 distractors). Gold paragraphs
reordered first at cache-build time so head-truncation preserves answer-relevant content.
Single canonical answer; scored with standard SQuAD normalization (no alias list).

### L64 D=512, canonical numbers (limit=1000, shuffled, 1000 scored) ⚠️ old arch

Canonical evaluation uses seed-42 shuffle + `--limit 1000`. HotpotQA gold-first reordering means ~100% answerable; `--answerable-only` not used.

| Run | EM | F1 | Val Loss (all) [LS=0.1] | Val Loss (ans only) [LS=0.1] | Scored | Source |
|---|---:|---:|---:|---:|---:|---|
| Vanilla L64 H=8 D=512, 15k steps | 46.00% | 59.84% | 6.2542 | 2.3330 | 1000 | `evaluate.py` 2026-09-19 |
| Gated (no-eg) L64 H=8 D=512 skip=42, shock=0.5, lres=0.5, 15k steps | 48.50% | 62.21% | 5.8329 | 2.1769 | 1000 | `evaluate.py` 2026-06-11 |
| **Gated L64 H=8 D=512 skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps** | **51.30%** | **64.58%** | 6.0562 | 2.1664 | 1000 | `evaluate.py` 2026-09-11 |
| Gated L64 H=8 D=512 **reach-limited embedding**, skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps | 50.20% | 64.12% | 6.2017 | 2.1710 | 1000 | `evaluate.py` 2026-09-29 |
| Gated L64 H=8 D=512 **no embedding source** (no embedding skip gates at all), skip=42, shock=0.5, rlr=50, lres=0.5, 15k steps | 49.70% | 63.73% | 5.9631 | 2.1788 | 1000 | `evaluate.py` 2026-09-30 |

**Δ gated vs vanilla:** +5.30 pp EM, +4.74 pp F1 (~3.2 SE — significant).
**Δ gated (no-eg) vs vanilla:** +2.80 pp EM, +2.55 pp F1 (~2.6 SE — significant).
**Δ gated vs noeg:** +1.90 pp EM, +1.72 pp F1 (~1.7 SE — marginal).

**Absolute F1 is much higher than TriviaQA** (60–64% vs 45–52% across depths; 45–49% at L64) despite HotpotQA being
multi-hop. HotpotQA answers are short single-phrase extractions (same as SQuAD), whereas
TriviaQA requires matching against a large alias list and its Wikipedia passages are harder
to align to the question. Also: HotpotQA gold-first reordering puts answer-relevant content
first in the truncated window (~100% extractable), while TriviaQA ctx=512 is only ~61% extractable.

**The gated Δ (+4.74 pp F1 vs vanilla) is larger than the noeg Δ (+2.55 pp F1)**,
consistent with persistent direct access to raw embeddings helping token identity
maintenance across multiple reasoning hops.

Note: old arch (with L0→L1 gate) gave 65.83% F1 at n=1000 (2026-06-11). The −1.9 pp vs new arch
is attributable to removal of the L0→L1 gate (borderline significant at n=1000, SE ~1.5 pp).

Checkpoint names:
- `hotpotqa_gpt_L64_H8_emb512_steps15000_from_wikitext-103` (vanilla)
- `hotpotqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5_lres0.5_no-eg_from_wikitext-103` (noeg)
- `hotpotqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103` (gated)

### Depth-scaling and topology vs. width on HotpotQA (canonical methodology, 2026-10-13)

Backlog 34: the L96 pair and the vanilla D=768 column, so HotpotQA carries the same two
comparisons as SQuAD (§5.2, §5.3) on a task whose absolute F1 sits at SQuAD's level. All
four are fine-tunes of §5.2's existing trunks (lr=1e-5, 15k steps, label smoothing 0.1,
rlr=50 on the gated run), scored at the final step, limit=1000, seed-42 shuffle. The two
L64 D=512 rows are the canonical ones above.

| L  | Vanilla F1 | Gated F1 | Δ F1 | Vanilla D=768 F1 | Gated − D=768 | Sample | Notes |
|---:|-----------:|---------:|-----:|-----------------:|--------------:|--------|-------|
| 64 | 59.84% | 64.58% | +4.74 | 62.11% | +2.47 | 1000 scored (limit=1000, seed-42 shuffle) | D=512 pair 2026-09-19 / 2026-09-11; D=768 2026-10-13 |
| 96 | 60.20% | 65.21% | +5.01 | 59.93% | +5.28 | 1000 scored (limit=1000, seed-42 shuffle) | All three 2026-10-13 |

EM, vanilla / gated / D=768: L64 46.00 / 51.30 / 47.80; L96 45.50 / 51.50 / 46.50. The figure
renderer (`docs/figures/render_figure_hotpotqa.py`) parses this table, all three F1 columns.

| Run | EM | F1 | Val Loss (all) [LS=0.1] | Val Loss (ans only) [LS=0.1] | Scored | Source |
|---|---:|---:|---:|---:|---:|---|
| Vanilla L64 H=8 D=768, 15k steps | 47.80% | 62.11% | 6.1067 | 2.3504 | 1000 | `evaluate.py` 2026-10-13 |
| Vanilla L96 H=8 D=512, 15k steps | 45.50% | 60.20% | 6.1666 | 2.3561 | 1000 | `evaluate.py` 2026-10-13 |
| **Gated L96 H=8 D=512 skip=64, shock=0.5, rlr=50, lres=0.5, 15k steps** | **51.50%** | **65.21%** | 6.0388 | 2.1810 | 1000 | `evaluate.py` 2026-10-13 |
| Vanilla L96 H=8 D=768, 15k steps | 46.50% | 59.93% | 6.2131 | 2.3770 | 1000 | `evaluate.py` 2026-10-13 |

Each of the three new checkpoints was scored twice in the same session; the second
scoring is the canonical one. F1 moved by 0.07, 0.25 and 0.02 pp between the two, with the
val losses identical, the generative-decoding spread noted under Methodology.

**Reading.** The gated gain is the same at both depths: +4.74 pp at L64, +5.01 at L96 (3.2
and 3.4 SE). Neither architecture's F1 moves with depth at D=512 (vanilla +0.36, gated +0.63
pp), so HotpotQA behaves like SQuAD, not TriviaQA: no depth amplification, and no vanilla
collapse at L96. Width does not help here: at L64 the 50% wider baseline gains 2.27 pp over
vanilla D=512 and still trails gated D=512 by 2.47 pp (1.7 SE); at L96 it gains nothing
(−0.27 pp) and trails gated D=512 by 5.28 pp (3.5 SE). The topology-vs-width result therefore
holds on a third task, with a margin that is marginal at L64 and clear at L96. Answer-token
loss orders the four configurations as F1 does at both depths.

Checkpoint names:
- `hotpotqa_gpt_L64_H8_emb768_steps15000_from_wikitext-103`
- `hotpotqa_gpt_L96_H8_emb512_steps15000_from_wikitext-103`
- `hotpotqa_gpt_L96_H8_emb512_steps15000_skip64-shock0.5-rlr50.0_lres0.5_from_wikitext-103`
- `hotpotqa_gpt_L96_H8_emb768_steps15000_from_wikitext-103`

### Archived pre-2026-06-11 HotpotQA numbers (unshuffled)

⚠️ Pre-shuffle evaluation. Superseded by canonical table above. Kept for reference.

| Run | EM | F1 | Source |
|---|---:|---:|---|
| Vanilla L64 H=8 D=512 (best.pt step 12k) | 46.90% | 60.71% | `evaluate.py` 2026-06-06 |
| Gated no-eg L64 H=8 D=512 (best.pt) | 50.30% | 63.74% | `evaluate.py` 2026-06-06 |
| Gated L64 H=8 D=512 (best.pt step 15k) | 52.60% | 66.38% | `evaluate.py` 2026-06-06 |

---

## Gate statistics of the L64 D=512 trunk and its fine-tunes (2026-11-02)

Read from each run's `latest.pt` (step 15,000) by `tools/extract_gate_stats.py`, which writes
`docs/figures/gates_L64.json`; `docs/figures/render_figure_gates.py` draws paper Figure 4 from
it. Softplus values unless marked raw. 1,785 gates = 1,722 innovation + 63 embedding.

| | trunk | after SQuAD | after TriviaQA | after HotpotQA |
|---|---:|---:|---:|---:|
| gate raw mean / std | −2.046 / 2.998 | −2.088 / 3.012 | −2.061 / 3.011 | −2.079 / 3.007 |
| gate raw range | [−13.93, 6.49] | [−13.94, 6.38] | [−13.92, 6.05] | [−13.94, 6.40] |
| mean / median / max abs Δ from trunk (raw) | — | 0.109 / 0.077 / 0.81 | 0.099 / 0.069 / 0.78 | 0.088 / 0.063 / 0.76 |
| gates moved by > 0.05 / > 0.1 | — | 64.3% / 40.3% | 61.0% / 36.5% | 57.7% / 32.2% |
| residual scalar mean / max abs Δ (raw) | — | 0.159 / 0.57 | 0.158 / 0.61 | 0.134 / 0.45 |

Trunk, innovation gates (1,722): range 8.9e−7 to 4.17, median 0.220; 30.2% below 0.1, 53.7%
below 0.25, 8.7% above 1.0, 3.0% above 1.5. Embedding gates (63): range 5.6e−6 to 6.49, median
0.209, 19.0% above 1.5. Per-layer profile (mass = summed innovation gates into the layer):
layers 3–6 embedding gate 6.49 → 4.30 with innovation gates closed; innovation gates at 0.11–0.20
per source over layers 28–39; mass peaks at 35.1 (layer 45) with embedding gate 3.08 (layer 44)
over the 43–50 zone; mass 11–25 over layers 51–64 with the embedding gate at 0. The full
per-layer table is in the JSON.

These supersede the 6.2 / 6.3 numbers carried in the draft since 2026-09-16, which were not
logged here; the fine-tune motion numbers differ in the third decimal, the trunk's raw maximum
is 6.49 (the draft had the SQuAD fine-tune's 6.38).

## How to add a row

Canonical commands by dataset:
```bash
# SQuAD 1.1
python tools/evaluate.py <ckpt> --dataset squad1 --limit 1000 --label-smoothing 0.1

# TriviaQA (canonical: answerable-only subset)
python tools/evaluate.py <ckpt> --dataset triviaqa --limit 3000 --answerable-only --label-smoothing 0.1

# HotpotQA
python tools/evaluate.py <ckpt> --dataset hotpotqa --limit 1000 --label-smoothing 0.1
```

Then add a row to the appropriate subsection with:
- Full run config (depth, width, all recipe knobs)
- Limit and flags used
- Pretrain + fine-tune description
- Date and source ("`evaluate.py` YYYY-MM-DD")

If this row replaces a training-time-eval number cited elsewhere,
grep for the old number across `docs/` and `README.md` and update.