# Research Plan

Roadmap for preparing the Transformer Graph skip-gate architecture for arXiv publication.

---

## Core Narratives & Framing

Before diving into the experiments, it is critical to frame the paper around three core arguments established during our analysis:

### 1. The "Extreme Depth, Minimal Width" Paradigm
Standard LLM scaling laws (e.g., GPT-2) favor wider embeddings as depth increases (e.g., L48 usually has `emb1600`). Our architecture intentionally explores the opposite regime: extreme depth (L96) with minimal width (`emb256`). In this regime, the sequential residual stream is bottlenecked. The skip-gates act as horizontal teleporters, preserving information across massive depths without requiring the quadratic parameter cost of widening the embedding.

### 2. The Efficiency Punchline (Topology vs. Width)
The industry standard for increasing capacity is widening the model, which costs $O(d^2)$ parameters. Our primary claim is that **topology can replace width**. We aim to prove this via the "D-Width Scaling" experiment: finding the smallest D where a gated model matches the accuracy of a larger vanilla model, demonstrating massive parameter savings from just ~410 scalar gates.

### 4. Depth is Inert Without Gates (Key Empirical Finding)
Pre-training on WikiText-103 is **width-bound, not depth-bound**:
- L64 D512 vanilla ≈ L32 D512 vanilla in val loss — doubling depth gives no pre-training benefit.
- D256 vanilla converges ~0.7 val loss higher than D512 — halving width is devastating.

This means extra layers are essentially idle during next-token prediction: the model doesn't need
sequential depth to predict the next token fluently, it needs a wide enough residual stream.

The fine-tuning results tell the opposite story: gates convert inert depth into reasoning capacity.
The layers were always there; without routing they contribute nothing extra; with routing each layer
becomes a routing decision point for targeted information extraction.

**Paper narrative arc:**
1. Pre-training: width dominates, depth is free (L64 ≈ L32 at same width, with or without gates)
2. Fine-tuning vanilla: depth still mostly idle
3. Fine-tuning gated: depth becomes active — monotonic F1 improvement L32 < L64 < L96 (to be confirmed)

The depth scaling plot is: *"here is the reasoning capability that was locked inside those layers all along."*

### 5. Shock Init: Non-Zero Initialization Required, Exact Value Irrelevant (Key Empirical Finding)
Gates must be initialized above zero, but the exact value does not matter.

**Probes at L64/D512/skip=42:**
- `shock_init=0.0`: loss much higher than vanilla, fails to converge. Dead-gate problem: closed gates
  produce near-zero gradients `Σ(d_output · innovation)`, so gates never receive signal to open.
  Result is "vanilla-with-overhead" — same forward cost, none of the routing benefit.
- `shock_init=0.1`, `0.5`, `0.8`: loss curves strictly identical from step 0. Once gates are
  initialized above zero, the optimizer takes over immediately; the exact magnitude is irrelevant.

The threshold is binary: zero vs. non-zero. `shock_init=0.5` is used throughout not because it
is specially tuned, but because it is comfortably above the threshold.

This also confirms the L64/D512 pre-training crossover is **structural**, not a shock_init artifact:
since 0.1, 0.5, and 0.8 produce identical curves, the crossover point does not depend on the
initial gate magnitude — it depends on the near-capacity vanilla baseline.

**Paper implication:** the +13.76pp F1 fine-tuning improvement at L64/D512 is *more* trustworthy
under this interpretation — it comes from genuine routing structure. Pre-training crossover and
fine-tuning benefit share a single cause: gates that are actually learning.

### 3. Generative vs. Extractive Evaluation
When presenting our SQuAD F1 scores, we must explicitly clarify that we evaluate the model generatively (`model.generate()`), not extractively. Standard BERT-era SQuAD scores (~85-90%) are from models architected to predict span indices. Our generative approach inherently produces lower absolute F1 scores (due to chatter and lack of multi-reference `max(F1)` pooling).

**Dataset choice: SQuAD 1.1** (not SQuAD 2.0). All questions are answerable — no unanswerable curriculum needed, no lazy-silence collapse risk, cleaner absolute F1 numbers. Official generative ceiling is ~65-72% F1; our models are pre-trained only on WikiText-103 (not full Wikipedia), so absolute numbers will be lower.

**block_size=512** for fine-tuning (99.3% of SQuAD 1.1 samples fit; halves attention compute vs 1024).

**Presentation Strategy:**
- **Figures:** We will present **Validation Loss** curves over time to show stable convergence and the clear performance gap between variants.
- **Tables:** We will use the definitive **F1/EM** metrics computed by `tools/evaluate.py` (which evaluates the entire validation set) rather than the 50-sample snapshots recorded in TensorBoard during training. The *relative* improvement between our baseline and gated variants provides the clean signal of reasoning improvement.

---

## Experiment Priority

### 0. D-Width Scaling: Skip-Gate Efficiency Sweet Spot ⭐ TOP PRIORITY
**Status:** `[~] In Progress`

**Goal:** Demonstrate that skip-gates allow a narrower model to match a wider vanilla model's accuracy, yielding massive parameter savings. The key insight: skip-gates help most when capacity is scarce.

**Strategy:**
1. Establish the D=768 vanilla accuracy target (SQuAD F1)
2. Find the smallest vanilla D that matches it → "vanilla capacity floor"
3. Find the smallest gated D that matches it → "gated capacity floor"
4. The parameter gap between (2) and (3) = **skip-gate efficiency savings**

#### Parameter Counts (L32, vocab=50257, block_size=1024)

| D | n_head | Vanilla Params | Gate Overhead (skip=21) |
|---|--------|---------------|------------------------|
| 256 | 8 | 38.4M | +410 (0.001%) |
| 384 | 8 | 76.5M | +410 (0.0005%) |
| 512 | 8 | 127.1M | +410 (0.0003%) |
| 768 | 8 | 266.2M | +410 (0.0002%) |

#### Block Size: Can We Use 512 Instead of 1024?

SQuAD 2.0 validation token length distribution (GPT-2 tokenizer):
- **Median: 173 tokens**, Mean: 191, Max: 829
- p95: 320 tokens, p99: 473 tokens
- **99.3% of samples fit in 512 tokens** (5,888 / 5,928)

→ Cutting `block_size` from 1024 to 512 loses only **0.7% of samples** to truncation
  and roughly halves attention compute (quadratic in T). Worth testing as a speed knob.

#### Phase 1: Pre-Training Sanity Check (WikiText-103)

All runs: L32, H8, block_size=512, 20k steps.

| Model | Val Loss | Perplexity | Status |
|-------|----------|------------|--------|
| L32-D256 Vanilla | — | — | `[ ]` No current run |
| L32-D256 Gated (skip21) | 3.712 | 40.9 | ✅ Done |
| L32-D384 Vanilla | — | — | `[ ]` |
| L32-D384 Gated (skip21) | — | — | `[ ]` |
| L32-D512 Vanilla | 3.104 | 22.3 | ✅ Done |
| L32-D512 Gated (skip21) | 3.051 | 21.1 | ✅ Done |
| L32-D768 Vanilla | 2.985 | 19.8 | ✅ Done |

#### Phase 2: Fine-Tuning — The Real Comparison (SQuAD 1.1 F1)

All runs use SQuAD 1.1 (all-answerable), block_size=512, 15k fine-tuning steps, LR=1e-5, label_smoothing=0.1.
F1/EM from `tools/evaluate.py` (500-sample); val loss from TensorBoard final checkpoint.

| Model | Params | SQuAD F1 | SQuAD EM | Val Loss | Status |
|-------|--------|----------|----------|----------|--------|
| L32-D256 Vanilla | 38.4M | 25.45%* | 14.29%* | 3.28* | ✅ Done (SQuAD 2.0 legacy) |
| L32-D256 Gated (skip21) | 38.4M + 410 | 29.65%* | 19.05%* | 3.03* | ✅ Done (SQuAD 2.0 legacy) |
| L32-D512 Vanilla | 127.1M | — | — | 2.549 | ✅ Done (eval.py pending) |
| **L32-D512 Gated (skip21)** | **127.1M + 410** | **55.64%** | **46.00%** | **2.410** | ✅ Done — best val loss, best F1/EM |
| L32-D768 Vanilla | 266.2M | 52.51% | 42.20% | 2.494 | ✅ Done |
| L32-D768 Gated (skip21) | 266.2M + 410 | — | — | — | `[ ]` Queued |
| L32-D384 Vanilla | 76.5M | — | — | — | `[ ]` Queued |
| L32-D384 Gated (skip21) | 76.5M + 410 | — | — | — | `[ ]` Queued |

*SQuAD 2.0 answerable-only — not directly comparable to SQuAD 1.1 numbers above.
⚠️ TensorBoard 50-sample metrics were unreliable (high variance). Always use `tools/evaluate.py` for definitive F1/EM.

**Key Observations (L32 width sweep, SQuAD 1.1, evaluate.py 500-sample):**
- **Gated D512 (127M) beats vanilla D768 (266M): +3.13 pp F1 (+6.0%), +3.80 pp EM (+9.0%)** at half the parameters.
- Gated D512 also has the best val loss (2.410 vs 2.494) — better generalization AND better task performance.
- Training cost: gated D512 (~271ms/step) ≈ D768 vanilla (~280ms/step). Parameter efficiency, not compute efficiency at L32.
- TensorBoard 50-sample metrics showed the opposite ranking (D768 ahead) — sampling noise on 50 samples (~5.7pp SE) is too large to trust. Bumped to 100 samples with rotating window for future runs.
- Both D512 runs peak at step ~9500; D768 peaks at ~9000. Last ~5k steps add little — future runs stop at 10k fine-tuning steps.

**Confirmed paper narrative (L32):**
> "A vanilla transformer at D=768 (266M params) achieves 52.51% F1. A skip-gated transformer at D=512 (127M params + 410 scalar gates) achieves 55.64% F1 — **+3.1 pp better performance at 52% fewer parameters.** Topology beats width."

**Interpretation:** At L32, gated D512 already surpasses vanilla D768. The depth scaling runs (L64, L96) are expected to widen this gap further as routing benefit grows with depth.

**Gates as a reasoning amplifier (not a capacity booster):**
Pre-training loss improvement from gates at L32 D512 is marginal (~1.7% relative, 3.104→3.051).
Fine-tuning F1 improvement is +7.4% relative. The contrast is the key insight:
- WikiText-103 next-token prediction uses all layers straightforwardly — gates have nothing to "solve."
- SQuAD requires locating and extracting a specific span from context — a targeted routing problem where selective information flow helps.
- Gates are a **reasoning amplifier**, not a raw capacity booster. Their benefit is task-specific.
- Prediction: pre-training gate benefit grows at L64/L96, where depth creates genuine information flow
  problems (maintaining coherent signal over 64+ layers) that routing can structurally address.

**Depth Scaling Plan (15k pre-training steps, 10k fine-tuning steps):**
- L32 pre-training loss progression: 3.261 (10k) → 3.142 (15k) → 3.104 (20k). Gains beyond 15k steps are marginal (Δ=0.038 vs Δ=0.119 for 10k→15k), so 15k is the sweet spot for L64+.
- L64-D512 vanilla + gated — expected larger gate benefit than L32
- L96-D512 vanilla + gated — maximum depth; training time is a constraint; may need to stay at D256

---

### 1. Depth Scaling on SQuAD (Money Plot)
**Status:** `[~] In Progress`

**Goal:** Show that skip-gate benefits monotonically increase with depth on a reasoning task.

**Required Runs:**
Pre-train on WikiText-103 (20,000 steps each), then fine-tune on SQuAD 1.1 (15,000 steps each), D=512, block_size=512.

All F1/EM/Val Loss numbers reported at **best-val-loss checkpoint** (not final step) — see methodology note below.

> [!IMPORTANT]
> **The F1/EM numbers in the tables below are training-time limit=100 subset-F1**
> (see methodology note). They are superseded by full-val-set `evaluate.py`
> measurements at `--limit 500`, which live in **`docs/eval_results.md`** as
> the canonical source of truth. The limit=500 numbers shifted vanilla L64
> from 40.07% F1 → 52.66% F1 and gated L64 from 56.13% → 60.36%, so the gap
> tightened from +16.06 pp to +7.70 pp F1. Use `eval_results.md` for any
> paper-quoted numbers; this section is kept as a historical record of the
> training-time signals.

| Depth | Width | Vanilla SQuAD F1 (TB subset) | Gated SQuAD F1 (TB subset) | F1 Abs. Δ | Vanilla Val Loss (best step) | Gated Val Loss (best step) | Status |
|-------|-------|-----------------|----------------|-----------|------------------------------|----------------------------|--------|
| L32   | D512 | 55.25% | 58.70% | **+3.45pp** | 2.549 | 2.410 | ⚠️ superseded — see eval_results.md (limit=500: 51.43% / 55.74%, Δ +4.31pp) |
| L64   | D512 | 40.07% (10000) | **56.13%** (9000) | **+16.06pp** | 2.5734 (10000) | 2.3206 (9000) | ⚠️ superseded — see eval_results.md (limit=500: 52.66% / 60.36%, Δ +7.70pp) |
| L96   | D512 | `[ ]`  | `[ ]`  | `[ ]`     | `[ ]` | `[ ]` | ⏳ vanilla done at limit=1000 (47.68%), gated done (59.12%) — see eval_results.md |

**L64 cross-width companion comparison (topology vs width at depth):**

| Config | Params | Val Loss (best step) | F1 (TB subset) | EM (TB subset) |
|---|---|---|---|---|
| L64 D=768 vanilla | 493 M | 2.4793 (5500) | 49.54% | 34.00% |
| L64 D=512 vanilla | 226 M | 2.5734 (10000) | 40.07% | 28.00% |
| **L64 D=512 gated** | **226 M + 1,786 scalars** | **2.3206 (9000)** | **56.13%** | **45.00%** |

⚠️ F1/EM in this table are TB subset numbers too. The L64 D=512 cells are superseded by `eval_results.md` limit=500 numbers. The L64 D=768 row has not yet been re-evaluated at limit=500.

Gated D=512 vs vanilla D=768 at L=64 (TB subset): **−0.159 val loss, +6.59 pp F1, +11.0 pp EM at ~54% fewer parameters.** *(The val-loss delta is the trustworthy number — F1/EM pending re-eval.)*

**Methodology note — two-step model selection vs metric reporting:**

We decouple *model selection* (which checkpoint represents the run) from *metric reporting* (the number that goes in the paper):

1. **Selection criterion: best-val-loss checkpoint.** Val loss is deterministic — computed over the *full* val set, identical between training-time eval and offline eval. Zero subset noise, so it's the right criterion to pick "the model this run produced."

2. **Reporting criterion: full-val-set F1/EM via `tools/evaluate.py`** run on the best-val-loss checkpoint. These are the numbers that appear in the paper tables. Training-time F1/EM is a 100-sample rotating-subset diagnostic (~5-7 pp SE) — useful for watching curve shape during training, *not* suitable for headline reporting and *not* the right criterion for checkpoint selection (chasing it would mostly cherry-pick subset noise).

Why best-val-loss as the selection criterion (vs end-of-run or best-task-metric):
- Avoids the "trained too long" reviewer objection. L64 D=768 vanilla minimizes val loss at step 5500 then drifts upward by +0.048 to step 12000 (mild overshoot, not catastrophic); D=512 vanilla minimizes at step 10000 (+0.013 drift to final); D=512 gated minimizes at step 9000 (+0.019 drift). All three overshoot, so end-of-run would be unfair to the wider model that converges earliest.
- F1 and val loss are strongly correlated on the same curve for token-level NLL training + generative QA eval. The selected checkpoint may be 1-2 steps off the "true F1 max" but well inside any single F1 measurement's noise.
- Matches pretraining literature (GPT-2, T5, etc.). BERT-era SQuAD "best dev metric" worked because dev sets were massive — with our 100-sample rotating subset, subset noise dominates and that approach falls apart.

**Implementation status:** `train.py` saves `best.pt` (state_dict + step + val_loss + config) on each val-loss improvement, and `tools/evaluate.py` already prefers `best.pt` over `latest.pt` when given a run directory. So the reporting pipeline is `train.py → best.pt → tools/evaluate.py` and produces a single definitive F1/EM number per run.

**For the currently-reported L64 numbers in the table above:** these come from TensorBoard scalars (`tools/analyze_tb.py` on the training-time 100-sample F1). They are best-val-step numbers but they are subset-F1, *not* full-val-set F1. Once `best.pt` is available for these runs, rerun `tools/evaluate.py` to replace them with full-val-set numbers (expected to differ by a few pp in either direction; the *relative* gap between configs should be unchanged or larger).

**Expected Result:** SQuAD F1/EM improvement from gates grows monotonically: L32 < L64 < L96.

**Skip config per depth (2/3 Ratio Strategy):**
- L32: `--max-skip 21` (done)
- L64: `--max-skip 42` (next up)
- L96: `--max-skip 64` (queued)

---

### 2. Ablation Table
**Status:** `[ ] Not Started`

**Goal:** Prove each component of the recipe is necessary. L96 emb256, SQuAD fine-tuning, except where a row states otherwise.

| Ablation | Gates | Shock Init | Router LR 50x | Learnable Residual | Status |
|----------|-------|------------|----------------|-------------------|--------|
| Full recipe (control) | ✅ | 0.5 | ✅ | ✅ (α=0.5) | `[x]` done |
| No learnable residual | ✅ | 0.5 | ✅ | ❌ | `[ ]` |
| No shock init | ✅ | 0.0 | ✅ | ✅ | `[x]` Probed at L64/D512 — loss much higher than vanilla, no convergence. Confirms shock_init is **required** for gate engagement (not optional noise). See Core Narrative §5. |
| No router LR boost | ✅ | 0.5 | 1.0x | ✅ | `[ ]` |
| Residual only (no gates) | ❌ | — | ✅ (reaches α) | ✅ (α=0.5) | `[ ]` **EXP-10**, specified at **L64 D512** — it attributes §5.2's headline gain, so it is run at the config that table reports. See `paper_experiments.md` EXP-10 and `paper.md` §5.5. |

---

### 3. Skip-Window Size Ablation
**Status:** `[ ] Not Started`

**Goal:** Determine the optimal skip-window size for L96 and characterize the tradeoff between routing reach, parameter count, and throughput. Currently `skip64` is used without empirical justification against alternatives.

**Required Runs:** All at L96 emb256. Pre-train on WikiText-103 (20,000 steps), then fine-tune on SQuAD 2.0 (15,000 steps).

| Skip Window | Total Gates | Kernel Signatures | WikiText Val Loss | SQuAD F1 | Throughput | Status |
|-------------|-------------|-------------------|-------------------|----------|------------|--------|
| 0 (baseline) | 0 | — | 3.673 | 11.0% | ~7.0 | `[x]` done |
| 16 | ~1,200 | 1 | ? | ? | ? | `[ ]` |
| 32 | ~2,400 | 1 | ? | ? | ? | `[ ]` |
| 48 | ~3,400 | 2 | ? | ? | ? | `[ ]` |
| 64 | ~4,000 | 2 | 3.213 | 20.0% | ~2.1 | `[x]` done |
| 96 (full) | ~4,560 | 2 | ? | ? | ? | `[ ]` |

**Key Questions:**
- Does performance plateau before skip64, making a smaller window sufficient?
- Does full connectivity (skip96) offer any benefit over skip64, or do long-range gates simply learn to stay near zero?
- How does throughput scale with skip-window size?

---

### 4. Multi-Seed Statistical Validation
**Status:** `[ ] Not Started`

**Goal:** Report mean ± std for the key L96 SQuAD result across 3 random seeds.

| Seed | Baseline SQuAD | Gated SQuAD | Status |
|------|---------------|-------------|--------|
| 1337 (default) | done | done | `[x]` |
| 42 | `[ ]` | `[ ]` | `[ ]` |
| 7 | `[ ]` | `[ ]` | `[ ]` |

---

### 5. Backward Pass Optimization
**Status:** `[x] Completed`

**Goal:** Reduce the 2.7x throughput penalty toward ≤1.5x by optimizing the backward pass gradient computation for the 6,144 gate scalars.

**Approaches to explore:**
- `[x]` Fused backward Triton kernel for gate gradients
- `[x]` Gradient checkpointing to reduce memory pressure
- `[x]` Batched gradient accumulation instead of per-gate dispatch

---

### 6. Second Domain: Code (GitHub Python)
**Status:** `[ ] Not Started`

**Goal:** Demonstrate that skip-gate benefits generalize beyond natural language to structured code.

| Model | Pre-Train Dataset | Fine-Tune Dataset | Status |
|-------|------------------|-------------------|--------|
| L96 Baseline | WikiText-103 | github-python | `[ ]` |
| L96 Gated | WikiText-103 | github-python | `[ ]` |

---

### 7. Gate ↔ Embedding Equivalence (Subsumed by Exp 0)
**Status:** `[~] Merged into Experiment 0`

The original plan was to compare L96 emb256+gates vs L96 emb320/384 baselines. This is now generalized in Experiment 0, which systematically sweeps D at L32 for both vanilla and gated variants to find the exact efficiency crossover point.

---

### 8. Vector Gates Revisit
**Status:** `[ ] Not Started`

**Goal:** Quick ablation to confirm scalar gates are sufficient, strengthening the simplicity narrative.

- `[ ]` L96 emb256 with `--gate-type vector` + same recipe → WikiText-103 → SQuAD

### 9. Chinchilla-Scale Pretraining (Capacity-Stress Validation)
**Status:** `[ ] Not Started` — optional appendix-grade experiment

**Goal:** Test whether the WikiText-103 "depth is inert without gates" finding (#4) survives
at Chinchilla-optimal data scale, or whether width/gates begin to help in pretraining loss
directly once the model is no longer ~100× data-starved.

**Hypothesis:** WikiText-103 has ~103 M tokens; L64 D768 (~493 M params) wants ~9.9 B tokens at
20 t/p. The current vanilla-loss-parity between D512 and D768 may be a data-starvation artifact —
the model has enough capacity that the extra width has no fresh signal to fit. At Chinchilla scale,
either width or gates should pull ahead.

**Dataset:** OpenWebText (~9 B tokens, HuggingFace `Skylion007/openwebtext`). Hits D768
Chinchilla-optimal almost exactly; well-known GPT-2-era baseline. Plumbed via existing
`--dataset` arg (add tokenization path).

**Throughput (Blackwell, B=64, T=512):** ~56 k tokens/sec → ~4.8 B tokens/day continuous.

**Experiment matrix:**

| Run | Tokens | Steps | GPU-days |
|---|---|---|---|
| L64 D512 vanilla | 5 B | ~80 k | 1 |
| L64 D512 + gates (skip=42, shock=0.5) | 5 B | ~80 k | 1 |
| L64 D768 vanilla | 10 B | ~170 k | 2 |
| L64 D768 + gates | 10 B | ~170 k | 2 |
| **Total** | | | **~6** |

**Predicted outcomes:**
- *Both vanilla and gates improve at scale, gates by larger margin* → strongest paper narrative:
  topology > width even at Chinchilla-optimal.
- *Vanilla closes the gap with gates* → "gates are a data-efficiency trick, not a capacity unlock";
  weaker but still publishable finding.
- *Gates help at D768 but not D512* → width-threshold for gate utility; useful nuance.

**Optional cross-domain fine-tuning contrast (+2 GPU-days):**
- `[ ]` Apply existing SQuAD fine-tuning recipe to all 4 checkpoints
- `[ ]` Apply github-python fine-tuning (`--dataset github-python`) to all 4 checkpoints
- Predicted: gates help SQuAD more than github-python — confirms gates aid semantic routing
  over syntactic regularity.

---

## Paper Writing

- `[ ]` Draft paper structure (LaTeX template)
- `[ ]` Abstract & Introduction
- `[ ]` Method section (architecture, equations, training recipe)
- `[ ]` Related Work (based on `docs/related_research.md`)
- `[ ]` Experiments & Results (tables, figures)
- `[ ]` Gate visualization heatmap figure
- `[ ]` Compute budget table (GPU-hours per experiment)
- `[ ]` Discussion & Limitations
- `[ ]` Conclusion

## Code Cleanup

- `[ ]` Final pass on `train.py`, `model.py`, `sample.py`
- `[ ]` Ensure all tests pass on fresh Colab
- `[ ]` Update README with final results
- `[ ]` **Save best.pt at val-loss minimum.** Currently only `latest.pt` is persisted, so paper-quality F1/EM at best-val-checkpoint (see Exp #1 methodology note) cannot be reproduced from a saved checkpoint. Prior attempts: (a) per-eval disk save added significant overhead; (b) background thread had long-running-thread issues. Proposed approach: keep an in-memory CPU snapshot of `state_dict` (clone-to-CPU on improvement only), flush to disk at end of training, plus a periodic safety flush every N improvements. CPU memory cost ~2 GB for L64-D768; per-eval clone-to-CPU cost ~1-2 s on improvements only (~15-30 s total over a 15k-step run). Avoids both per-eval disk I/O and the threading complexity.
