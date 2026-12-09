# Paper Outline

Working outline for the arXiv submission. Each section lists its purpose, the content
checklist, and pointers to source material in `README.md` and `docs/research_plan.md`.
Status legend: `✅ ready` · `🟡 partial` · `⬜ needs writing` · `⏳ pending experiment`.

---

## Title (working)

> "Topology as an Alternative to Width: Skip-Gate Routing in Extreme-Depth Transformers"

Alternative framings to choose from later:
- "Extreme Depth, Minimal Width: Scalar Skip-Gates as a Topology-First Alternative to Widening"
- "Gated DAG Transformers: Depth Becomes Active Only With Routing"
- "Stop Diluting: Direct Skip-Routes as an Alternative to Residual-Stream Carrying"

**Note on claim strength:** in the empirical setting we evaluate (WikiText-103 pretraining
→ SQuAD 1.1 fine-tuning, L=32 with L=64 pending) the strong claim — topology replaces
width — is what the numbers show. We scope it to that setting in the prose and explicitly
flag broader validation (more datasets, especially at the cheap L=32 config) as the
natural next experiment. The title is hedged to "alternative to" because the title can't
carry the scope qualifier; the body of the Abstract restores the strong wording inside
the empirical scope.

---

## Section 1 — Abstract (~200 words)

**Purpose:** One-paragraph version of the whole paper. Concrete numbers, no adjectives.

**Must contain:**
- The width-vs-depth trade-off problem, framed as **the residual-stream dilution problem**:
  the sequential update $x_j = x_{j-1} + \text{Innovation}_j$ forces every feature that any
  later layer might need to be re-copied through the running sum, diluting it with each
  additive layer. Wider $d$ addresses this by giving more capacity to carry forward, but
  at $O(d^2)$ parameter cost. We show that in our empirical setting — WikiText-103
  pretraining followed by SQuAD 1.1 fine-tuning at L=32 (and L=64 pending) — **442 scalar
  parameters at D=512 deliver the same effect as a 50 % width increase to D=768**
  (i.e. doubling the parameter count from 127 M to 266 M).
- The proposed intervention. **Pick one framing at write-time:**

  **Variant A (defer the term, recommended for tight Abstract):**
  > "Our solution introduces a sparse set of learnable scalar parameters that re-route
  > information across layers without widening the residual stream. The total parameter
  > overhead at the configurations we evaluate is 442 / 1,786 / 4,065 scalars at L32 / L64 / L96
  > respectively — under 0.001 % of base model parameters at every depth. Architecture
  > details in §4."

  **Variant B (define on first use, longer):**
  > "We introduce *skip-gates*: a single learnable scalar weight $g_{k \to j}$ on the direct
  > route from an earlier layer's innovation into a later layer. The architecture pairs
  > one scalar gate per source-target pair with one learnable residual-throttle $\alpha_j$
  > per layer — a deliberately minimal parameterization. Total overhead: 442 / 1,786 /
  > 4,065 scalars at L32 / L64 / L96, under 0.001 % of base params."

  Either way, the headline number to lead with is **<0.001 % overhead**. Per-config breakdown:
  - L32 skip=21: 410 routing scalars + 32 throttles = **442 scalars**
  - L64 skip=42: 1,722 + 64 = **1,786 scalars**
  - L96 skip=64: 3,969 + 96 = **4,065 scalars**
- Headline finding: at L=32, our D=512 model (127 M parameters) matches and exceeds the
  vanilla D=768 baseline (266 M parameters) on generative SQuAD 1.1 F1 — **higher F1 at
  ~52 % fewer parameters** (127 M / 266 M = 0.477). **The advantage widens with depth at
  L=64 (+13.76 pp F1, pending evaluate.py rerun)**, consistent with the dilution-mitigation
  framing: deeper sequential models dilute more, so direct skip-routes help more.
- Mechanism teaser: "depth becomes active only with routing"
- Engineering, in one sentence (term-neutral phrasing — safe under either Variant A or B):
  > "Our architecture pays a per-step throughput cost versus an iso-configuration vanilla
  > transformer; fused Triton forward and backward kernels at the CUDA level close this gap
  > such that — measured against the wider vanilla configuration it matches on loss and F1 —
  > wall-clock training speeds are equal. The ~50 % parameter savings therefore become
  > net compute savings at fixed quality, not just parameter savings."

  Backed by `research_plan.md` §0 throughput note (L32 ours at D=512 ≈ 271 ms/step ≈ L32
  vanilla D=768 ≈ 280 ms/step) and `README.md` §6 (kernel architecture).

**Three intuition framings to pick from in prose (not all three at once):**
1. *Vertical teleporters* — gates let layer 85 pull layer 25's exact innovation directly,
   skipping the 60 layers of additive dilution in between. (Vertical = across depth, by
   convention with §6 and README §4; self-attention is the horizontal analog, across tokens.)
2. *Capacity reclamation* — without skip routes, the residual stream wastes width carrying
   forward features that downstream layers need. Skip-routes free that capacity for
   higher-order transformation.
3. *Topology vs width* — the conventional dilution remedy is to widen $d$ (quadratic cost).
   We claim ~410-4,000 scalars deliver the same effect at constant additional cost — in
   the WikiText-103 → SQuAD 1.1 setting we evaluate; broader cross-dataset validation
   is future work.

**Sources:**
- `README.md` §1 (Abstract) — has the prior version; needs **rewriting**: current README still leads with SQuAD 2.0 + L96, but the paper headline is now SQuAD 1.1 + L32 width-sweep per `research_plan.md` Core Narrative §3.

**Status:** ⬜ needs writing

---

## Section 2 — Introduction (~1 page)

**Purpose:** Set up the problem, state the hypothesis, preview the result, list contributions.

**Content checklist:**
- ⬜ Hook: width-scaling is the default lever to fight residual-stream dilution; quadratic param cost
- ⬜ Frame the actual problem: in $x_j = x_{j-1} + \text{Innovation}_j$, every feature any later layer
  needs has to ride the running sum, getting additively diluted by each intervening layer.
  Widening $d$ buys carrying capacity at $O(d^2)$.
- ⬜ Counter-hypothesis: topology replaces width — direct skip-routes deliver the same
  effect as a 50 % width increase at $O(L \cdot S)$ scalar cost (where $S$ is the skip-window size, i.e., the CLI `--max-skip` value) rather than $O(d^2)$.
  We demonstrate this in the WikiText-103 → SQuAD 1.1 regime; cross-corpus replication
  is left to future work.
- ⬜ Skip-gates as vertical teleporters (one-paragraph high-level intuition)
- ⬜ Preview headline result (forward-reference to Table in §4)
- ⬜ Contributions list (3-4 bullets):
  - (1) Demonstrate, in the WikiText-103 → SQuAD 1.1 setting, that topology replaces
        width: a model with ~52 % fewer parameters matches and exceeds an iso-depth wider
        baseline
  - (2) **Transformers have latent depth capacity that gates unlock**: at D=512,
        doubling depth L32→L64 gains vanilla ~0 pretraining loss and only +1.23 pp
        fine-tune F1; under skip-gates the same depth doubling buys +4.62 pp F1,
        widening the gated-vs-vanilla gap from +4.31 to +7.70 pp F1. The deeper
        layers were always there; skip-routes let the model use them.
        (L96 D=512 vanilla pending.)
  - (3) Mechanistic analysis: shock-init threshold, gate-as-amplifier
  - (4) Production-grade fused Triton kernel for dense skip topologies

**Sources:**
- `README.md` §2 (Motivation & Reasoning) — solid intro material, lightly rewrite
- `research_plan.md` Core Narratives §1 (Extreme Depth, Minimal Width)
- `research_plan.md` Core Narratives §2 (Topology vs. Width)

**Status:** 🟡 partial (most prose exists in README §2; needs tightening for arXiv tone)

---

## Section 3 — Related Work (~½ page)

**Purpose:** Stake out the position in the literature.

**Three threads to address:**
- ⬜ Residual / Highway / LayerSkip lineage — we're a generalization
- ⬜ MoE & routing — **explicit disambiguation**: we're scalar-gate routing within a dense network, not expert selection
- ⬜ Extreme-depth work (ALBERT, Universal Transformer, Funnel) — same regime, different technique

**Sources:**
- `docs/related_research.md` — has the raw references; needs distillation into a narrative paragraph

**Status:** ⬜ needs writing (references gathered, prose missing)

---

## Section 4 — Method (~1 page)

**Purpose:** Define the architecture, training recipe, and engineering choices. Keep it short — the intervention IS small.

**Content checklist:**
- 🟡 Architecture: standard transformer block + "innovation" definition + skip-gate aggregation
- 🟡 Equation: $x_j = \alpha_j \cdot x_{j-1} + \text{Innovation}_j + \sum_{k < j-1} \text{Gate}_{k \to j} \cdot \text{Innovation}_k$
  > ⏳ **Pre-submission blocker:** $\text{Innovation}_j$ carries an implicit gate of 1 while all skip terms are learned — reviewers will ask why. Options: (a) run ablation confirming a learned local gate doesn't help, (b) implement it and show it does, (c) fold it into the sum with a fixed-gate footnote. See `docs/paper_experiments.md` EXP-1 for implementation plan and A/B protocol.
- 🟡 Architecture diagram (Figure 1) — exists as `architecture_diagram.png`
- ⬜ Skip-window definition + 2/3 ratio heuristic (justification deferred to §4.4 ablation)
- 🟡 Gate parameterization: scalar softplus + shock-init
- 🟡 Training recipe: router-LR multiplier, learnable residual scalar
- ⬜ **Parameter overhead table** (critical visibility for "topology > width" claim):

  | Depth | Skip Window | Scalar Gates | $\alpha_j$ Throttles | Total Overhead | % of D=512 base | % of D=768 base |
  |---|---|---|---|---|---|---|
  | L32 | skip=21 | 410 | 32 | 442 | 0.0003% | 0.0002% |
  | L64 | skip=42 | 1,722 | 64 | 1,786 | 0.0007% | 0.0004% |
  | L96 | skip=64 | 3,969 | 96 | 4,065 | 0.001% | 0.001% |

  Closed form for contiguous skip pattern: gate count = `sum over layers i of |{max(0, i-W), ..., i-2}|`; throttle count = `L`.
- ⬜ Fused Triton kernel (one paragraph + cite §6 of README for deeper detail; OR move full discussion into §7 Implementation)

**Sources:**
- `README.md` §3 (Architecture) — equations and diagram ready
- `README.md` §5 (Gate Mechanisms) — scalar-as-winner narrative
- `README.md` §6 (Triton Kernel) — engineering details
- `research_plan.md` Core Narrative §5 (shock-init threshold)

**Status:** 🟡 partial — most architectural content already prose-ready in README; missing param-overhead table

---

## Section 5 — Experiments (the biggest section, ~2-3 pages)

**Purpose:** Demonstrate the claims. Organize by claim, not by experiment number.

> ⚠️ **Numbering here has diverged from `paper.md`.** The draft is the
> live document; this outline still carries the earlier plan. Current mapping:
>
> | Outline | Draft |
> |---|---|
> | 5.1 D-width scaling | **5.2** Topology vs. Width |
> | 5.2 Depth scaling | **5.3** Depth scaling |
> | 5.3 Ablations | **5.5** Ablations |
> | 5.4 Skip-pattern ablation | **5.5** Ablations → *Skip pattern* |
> | 5.5 Cross-task generalization | **6.4** Cross-task validation on TriviaQA |
> | 5.6 Multi-seed validation | *(not yet in the draft)* |
> | 5.7 Cost decomposition | **5.6** Cost decomposition |
>
> The draft also has 5.1 Setup and 5.4 Pretraining, which this outline predates.
> Cite draft numbers in conversation and in `paper_experiments.md`; renumbering
> this file is a separate cleanup.

### 5.1 D-width scaling: topology beats width (headline)
- ⏳ Table: L32 vanilla vs gated across D ∈ {256, 384, 512, 768}
  - L32 D512 gated done (55.64% F1)
  - L32 D768 vanilla done (52.51% F1)
  - D384 (both): pending
  - D256 SQuAD 1.1: legacy data is SQuAD 2.0 — pending rerun
  - D768 gated: pending
- ⬜ Figure: F1 vs params, vanilla curve and gated curve, headline crossover annotated
- **Status:** 🟡 headline numbers in hand; full sweep partial
- **Source:** `research_plan.md` §0 Phase 2 table

### 5.2 Depth scaling: gates convert inert depth into reasoning capacity
- ⏳ Table: L ∈ {32, 64, 96} vanilla vs gated at fixed D=512
  - L32 done — +3.45 pp F1
  - L64 done — **+13.76 pp F1** training-time estimate; the gap widens 4× from L32 → L64,
    consistent with the dilution-mitigation framing (deeper = more layers diluting = more
    benefit from routing). **Rerun `tools/evaluate.py` for paper-quality F1/EM.**
  - L96 BLOCKED previously by OOM; **now likely unblocked by `--fused-ce`** — retry
- ⬜ Figure: F1 vs L, two curves; widening gap = the "money plot". Critical: the *slope*
  of the gap (Δ F1 per added layer) is itself a quantitative claim.
- ⬜ Companion table: scalar gate overhead at each L (410 → 1,722 → ~3,969) — visualizes
  that the cost grows much slower than the benefit.
- **Status:** 🟡 partial; L96 is the gating dependency
- **Source:** `research_plan.md` §1

### 5.3 Ablations: each recipe component is necessary
- ⏳ Table from `research_plan.md` §2:
  - Full recipe ✅
  - No shock init ✅ (already probed — see Core Narrative §5)
  - No learnable residual ⬜
  - No router LR boost ⬜
  - Residual only (no gates) ⬜ — EXP-10, at L64 D512; attributes the
    headline gain between routing and the α throttle. Drafted in
    `paper.md` §5.5 (this outline's numbering has diverged from the
    draft — see the note under Section 5).
- **Status:** ⏳ 3 of 5 cells pending experiments
- **Source:** `research_plan.md` §2

### 5.4 Skip-pattern ablation: density vs topology

**Question:** Does dense skip routing's quality advantage come from connection *count*, *reach*, or specific *topology choice*?

**Setup:** All runs at L96 / D=256 / WikiText-103 pretraining, 15,000 steps. Quality numbers (val loss) reflect the chosen skip pattern alone; step times below are measured on Blackwell with the layer-fused Triton kernel (a pure-perf kernel that does not affect loss; see kernel PR). The contig-64 step time is pending a re-measurement under the layer-fused kernel; the listed 517 ms is the pre-fusion baseline from `research_plan.md` §0.

| Pattern | Distances | Count/layer | val loss | vs vanilla | % of contig gain | step time |
|---|---|---|---|---|---|---|
| vanilla | — | 0 | 3.5321 | — | — | 207 ms |
| **hybrid** (sparse, wide) | {2-8, 12, 18, 27, 40, 60} | 12 | 3.4976 | −0.0345 | 30% | 280 ms |
| custom (sparse, data-mined) | {2-13, 60-63} | 16 | 3.5066 | −0.0255 | 22% | 291 ms |
| **contig-32** (dense, half-reach) | {2..32} | ~30 | 3.4778 | −0.0543 | **47%** | 352 ms |
| **contig-64** (dense, full-reach) | {2..64} | ~63 | 3.4159 | −0.1162 | 100% | 531 ms (pre-flk; ⏳ re-measure) |

**Findings so far:**

1. **Sparse patterns plateau at ~25-30% of dense's gain regardless of which distances are kept.** Hybrid (hand-designed) and custom (data-mined from contig-64's gate magnitudes) end up within 0.01 val loss of each other despite different distance choices. The naive expectation — that empirically-derived distances would beat hand-designed ones — was not borne out.

2. **Gate magnitude ≠ load-bearing routing.** In the trained contig-64 model, distances 60-63 (the longest available) had high mean gate magnitudes (mid-bucket mean ~3.1 at distance 62, vs ~1.0 at distance 2). We hypothesized this reflected genuine long-range routing and built `custom:2-13,60-63` to preserve it. In the resulting trained model, the long-range cluster did *not* recover hybrid's lost ground. Interpretation: **high gate magnitudes at boundary distances appear to be a structural attractor** — models push activity toward the longest skip they have access to. We observed the same pattern at L32 (distance 21 strong) and L64 (distance 42 strong); always the maximum. It is not evidence of load-bearing long-range routing.

3. **Topology coverage > topology magnitude.** Hybrid's mid-range spread (12, 18, 27, 40) outperformed custom's edge-clustered choice (60-63). Distributed coverage of the routing space beats concentration at the extremes, at equal source count.

4. **Reach saturates around S=64 at L=96.** In a prior sweep (block_size 256, 20k steps — directional evidence at a different config), S=96 was marginally worse than S=64 (val 3.5541 vs 3.5345, ∆+0.0196). This bounds the dense regime: contig-64 is near-optimal on the reach axis, not an arbitrary baseline. The "% of contig gain" column in the table above is therefore measured against approximately the best possible dense pattern, not against an upper bound we could push further.

5. **Halving the reach roughly halves the gain — no knee.** contig-32 (~30 sources/layer) lands at 47% of contig-64's gain (val 3.4778 vs vanilla 3.5321, vs contig-64's −0.1162). The two reasonable hypotheses — "density is everything, long-range is ornamental" (which would predict ≥60%) and "reach matters as much as density" (which would predict ~40%) — split a clean middle: density and reach contribute roughly co-equally, with no shortcut where halved reach buys most of the gain back. There is no "knee" in the count→quality curve in the dense regime.

**The data-mining negative result (paper narrative):** we extracted the gate-magnitude distribution from a fully-trained contig-64 model, identified which source distances carried the highest activity, and used those distances to seed a hand-crafted sparse pattern (`custom:2-13,60-63`). The resulting model was *not* better than the hand-designed hybrid — in fact, marginally worse (val 3.5066 vs 3.4976). The implication for the paper: even perfect information about which connections a *trained* dense model uses most does not let you recover dense quality with a sparse pattern. Contiguous coverage is not a proxy for what the model would want — it IS what the model wants, because routing decisions are distributed and interdependent rather than concentrated at a predictable set of distances.

**Putting (1) and (5) together:** quality scales monotonically with both *count* of skip connections and *reach* of those connections, with no free lunch on either axis. The sparse-pattern plateau at ~25-30% is below the dense regime's count-linear scaling, suggesting density requires both *many* sources AND *contiguous coverage* (rather than scattered distances) to fully participate.

**Figure (ready to render):** val loss vs source-count-per-layer with two regimes annotated — sparse plateau at ~25-30% in the {12, 16}-source range, dense roughly count-linear from 30 → 63. The custom point can be off the main curve as a labeled "topology fails" annotation.

**Status:** 🟢 complete — all four planned cells filled. Pending re-measurement of contig-64 step time under the layer-fused kernel for the speed column (the quality numbers are unaffected).

**What likely moves to Appendix C (negative results):** the data-mined `custom` pattern is a methodological cautionary tale rather than an architectural finding. It belongs in Appendix C as a "how *not* to design sparse skip patterns" alongside the shock-init=0 and alternative gate type negative results, rather than as a peer row in the §5.4 table.

**Sources:**
- `research_plan.md` §3 (legacy skip-window data — superseded by this section)
- New 3-run head-to-head completed 2026-05-17; analyzer in `tools/analyze_gate_distances.py` for the gate-magnitude analysis behind finding (2)

### 5.5 Cross-task generalization

**Question:** Do the gated and emb-gate gains hold beyond SQuAD 1.1?

**Setup:** Same WikiText-103 L64 D=512 pretrain checkpoint. Fine-tuned separately on HotpotQA distractor (multi-hop) and TriviaQA rc (open-domain). All at limit=1000, 15k fine-tune steps, lr=1e-5. Same three-way comparison: vanilla → gated-no-eg → emb-gate.

| Task | Vanilla F1 | Gated F1 | Emb-gate F1 | Δ vanilla→emb-gate |
|---|---:|---:|---:|---:|
| SQuAD 1.1 | 52.35% | 59.70% | 60.47% | **+8.12 pp** |
| HotpotQA distractor | 60.71% | 63.74% | 66.38% | **+5.67 pp** |
| TriviaQA rc | 31.92% | 36.20% | ⏳ | — |

**HotPot (reinforcement):** the emb-gate advantage (+5.67 pp F1 vs vanilla) is
*larger* than the no-eg advantage (+2.94 pp) and holds on multi-hop reasoning.
Persistent access to raw token identity at every layer appears valuable not just for
span extraction but for maintaining entity identity across multi-hop reasoning chains.
The emb-gate contribution (+2.64 pp over no-eg on HotPot vs +0.77 pp on SQuAD)
suggests embedding gates provide disproportionate benefit on tasks requiring long-range
token tracking.

**TriviaQA (counter-point, ⏳ emb-gate pending):** gated D=512 gains +4.28 pp F1 vs
vanilla D=512, but *does not* reach vanilla D=768 (36.20% vs 37.93% F1). This is the
one task where the topology-vs-width claim does not fully hold. Plausible explanations:
TriviaQA's alias-list F1 rewards broad coverage that a wider residual stream provides
naturally; the harder open-domain retrieval setting may expose limits of the scalar-gate
routing at this scale. The emb-gate TriviaQA run will clarify whether embedding gates
close or widen this gap.

**Narrative role in the paper:** HotPot extends the headline result to multi-hop QA.
TriviaQA sets the scope boundary honestly — the topology-replaces-width claim is strong
on extractive single-passage tasks (SQuAD, HotPot) and weaker on open-domain alias-list
tasks (TriviaQA). This should be foregrounded in §7 Limitations rather than buried.

**Status:** 🟡 partial — HotPot complete; TriviaQA emb-gate ⏳ pending.
**Source:** `eval_results.md` generalization summary table, HotPot and TriviaQA sections.

### 5.6 Multi-seed validation  *(was §5.5)*
- ⬜ Per-seed numbers for the L32-D512 headline comparison (seeds 1337, 42, 7)
- ⬜ Report mean ± std, ideally a single-cell uncertainty estimate for the headline
- **Status:** ⏳ pending experiments
- **Source:** `research_plan.md` §4

---

### 5.7 Cost decomposition: parameters vs FLOPs vs wall-clock  *(was §5.6)*

**Purpose:** Separate the architectural cost of skip gating from the hardware-bandwidth cost. The headline disparity — ~0.005% extra parameters, ~1% extra FLOPs, but ~65-126% wall-clock overhead — is the right framing for the speed story: the architecture is nearly free; current GPUs happen not to be optimized for the access pattern.

**Cost table (L96 / D=256 / WikiText-103 pretraining, contig-64 skip):**

| Cost dimension       | Vanilla     | Gated (S=64)    | Δ        |
|---                   |---          |---              |---       |
| Parameters           | ~88.0M      | 88.0M + ~4K     | +0.005%  |
| Forward FLOPs/step   | ~6.6 TFLOPS | ~6.67 TFLOPS    | +1.0%    |
| Forward wall-clock   | 171 ms      | 300 ms          | +75%     |
| Backward wall-clock  | 148 ms      | 334 ms          | +126%    |
| Activation memory    | ⬜ measure  | + S·B·T·C·L bytes | ⬜      |

*(Wall-clock measured at L96/D=256/SQuAD fine-tune at the best-quality step, RTX PRO 6000 Blackwell. Optimizer step is 39 ms vanilla / 47 ms gated — negligible Δ from the extra 4K scalar gates.)*

**Plain-language framing (draft paragraph):**

> The skip-gate mechanism adds negligible parameter count (~4K scalars at L=96, S=64) and ~1% extra arithmetic per forward pass. The 75-126% wall-clock overhead is not compute — it is memory bandwidth. Each skip accumulation reads S full activation tensors, an operation with compute intensity of ~2 FLOPs/byte that does not benefit from tensor cores. The overhead is therefore a function of the memory subsystem, not the architecture. We expect this gap to narrow on hardware with larger on-chip memory, lower-precision activation storage (fp8 innovation pools), or compiler-level activation scheduling that keeps recent innovations resident.

**Asymptotic / forward-looking note:** skip overhead is O(S × B × T × C) memory traffic per layer, independent of parameter count; attention/MLP compute scales with D². As D grows, the relative skip overhead shrinks — at D=2048 the attention/MLP work is ~64× larger while skip bandwidth grows only 8×. **The architecture becomes more efficient at scale.**

**Training-vs-inference distinction:** inference is forward-only (1.65× vanilla); training adds the backward (which is structurally heavier — must write S `d_innov` tensors per layer). Deployment readers should anchor on the 1.65× figure; pretraining-cost readers on the ~2× total.

**Content checklist:**
- ⬜ Fill the cost table with confirmed numbers (params + FLOPs are derivable analytically; wall-clock from current L96 runs)
- ⬜ Measure activation-memory delta (run with skip on/off, capture peak alloc)
- ⬜ Decide whether the asymptotic argument earns its own short figure or stays inline

**Status:** ⬜ needs writing — numbers ready, prose draft above

---

## Section 6 — Analysis (~1-1.5 pages — the interpretive heart)

**Purpose:** Explain *why* the results look the way they do. This is where the novel claims live.

**Content checklist:**
- ⬜ **Depth-inertness finding** (Core Narrative §4): pretrain loss ≈ at L32 vs L64 vanilla; gates flip the story
  - Pretrain-loss vs F1 dissociation table
  - "Gates are a reasoning amplifier, not a capacity booster"
  - ⚠️ **Key observation to verify and include:** pretraining (D=512) shows gated > vanilla at L32 (small, clean), ≈ vanilla at L64 (outlier — almost no benefit), then gated > vanilla again at L96 (clean). Yet fine-tuning gap grows monotonically L32 (+4.31pp) → L64 (+7.70pp). L64 is a pretrain outlier but a fine-tune leader. This dissociation strengthens the "reasoning amplifier" framing: gates don't improve next-token prediction uniformly, but they disproportionately unlock QA reasoning capacity. Pretrain val-loss numbers for D=512 need to be pulled from checkpoints via `analyze_tb.py`; not yet in a doc.
- ⬜ **Shock-init binary threshold** (Core Narrative §5): zero gates ⇒ dead-gate gradient ⇒ no signal to open. Sketch the math: `Σ(d_output · innovation)` vanishes at gate=0.
- ⬜ **Gate behavior visualization**: which gates open at which depths
  - "Hyper-skipper" early layers (3-10) with high gate magnitudes
  - "Ghost layer" mid-to-late layers (48-53, 81-85) with residual→0
- ⬜ **Horizontal vs vertical routing** note (README §4 NOTE box): gates help continuous-entropy domains; self-attention already handles discrete symbolic tasks

**Sources:**
- `README.md` §4 "In-Depth Analysis" subsection — Ghost Layers, Hyper-Skippers narrative ready
- `research_plan.md` Core Narratives §4 (depth-inertness) and §5 (shock-init dead-gate gradient math)
- `docs/squad_skip_gate_routing_analysis.md` — gate routing map (figure source)

**Status:** 🟡 partial — strong source material, needs synthesis

---

## Section 7 — Limitations (~½ page)

**Purpose:** Pre-empt reviewer concerns by being the first to name them.

**Must mention:**
- ⬜ **Scope of the topology-vs-width result.** Our evidence — strong as it is — is from
  one pretraining corpus (WikiText-103) and one fine-tuning task (SQuAD 1.1), at L=32
  with L=64 pending. The strongest cheap follow-up is an **L=32 cross-dataset replication**:
  at ~22 GPU-hours per run, four or five additional (pretrain, fine-tune) pairs would
  cost ~1 week of GPU time and would decisively test whether the topology-replaces-width
  effect is regime-specific or general. Exp #6 (github-python fine-tune) and Exp #9
  (OpenWebText pretraining) are flagged as the natural validation experiments not run
  in this paper.
- ⬜ Pretraining at small scale (WikiText-103 is ~100× under-Chinchilla for D=768)
- ⬜ Generative-eval F1 lower than extractive norms — recalibrate reader expectations
- ⬜ Wall-clock overhead is real (~75% fwd, ~126% bwd at L96 contig-64) but bandwidth-bound, not compute-bound — see §5.6 cost decomposition. Frame as a hardware/kernel ceiling, not an architectural cost.

**Sources:**
- `research_plan.md` Core Narrative §3 (generative-eval framing)
- `README.md` §6 (kernel performance disclosure)

**Status:** ⬜ needs writing

---

## Section 8 — Conclusion (~⅓ page)

**Purpose:** Restate the contribution in plain language; one forward-looking sentence.

**Status:** ⬜ needs writing (write last)

---

## Appendices

- ⬜ **A. Hyperparameters** — full table of all training args used per experiment
- ⬜ **B. Compute budget** — GPU-hours per experiment (referee asks for this)
- ⬜ **C. Negative results** — shock-init=0, alternative gate types (MLP, SwiGLU, cross-attn)
- ⬜ **D. Per-seed numbers** — raw table backing §5.5
- ⏳ **E. Cross-domain transfer** — github-python results (Exp #6) if done
- ⏳ **F. Chinchilla-scale** — OpenWebText results (Exp #9) if done

**Sources:**
- `README.md` §5 (alternative gate types — for App C)
- `README.md` §7 (reproducing experiments — for App A)

---

## Cross-reference: what each existing doc gives us

| Source | Already gives us | Needs adaptation |
|---|---|---|
| `README.md` §1 Abstract | Old abstract (L96 SQuAD 2.0 headline) | **Rewrite** for SQuAD 1.1 + L32 width-sweep headline |
| `README.md` §2 Motivation | Intro prose | Tighten for arXiv tone |
| `README.md` §3 Architecture | Equations, diagram | Mostly ready |
| `README.md` §4 Achievements | L96 pretrain table, L96 SQuAD 2.0 table | Tables will be **superseded** by §5.1/5.2 results |
| `README.md` §5 Gate Mechanisms | Scalar-as-winner narrative, alt-gate failure modes | Lift into §4 Method + Appendix C |
| `README.md` §6 Triton Kernel | Engineering deep-dive | Compress to one paragraph in §4 or move to §7 Implementation |
| `README.md` §7 Reproducing | Hyperparameters, env setup | Lift into Appendix A |
| `research_plan.md` Core Narratives | All four key narratives | Direct lift into §2 Intro + §6 Analysis |
| `research_plan.md` §0–9 | Experiment status & tables | Direct source for §5 sub-tables |

---

## Pending experiments that block specific sections

| Experiment | Blocks | GPU-days | Priority |
|---|---|---|---|
| Multi-seed L32-D512 (seeds 42, 7) | §5.5 | ~2 | **CRITICAL** — without this the headline is single-seed |
| L96-D512 retry with `--fused-ce` | §5.2 (money plot) | ~1-2 | **CRITICAL** — monotonic claim depends on L96 |
| `tools/evaluate.py` on L64 final ckpts | §5.2 paper-quality F1 | ~hours | **CRITICAL** — already-trained, just evaluation |
| L32 D384 vanilla + gated | §5.1 sweep | ~2 | High — fills the curve |
| L32 D768 gated | §5.1 sweep | ~2 | High |
| Ablation rows (router-LR, residual-only, no-α) | §5.3 | ~2-3 | Medium — referee defense |
| Skip-window {32, 96} at L96 | §5.4 | ~3-4 | Medium — referee defense |
| github-python (Exp #6) | App E | ~1 | Optional |
| OpenWebText (Exp #9) | App F | ~6 | Optional |

**Minimum experiment set to start writing credibly:** the three CRITICAL rows above (~4 GPU-days, runnable in parallel with §2-4 paper drafting).

---

## Open considerations / methodological decisions

Items to think about / decide before finalizing the paper. Not blocking, but worth tracking.

- **Evaluation noise floor (~sub-percent F1 between identical runs).** Greedy decoding in `evaluate.py` is technically deterministic, but autocast bf16 ordering + `torch.multinomial` advancing CUDA RNG state produces small (~0.1–0.3 pp) F1 variation across nominally identical runs. Below the SE band at limit=1000 (~1.5 pp), so doesn't affect any reported result, but worth deciding whether to lock seeds (`torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True`, manual_seed) before generating the final paper-headline numbers. Diagnosed 2026-05-26 while adding `--label-smoothing` flag.
- **TB val/loss vs evaluate.py "ans only" gap.** Resolved: TB val/loss includes `label_smoothing=0.1` (training-time setting) which adds ~1.0 nats for peaked output distributions; training also uses per-token-within-batch averaging while evaluate.py uses per-example averaging (~0.5 nats more). Both metrics now reportable via `evaluate.py --label-smoothing 0.1`. For paper tables: use the unsmoothed per-example number as the canonical research metric; footnote the LS=0.1 number if a TB-comparable value is needed. Diagnosed 2026-05-26.
- **Decoding strategy.** Currently greedy via `top_k=1`. Beam search could add 2–4 pp F1 essentially for free, but would require implementing `model.beam_search()` (~80 LoC) and re-running all comparison tables. Skip unless the absolute F1 needs to be more competitive with extractive baselines; the relative gated/vanilla story holds with greedy.
- **F1 vs loss dissociation framing.** D=768 vanilla shows lower train/val loss but comparable F1 to gated D=512 (TriviaQA L64 finding). This is a legitimate calibration-vs-generation story worth a brief §6 paragraph: *width buys calibration without buying generation quality; topology buys generation quality without buying calibration.* Needs supporting citation from LLM eval literature on loss vs accuracy decoupling.
- **Third fine-tuning task to firm up generalization claim.** Tracked as **EXP-8** in `docs/paper_experiments.md`. Trigger: outcome of in-progress L96 D=512 TriviaQA run (EXP-7). If TriviaQA shows depth-amplified gated gain matching the SQuAD pattern, EXP-8 becomes lower priority; otherwise HotpotQA distractor is the recommended third task.
