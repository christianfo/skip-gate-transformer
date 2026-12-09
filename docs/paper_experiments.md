# Paper Experiments Backlog

Experiments needed before or during paper writing — either to confirm a design choice,
resolve a reviewer-facing question, or fill a missing ablation slot.

For what to run *next* — prioritised by value per GPU-hour, including checkpoints
already on Drive that only need scoring — see `docs/backlog.md`.

---

## EXP-12: Embedding reach — reach-limited vs unlimited embedding source

**Status:** ✅ done — SQuAD 2026-09-26, TriviaQA rc and HotpotQA 2026-09-29. Branch
`exp/windowed-embedding`.

**Motivation / paper claim:** §3.5 described the embedding source as limited to the pattern's reach
("layers 2 through S_w − 1", 40 gates at L64) but the code has never limited it:
every layer from the second reads the embedding, 63 gates at L64, in every trained
checkpoint. The intended design was to treat the embedding like any other source.
`--reach-limited-embedding` implements that, with its own `_rlemb` run name.

**Result so far (L64 D512, final step):** reach-limited 3.6378 loss / 58.19 F1 against
the canonical (unlimited) 3.6709 / 60.34 and contiguous-63's 3.6523 / 60.92.
Removing the 22 deep embedding gates costs 2.15 pp F1 (~1.4 SE) while improving
pre-training loss by 0.033 — §5.4's dissociation from one flag. The trained
default model opens its embedding gates beyond the window hardest at layers
43–50 (reaching 3.1, from an initialisation of 0.5); contiguous-63 opens the same band with every layer
reachable, so it is a depth effect, not window compensation. Decision: the
architecture keeps the embedding unlimited; §3.5 corrected to 473 / 1,849 / 4,160; the run is
§5.5 "Embedding reach". Raw numbers in `eval_results.md`.

**Cross-task (2026-09-29):** TriviaQA rc 49.53 vs 48.75 F1 (+0.78, 0.6 SE at n=1629)
and HotpotQA 64.12 vs 64.58 (−0.46, 0.3 SE at n=1000), reach-limited vs unlimited
from the same trunk pair. The SQuAD cost does not carry across tasks; three-task
mean −0.61 pp. Revised reading: the deep embedding route is used by the trained
model and not substitutable by innovation skip gates, but removing it has no
consistent downstream cost; limiting the reach does improve pre-training loss by
0.033 nats. Decision: disclose and recommend — the paper reports the architecture as
trained, states that the unlimited reach is an implementation property rather than
a design choice, and recommends the principled form (embedding as an ordinary
pattern source) for future work. Gate-distribution comparison in `eval_results.md`.

## EXP-13: Embedding source — none vs reach-limited vs unlimited

**Status:** ✅ done — stage 1 (L64, three tasks) 2026-09-30; stage 2 (L32, L96) 2026-10-01.
Branch `feat/no-embedding-source`, backlog 30.

**Motivation / paper claim:** the paper never shows what the embedding source is worth.
The historical no-embedding-gate runs (+6.0 pp SQuAD at L32, +3.9 at L96; +0.8
TriviaQA, +2.4 HotpotQA at L64) predate PR#34 and the final-step rule and their
wikitext checkpoints are gone, so they cannot be quoted. `--no-embedding-source`
drops the source entirely (no embedding skip gates, no `skip_emb_ln`), giving the
§5.5 embedding table a third arm: none / reach-limited / unlimited.

**Result, stage 1 (L64 D512, final step):** no embedding source 3.6536 loss and
60.41 / 49.89 / 63.73 F1 on SQuAD / TriviaQA rc / HotpotQA, against the canonical
3.6709 and 60.34 / 48.75 / 64.58 and the reach-limited 3.6378 and 58.19 / 49.53 /
64.12. Every gap to the canonical is under one standard error (+0.07 / +1.14 / −0.85
pp; three-task mean +0.12); the innovation skip gates and residual-stream gates carry
the whole gated gain by themselves, and pre-training loss is 0.017 nats better
without the source. The historical deltas were confounded (EXP-9's L32 pair bundles
the residual-init change; the L96 and cross-task pairs compare across architectures
and scoring rules; the one clean June pair, SQuAD L64, was already flat).

**Result, stage 2 (L32, L96, final step):** depth-dependent. L32 without the source:
3.7416 loss / 52.79 F1 against 3.6916 / 58.35 — +0.050 nats and −5.56 pp (3.7 SE),
reproducing the June no-embedding-gate run (3.7424 / 52.36), so the June L32 finding
was real. L96: 3.6767 against 3.6054 (+0.071 nats, the largest trunk gap on record)
but SQuAD 62.64 against 62.93 and TriviaQA 50.82 against 52.14, both inside noise.
L64 (stage 1): nothing on any task, trunk marginally better without.

**Decision (2026-10-01):** the source stays; the stop rule fired at L32. The paper's
architecture is as trained, the headline and ablation runs stand, stage 3 is
cancelled. The embedding becomes one ablation with a depth axis (§5.5): a shallow
gated model needs the embedding route to reach its quality; a deep one builds the
equivalent from innovations alone and uses the route for pre-training only. The
reach-limited arm no longer carries a recommendation. Both flags stay, default off.

---

## EXP-11: Skip pattern at the headline config, through fine-tuning

**Status:** ✅ done 2026-09-15 — all five runs built and scored; budget-matched controls open (`backlog.md`)

**Motivation / paper claim:**
§3.3 justifies the contiguous full-reach window by pointing at §5.5's pattern
ablation. That ablation has two properties the claim it supports does not: it is
measured on **pre-training validation loss only**, and it runs on a
**no-embedding-gate** family at L96 D=256. §5.5 itself flags the first as
unconfirmed and left to future work. Pre-train loss is a weak proxy here — §5.2
and §5.4 already dissociate, with downstream F1 gaps several times larger than
the pre-train deltas predict — so the pattern choice is currently justified on
the metric the paper does *not* report.

**What's missing:**
Three of five runs already exist at L64 D=512, gated, on the canonical recipe:
vanilla and contiguous-42 are §5.2's runs and are scored; contiguous-21 has both
a pre-train and a SQuAD fine-tune on Drive and needs only `evaluate.py`. Hybrid
and Custom need building.

**Protocol:**
1. Re-mine the custom distances from the gated L64 trunk:
   `python tools/analyze_gate_distances.py <L64 gated trunk> --top-k 16`.
   Do **not** reuse the D=256 pattern — see the note below.
2. Pre-train Hybrid (`--skip-pattern hybrid`) and Custom
   (`--skip-pattern custom:...`) at L64 D=512, 15k steps, canonical gate recipe.
3. Fine-tune both on SQuAD 1.1, 15k steps, lr 1e-5.
4. Score all five runs with `evaluate.py --limit 1000 --label-smoothing 0.1`,
   and record contiguous-21, whose number is not yet in `eval_results.md`.
5. Fill the second §5.5 table; keep the D=256 table as the pre-train-only,
   no-emb-gate comparison it is.

**The mined pattern is not transferable.** Re-mining the gated L64 trunk gives
`2,3,4,5,6,7,8,9,10,13,15,16,17,18,19,36` against the recorded
`2..13,60..63` from the noeg L96 D=256 model. The noeg model concentrates
long-range mass at the window edge; the gated one places its only long-range
distance at 36 of 42, with mass overwhelmingly at 2–10. A plausible reading is
that the embedding gate supplies the reach-back that edge skips served in its
absence. (Mining required a fix to `tools/analyze_gate_distances.py`, whose regex
predated the `L{n}` tag labels and which counted embedding gates as long
distances.)

**⚠️ The prediction below was not borne out (measured 2026-09-14).** Custom
scored 57.49 F1 at 836 gates against contiguous-21's 56.93 at 1,050 — equal
within noise, at a fifth fewer connections, and the most gate-efficient
configuration measured. The depth-averaging argument predicted it would
underperform; it did not. The argument may still be right about *why* flat
patterns cannot reach dense quality, but it does not predict their efficiency.

**The mined set is a depth-average of a profile that is not depth-uniform.**
`analyze_gate_distances`'s per-distance × depth-bucket table shows mid-range
distances carrying most of their mass in late layers and almost none in the
middle — d=17 is 0.71 in the late bucket (44–64) against 0.14 in the mid bucket
(23–43), d=19 is 0.71 vs 0.12, d=16 is 0.66 vs 0.10 — while long distances invert
it, d=42 being 0.96 mid against 0.23 late. A `custom:` pattern applies one flat
distance set at every depth, so it averages that away. This is a second
averaging error on top of the per-edge one already recorded in
`memory/skip_pattern_mass_concentration.md` (distance-uniform selection retains
54% of gate magnitude where a per-edge oracle retains 84%), and it predicts the
custom run should underperform the dense default rather than approach it. If it
does, a depth-varying pattern — different distance sets for the early, middle
and late thirds — is the obvious next vocabulary; nothing in the CLI supports one
today.

**⚠️ Hybrid was worth its slot (measured 2026-09-15).** The retained-mass proxy
ranked Hybrid-11 below plain Contiguous-12 and suggested dropping it. Built
anyway, it scored 56.05 F1 at 572 gates — 7.99 pp of F1 gain per 100 gates, level
with Custom's 7.50 and well ahead of either contiguous window. So mining is not
what makes a sparse pattern efficient; both efficient patterns pair dense short
range with a few long distances. The proxy predicts pre-train loss, not F1, and
this is a second case where the two part ways.

**Windows/Drive naming:** the pattern string enters the run name verbatim, so
the custom run writes `..._custom:2,3,...`. Colab keeps the colon; Drive
substitutes a space for it on Windows, where the same run appears as
`..._custom 2,3,...`. It syncs fine — the name just differs by platform, so use
the colon form in Colab commands and the space form locally. (Observed
2026-09-09; it is also why the retired D=256 custom directory carries a space.)

**Cost:** ~10 h — 2 pre-trains + 2 fine-tunes at L64 D=512, the sparse patterns
running faster than the dense default.

**Expected outcome:** sparse patterns lose more downstream than in pre-train
loss. `memory/skip_pattern_mass_concentration.md` argues why — gate mass is
per-edge, not per-distance — and a prior session measured contiguous-21 at 56.93
F1 against 60.66 dense (≈56% of the gain retained) at this configuration, a
number that never reached `eval_results.md`. The value is converting that into a
paper-grade table and retiring §5.5's stated limitation, not discovering it.
This is distinct from the oracle-mask follow-up, which is closed.

---

## EXP-10: Residual-only run — attribute §5.2's gain

**Status:** ✅ landed (backlog 9–11; `eval_results.md`) — α init 1.0, no gates: 50.87 F1 / 39.50 EM, 1.30 pp below vanilla; α stays near 1 without gates (median 0.969, 0/64 below 0.1). The α init 0.5 attempt did not train. Originally specified in
`paper.md` §5.5 "Learnable residual without gates" and in the runbook
(`Notebooks/colab_paper_runbook.ipynb`, §5.5), F1 cell open

**Motivation / paper claim:**
The gated configuration is two interventions, not one: the skip-gate DAG (§3.1)
and the per-layer learnable residual scalar α_j initialised at 0.5, which
throttles the sequential carry so the gated paths must contribute from the first
step (§3.2). Every headline number — §5.2's topology-vs-width table, §5.3's depth
curve, the abstract's +11.33 / +8.49 / +12.45 pp F1 — compares that pair against a
baseline carrying neither. §4 already states that α_j "is essentially a
Highway-style throttle" (Srivastava et al., 2015), i.e. prior work. So the paper
credits skip-gates with a gain it has not shown belongs to them alone. This is
the most likely first question at review.

**What's missing:**
One pretrain and one fine-tune. No run with a learnable residual and no skip
gates exists — verified against all 85 directories in
`transformer_graph_outputs` (zero have `_lres` without `_skip`). The other two
runs are §5.2's existing L64 D512 vanilla and gated runs.

**Protocol:**
1. Pretrain L64 D=512, WikiText-103, 15k steps, `--learnable-residual
   --init-residual-scale 0.5 --gates-lr-multiplier 50.0`, **no** `--max-skip`
   → `wikitext-103_gpt_L64_H8_emb512_steps15000_lres0.5-rlr50.0`
2. Fine-tune on SQuAD 1.1, 15k steps, lr=1e-5, label smoothing 0.1, same
   multiplier → `squad1_gpt_..._lres0.5-rlr50.0_from_wikitext-103`
3. `python evaluate.py <ckpt> --limit 1000 --label-smoothing 0.1`
4. Fill the middle row of the §5.5 table and add a row to `eval_results.md`

The multiplier is carried on both stages because it reaches the residual scalars
through the same optimizer group as the gates (`train.py` `routing_terms`), so
omitting it would not match the gated recipe it is being compared to.

**Cost:** the cheapest run on this list — no skip kernel, so roughly vanilla step
time (~379 ms/step at this config per §5.6), ≈3–4 h for pretrain plus fine-tune.

**Expected outcome:** lands near the vanilla baseline, on the evidence of §6.1 —
in the trained gated model α_i falls below 0.01 across ~75% of depth, the
signature of a throttle stepping aside for the skip paths rather than carrying
signal itself. The §5.5 text fixes both readings in advance: near-vanilla means
the gain is routing's, while a substantial share means §5.2 and the abstract must
reapportion credit. Note the asymmetry — this experiment can only lower the
headline claim, never raise it, which is why it is better run now than found in
review.

---

## EXP-9: Embedding gates architecture investigation

**Status:** 🔄 in progress — branch `feat/embedding-skip-as-source` (2026-06-03/05)

**Motivation:**
TensorBoard showed `residual_scale_0` converging to 20–50 on every gated run (pretrain and
fine-tune, all depths). Hypothesis: the optimizer was compensating for the structural
exclusion of raw embeddings from the skip-gate routing. base_emb was never a gate source
— only block-produced innovations were routable. The residual chain at L0 was the only way
to inject token-identity signal, so `residual_scale_0` spiked to maximize that injection.

**Architecture change:**
`--include-embedding-skip` (new flag, default False): exposes `base_emb` as a virtual
`innovations[-1]` source, normalized via `skip_emb_ln` (LayerNorm) and routed through the
same gate machinery as innovations from prior layers. Additionally lowered the minimum skip
distance from 2 to 1 with embedding gates, adding `(i-1)_to_i` gates that were
previously absent (adjacent-layer flow was only covered by the residual).

**Variants tested (L32 D=512 SQuAD fine-tune; L64 D=512 pretrain):**

| Variant | Residual pattern | SQuAD F1 (L32) | Verdict |
|---|---|---:|---|
| #1 Original gated | residual_scale_0 surges to ~45 | 52.36% | Baseline |
| #2 gated lres0.5 | L0 mitigated; surge distributed to L1-L2 (~5, ~3) | 56.66% | Best; fine-tune candidate |
| #3 gated lres0.0 | residuals near-zero throughout | -- | Lost early training scaffold |
| #4 gated + dist-1 + lres0.5 | same pattern as #2; dist-1 does not change residual dynamics | -- | Slightly worse than #2; extra params add noise |
| #5 gated no-residual | n/a | -- | Judged worst at the time; **superseded** — measured at L64 D=512 it costs 1.10 pp F1 and *improves* pretrain loss (§5.5) |

**Key findings:**
1. `residual_scale_0` collapsed from ~45 to ~2 with embedding gates -- hypothesis confirmed.
2. The surge is not eliminated -- it is distributed across L1-L2. The model still amplifies
   early layers; embedding gates spread the compensation rather than removing it entirely.
3. Dist-1 gates (#4): `0_to_1` used at ~0.8 but does not change residual scale pattern.
   Residual and gate coexist. Slightly worse loss than #2 -- extra params add noise.
   Deeper dist-1 gates show depth-adaptive behavior: closed where residual is strong,
   open where residual is throttled. Interesting but not worth the cost.
4. `--no-residual` ruled out *on this evidence*: gradient signal to gate scalars is weaker
   than to residual scalars (residual scalar multiplies full residual stream; gate scalar
   multiplies one innovation). Competition across ~43 gates further dilutes each gate signal.
   ⚠️ Superseded 2026-09-20: trained to completion at L64 D=512, nores reaches 59.44 F1
   against gated's 60.34 and a *better* pretrain loss (3.6557 vs 3.6709; rerun 2026-10-02 on the fixed head, PR #60). The gradient
   argument may still explain the early-training difficulty, but it does not predict the
   endpoint.
5. Gated pretrain delta shrinks with depth: -0.033 (L32) vs -0.010 (L64). But
   pretrain/F1 dissociation is documented -- fine-tune F1 at L64 may differ.
6. Skip pattern sensitivity drops with embedding gates: skip=32 and skip=21 loss curves nearly
   identical at L32 with embedding gates (differ without). Embedding gates provide the token-identity
   signal that skip patterns were partly compensating for.

**Implementation bugs found and fixed:**
- `x = innovation` (no-residual path) broke float32 dtype invariant → Triton kernel
  recompiled every forward pass at layer 1 (INNOV_DTYPE is tl.constexpr). Fixed:
  `x = innovation.to(torch.float32).clone()`
- Same line: with dist-1 gates, `innov_pool[i-1] is x` (aliased tensors) → double
  gradient accumulation in backward. Fixed by `.clone()`.
- Fine-tune run name didn't append the embedding-gate suffix (name built from pretrain dir,
  bypassing the main name builder). Fixed in train.py fine-tune normalization block.

**Next step:** SQuAD fine-tune from variant #2 pretrain checkpoint (gated lres0.5,
no dist-1). If F1 improvement holds at L64, proceed to rerun all canonical gated runs
with embedding gates as the new default architecture.

**Paper implications if #2 confirmed at L64:**
- All depth-scaling, topology-vs-width, and task-generalization tables need rerunning
  with embedding gates as the new canonical gated architecture.
- Skip-pattern ablation (§5.5) needs rerun -- sensitivity to pattern likely reduced.
- §3 Method needs a paragraph on embedding gate design rationale.
- §6 Analysis: the residual_scale_0 spike story supports the "residual dilution" framing
  -- the optimizer was already trying to route embeddings efficiently; the architecture
  was not exposing the right channel.

---

## EXP-1: Learnable gate on local innovation (Innovation_j)

**Status:** ⏳ pending — run after canonical eval runs are complete

**Motivation / reviewer risk:**
The current equation

$$x_j = \alpha_j \cdot x_{j-1} + \text{Innovation}_j + \sum_{k < j-1} \text{Gate}_{k \to j} \cdot \text{Innovation}_k$$

singles out $\text{Innovation}_j$ as the only term without a learned scalar. A reviewer
will ask why. The honest answer is: (a) an implicit gate of 1 is a valid design choice,
and (b) a learned gate was tried earlier and convergence was problematic. Neither answer
is airtight without a fresh result under the current architecture.

**Why it might work now:** The earlier failure predates `--learnable-residual` (learnable
$\alpha_j$). The hypothesis then was that gating $\text{Innovation}_j$ without also
throttling the residual caused the model to kill local gradient flow while the residual
kept carrying signal. With `--learnable-residual` now standard, both terms can rebalance
together, which may stabilize training.

**Implementation (≈ 30 lines across model.py + train.py):**

1. Add to `TransformerConfig`:
   ```python
   learnable_innov_scale: bool = False
   ```

2. Add to `TransformerModel.__init__` (alongside `self.residual_scale`):
   ```python
   if config.learnable_innov_scale:
       init_val = math.log(math.exp(1.0) - 1.0)  # softplus_inv(1.0)
       self.innov_scale = nn.ParameterList(
           [nn.Parameter(torch.full((1,), init_val)) for _ in range(config.n_layer)]
       )
   ```

3. In the forward pass — append the **raw** innovation to the pool (so skip sources from
   other layers see the ungated value), then apply the local gate only when adding to `x`:
   ```python
   innovations.append(innovation)   # raw — unchanged
   local = F.softplus(self.innov_scale[i]) * innovation \
           if config.learnable_innov_scale else innovation
   x = F.softplus(self.residual_scale[i]) * x + local + skip_output
   ```

4. Log in `get_routing_stats()` alongside `residual_scale_i`:
   ```python
   if hasattr(self, 'innov_scale'):
       for i, s in enumerate(self.innov_scale):
           stats[f'innov_scale_{i}'] = F.softplus(s).item()
   ```

5. Add `--learnable-innov-scale` flag in train.py (same pattern as `--learnable-residual`).

**A/B test protocol:**
- Same config as canonical gated run (L32 or L64 D=512, S=W)
- Add `--learnable-innov-scale` flag alongside `--learnable-residual`
- Run limit=500 SQuAD eval; compare F1 vs gated baseline

**Possible outcomes and paper implications:**

| Result | Implication |
|---|---|
| F1 improves | Unified sum with all-learned gates; update equation and §3 prose |
| F1 flat | Keep current equation; add footnote "local gate ablated, no gain" |
| Diverges | Keep current equation; note in §3 that fixing the local gate at 1 was necessary for stability |

---

## EXP-2: L32 pretrain rerun at 15k steps (methodology cleanup)

**Status:** ✅ complete — 2026-05-21. All runs (L32/L64/L96) at 15k steps, context=512.
Depth-scaling comparison is now fully controlled. Results in `docs/eval_results.md`.

**Motivation:**
The canonical depth-scaling table (L32 / L64 / L96 at D=512) has a pretrain budget
mismatch: L32 pretrained for **20k steps**, L64 and L96 for **15k steps**. This means
the L32 vs L64 comparison is not fully controlled. Extra pretrain steps likely give L32
a small F1 boost, which could understate the L32→L64 gain for both vanilla and gated.
The L64 vs L96 comparison (both 15k) is clean and unaffected.

**Protocol:**
1. Pretrain L32 D=512 for **15k steps** (same recipe as L64/L96 pretrain)
2. Fine-tune vanilla and gated (same recipe: 15k steps, lr=5e-6 for vanilla; shock=0.5,
   gates-lr-mult=50, learn-residual init=0.5 for gated)
3. Run `tools/evaluate.py --limit 500` on both
4. Replace L32 rows in `docs/eval_results.md` with new numbers; archive old rows with
   a "(superseded, 20k pretrain)" label

**Expected outcome:** L32 F1 drops slightly (old numbers had a small extra-pretrain
advantage). The L32→L64 gap should widen a bit, strengthening the depth-scaling
narrative. Paper claim is unchanged; the rerun just makes the methodology clean.

---

## EXP-4: Skip-pattern ablation on fine-tuning F1 (L96 D=256)

**Status:** ⬜ pending — run after canonical eval runs are complete

**Motivation:**
The §5.4 skip-pattern ablation was run on WikiText-103 pretraining (val loss). The
absolute deltas are small (−0.03 to −0.12), and we already know from the L64 pretrain
outlier that pretraining loss and fine-tuning F1 can dissociate. A reviewer could ask
whether the pattern ordering (contig-64 > contig-32 > hybrid > custom) holds where the
paper's main claim lives — fine-tuning F1.

**Why L96 D=256 and not L32/L64:** we wish the pretraining ablation had been run at
L32 or L64 (faster), but the strongest fine-tuning deltas are at L96. Rerunning
pretraining at a shallower depth would mean new pretrain runs; fine-tuning the existing
L96 D=256 checkpoints is the cheap path.

**Cost:** vanilla L96 D=256 is already fine-tuned (31.33% F1, eval_results.md). Only 4
new fine-tune runs needed (hybrid, custom, contig-32, contig-64). At ~300–350 ms/step
× 15k steps each, roughly 4–6 GPU-hours total on Blackwell.

**Protocol:**
1. Fine-tune each of the four pretrain checkpoints on SQuAD 1.1 (same recipe as
   canonical gated runs: lr=5e-6, 15k steps)
2. Run `tools/evaluate.py --limit 500` on each
3. Add F1/EM rows to `docs/eval_results.md` skip-pattern section
4. Add a fine-tuning F1 column to the §5.4 table in `paper.md`

**Pretrain checkpoints (already exist):**
- `wikitext-103_gpt_L96_H8_emb256_steps15000_skip64-shock0.5-rlr50.0_hybrid_lres0.5`
- `wikitext-103_gpt_L96_H8_emb256_steps15000_skip64-shock0.5-rlr50.0_custom 2,3,4,5,6,7,8,9,10,11,12,13,60,61,62,63_lres0.5`
- `wikitext-103_gpt_L96_H8_emb256_steps15000_skip32-shock0.5-rlr50.0_lres0.5`
- `wikitext-103_gpt_L96_H8_emb256_steps15000_skip64-shock0.5-rlr50.0_lres0.5`

**Risk:** if the ordering changes between pretraining and fine-tuning, it complicates
the narrative but does not invalidate the main finding (contiguous always beats sparse
in pretraining; the question is just the relative ranking of hybrid vs contig-32). The
result would still support coverage > topology — it would just add nuance about which
metric best reflects the pattern's usefulness.

---

## EXP-6: OpenWebText pretrain at L64 — corpus generalization

**Status:** ⬜ pending — code support added to data.py (`--dataset openwebtext`)

**Motivation / paper claim:**
Directly addresses the "WikiText-103 artifact" concern. Shows that the gated advantage at
L=64 (the strongest and cleanest data point) replicates when pretraining on a qualitatively
different corpus — diverse web text vs. curated Wikipedia/book text. If the gated F1 gap
holds with OpenWebText as upstream, the depth-scaling and topology-vs-width claims survive
the most obvious corpus-specificity critique.

**Why L64 only:** It is the depth with the largest gated Δ and cleanest pretrain dynamics
(best val loss at step 9000, no extreme overfitting). Replicating the key result at one
depth is sufficient for a "corpus-generalization" paragraph; running all three depths would
be a separate experiment.

**Cost:** 2 pretrains (vanilla + gated L64 D=512) + 2 SQuAD fine-tunes. Roughly 1–2 GPU
days on Colab Blackwell. OpenWebText streams from `Skylion007/openwebtext` (HuggingFace);
first run downloads and caches ~500MB locally.

**Protocol:**
1. Pretrain L64 D=512 vanilla: `--dataset openwebtext --n-layer 64 --n-embd 512 --max-steps 15000 [standard flags]`
2. Pretrain L64 D=512 gated: same + `--max-skip 42 --shock-init 0.5 --gates-lr-multiplier 50 --learnable-residual --init-residual-scale 0.5`
3. Fine-tune both on SQuAD 1.1 at lr=1e-5, 15k steps
4. Run `tools/evaluate.py --limit 1000` on both
5. Report alongside WikiText L64 numbers in a "corpus comparison" table

**Expected outcome:** gated F1 gap of similar magnitude to WikiText L64 (+7.35 pp). If
the gap is in the same ballpark (±3 pp), the finding generalizes. If the gap collapses,
something is corpus-specific — itself a finding worth reporting.

**Paper placement:** one paragraph in §5.3 or a new §5.X "Corpus Generalization"; brief
mention in §1 Introduction and §7 Limitations.

---

## EXP-7: TriviaQA fine-tune at L64 — task generalization

**Status:** ⬜ pending — code updated to use "rc" (reading comprehension) variant

**Motivation / paper claim:**
Directly addresses the "SQuAD artifact" concern. Uses existing WikiText-103 L64 pretrained
checkpoints (vanilla + gated), so no new pretraining. If the gated advantage replicates on
TriviaQA, the finding is not specific to SQuAD's passage-extraction format.

**Why "rc" variant (important change from prior attempt):**
The prior TriviaQA attempt used the "unfiltered" variant (web search snippets). These
contexts often do NOT contain the answer in the truncated 800-char window — the model was
asked to answer without evidence, making convergence nearly impossible. The "rc" variant
provides Wikipedia passages guaranteed to contain the answer, making it structurally similar
to SQuAD. Code in data.py now uses `"rc"` with cache files `triviaqa_rc_train.txt` /
`triviaqa_rc_val.txt` (distinct from old unfiltered cache files, so re-download will
trigger automatically).

**Cost:** 2 fine-tune runs (vanilla + gated L64 D=512) from existing WikiText pretrain
checkpoints. A few hours on Colab.

**Protocol:**
1. Fine-tune L64 D=512 vanilla: `--dataset triviaqa --from wikitext-103_gpt_L64_H8_emb512_steps15000 --lr 1e-5 --max-steps 15000 [standard flags]`
2. Fine-tune L64 D=512 gated: same from the gated pretrain checkpoint
3. Run `tools/evaluate.py --limit 1000` on both (evaluate.py already handles triviaqa)
4. Report Δ F1 and compare to SQuAD L64 result

**Expected outcome:** convergence (unlike prior attempt), with a gated Δ in the same
direction as SQuAD. Magnitude may differ — TriviaQA rc is harder — but the sign should
hold.

**Risk:** if TriviaQA rc still doesn't converge, diagnose via loss curves before any
further retry. Possible fallbacks: NewsQA (near-identical to SQuAD format, minimal new
plumbing) or BoolQ (simpler yes/no format, different metric).

**Paper placement:** alongside EXP-6 in a generalization subsection; one row each in a
"dataset comparison" table.

---

## EXP-5: Width generalization — D=256 vanilla and gated at L32 and L64

**Status:** ⬜ pending — lower priority, requires new pretrains

**Motivation / paper claim:**
Claim 1 (§5.2 Topology vs Width) compares gated D=512 against vanilla D=768. EXP-5 would
extend the width axis downward: does gated D=512 also beat vanilla D=256, and does gated
D=256 beat vanilla at an even narrower width? More practically, it would show that the
gated advantage is not specific to one width pair and that the gain survives across widths
within the range optimal for this dataset/pretrain setup (the user's working hypothesis
being that D eventually gets too large and the model starts overfitting).

**What's missing:**
No 15k-step pretrains exist for L32 D=256 or L64 D=256 (only 20k-step pretrains in the
archived folder). Requires 4 new pretrains (L32/L64 × vanilla/gated at D=256) before
fine-tuning can begin.

**Protocol:**
1. Pretrain L32 D=256 vanilla and gated (15k steps, same recipe)
2. Pretrain L64 D=256 vanilla and gated (15k steps, same recipe)
3. Fine-tune all four on SQuAD 1.1 (15k steps, lr=1e-5)
4. Run `tools/evaluate.py --limit 1000` on all four
5. Add rows to the topology-vs-width table in §5.2 and eval_results.md

**Note:** L96 D=256 vanilla and gated fine-tunes already exist (from the skip-pattern
ablation pretrains) but were run at lr=5e-6 (the LR confound). Rerun at lr=1e-5 if
including L96 D=256 in this table.

**Expected outcome:** gated D=256 beats vanilla D=256; gated D=256 likely trails vanilla
D=512 (width still matters below some threshold). Result would establish the width range
within which topology substitutes for width.

---

## EXP-8: Third fine-tuning task — firm up task-generalization claim

**Status:** 🟡 in progress — adapter landed 2026-05-31 (branch `feat/hotpotqa-distractor`,
`data.py` + `tools/evaluate.py`). Fine-tune runs queued.

**EXP-7 depth-scaling update (2026-06-23, canonical):** L96 D=512 TriviaQA gated Δ = +14.12 pp F1
(vanilla 37.76%, gated 51.88%, n=1629 answerable-only). This supersedes the 2026-05-30 pre-canonical
figure (+4.83 pp, n=392, no answerable filter). Depth *does* amplify the gated benefit on TriviaQA — vanilla
drops −7.67 pp F1 from L64→L96 while gated rises +3.01 pp, mirroring the SQuAD pattern. Per the
decision rule below, EXP-8 is now **lower priority** (the TriviaQA gap widened substantially with depth).

**Motivation / paper claim:**
After EXP-7, the evidence is asymmetric: SQuAD shows a strong gated win (gated D=512 beats
vanilla D=768 at every depth, margin widening monotonically from +2.25 pp to +6.33 pp F1
across L32/L64/L96); TriviaQA at L64 D=512 shows a directionally consistent but smaller
gain (+4.28 pp F1 over vanilla D=512, but falls 1.73 pp short of vanilla D=768). Without
a third task, a reviewer can plausibly argue the SQuAD result reflects a singularity of
the extractive-passage format. A third successful case removes that argument.

**Decision rule:** if the in-progress **L96 D=512 TriviaQA** run (under EXP-7) shows the
gated gain widening with depth in the same pattern as SQuAD (i.e. the TriviaQA gap goes
from ~+4 pp at L64 to noticeably larger at L96), one well-explored second task may be
enough — EXP-8 becomes lower priority. If the TriviaQA gap stays flat or shrinks with
depth, EXP-8 becomes near-must-have before submission.

**Candidates (ranked by fit):**

| Task | Why it fits | Cost vs SQuAD infra | Likely gated outcome |
|---|---|---|---|
| **HotpotQA distractor** | Multi-hop span extraction from multiple paragraphs — directly tests whether gates help when information must be composed across passages, the exact mechanism the gate topology is hypothesized to enable | Low — span-extraction format, same loss/eval as SQuAD; data adapter ~30 LoC | Clean gated win if hypothesis is right; informative either way |
| **NewsQA** | Same span-extraction format as SQuAD but on news passages (different domain). Cheapest possible third task. | Trivial — near-identical to SQuAD plumbing (~10 LoC adapter) | Likely mirrors SQuAD result — useful as "domain generalization" rather than "structural generalization" |
| **DROP** | Extractive + discrete reasoning (counting, arithmetic). Span answers but custom numerical F1. | Medium — requires DROP-specific F1 scorer, ~80 LoC | Could go either way; hardest task in the set, most impressive if gates win |
| **RACE** | Multiple-choice reading comprehension. Tests gate utility under classification rather than span supervision. | High — new head, new loss, new eval path (~150 LoC) | Most novel but most expensive; can be cut |

**Recommendation:** start with **HotpotQA distractor**. It is the cheapest task that
adds a *structurally* different argument (multi-hop composition) rather than just a
domain-swap argument. NewsQA is a fallback if HotpotQA convergence is problematic.

**Cost:** 2 fine-tune runs (vanilla + gated L64 D=512) from existing WikiText pretrain
checkpoints. ~4–6 GPU-hours on Colab Blackwell. No new pretraining.

**Protocol:**
1. Add HotpotQA distractor adapter to `data.py` (concatenate gold + distractor paragraphs
   as context; supporting facts ignored for v1; answer text from the `answer` field)
2. Fine-tune L64 D=512 vanilla and gated from existing WikiText-103 15k checkpoints
   (same recipe as EXP-7: lr=1e-5, 15k steps)
3. Run `tools/evaluate.py --limit 1000` on both (SQuAD-style EM/F1 scorer reusable)
4. Add row to the generalization summary table in `docs/eval_results.md`
5. Add at most one paragraph to the generalization section of `paper.md`

**Expected outcome:** gated Δ F1 positive and meaningfully larger than the TriviaQA Δ —
the hypothesis being that multi-hop composition exercises the skip-graph topology in a
way single-passage extraction does not. If the Δ is comparable to TriviaQA (~+3–4 pp),
the generalization claim is still supported but weaker. If the Δ is negative or zero,
re-examine whether the gate benefit is genuinely task-bound to SQuAD-style supervision.

**Risk:** HotpotQA distractor passages can exceed the 512 context length after
concatenation. If truncation degrades both vanilla and gated comparably, the comparison
is still fair. If gated degrades more (because relevant content gets dropped from later
positions where skip routing matters), that itself is informative and worth a footnote.

**Paper placement:** one row in the generalization summary table (§5.X "Task
generalization"); one paragraph in the same section discussing the multi-hop angle.

---

## EXP-3: Gate learning-rate multiplier sensitivity (L32 quick sweep)

**Status:** ⬜ low priority — run after EXP-1 and EXP-2

**Motivation:**
The gate LRM of 50× is presented in §3.4 as a necessary recipe ingredient but was chosen
empirically. A reviewer may ask whether the result is sensitive to this choice. A short
sweep would let us either (a) report a robust range, or (b) confirm 50× is the right
ballpark and add error bars / sensitivity language.

**Protocol:**
- Base: L32 D=512 gated (15k pretrain, same as canonical)
- Sweep LRM values: 10×, 25×, 50× (baseline), 100×
- Run `tools/evaluate.py --limit 500` on each
- Report F1 vs LRM; if flat across a range, note robustness in §3.4 prose

**Expected outcome:** Performance likely degrades below ~10× (gates too slow) and
possibly above ~100× (gates dominate, trunk underfit). If the 25–100× range is flat,
we can strengthen the claim that 50× is not a fragile choice.
