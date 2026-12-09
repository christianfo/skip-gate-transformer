# Related Research

Papers and foundational work relevant to the Transformer Graph skip-gate and cross-layer routing architecture.

> **Last full re-survey: 2026-09-22.** The previous version of this file (written 2026-04-27) claimed
> that no prior work combined scalar-gated skip connections with our thesis. That claim was false when
> written and is corrected below. Learned scalar weighting of cross-layer connections — over pre-residual
> block outputs, i.e. innovations — is established prior art dating to 2023 (ELC-BERT), and was scaled to
> 48B with input-dependent weights in 2026 (AttnRes).

## Positioning

The mechanism is not ours and we should not claim it. What is ours is the regime and the measurement.

**Not novel — do not claim:**

1. **Scalar-gated cross-layer connections.** ELC-BERT (2023) and DenseFormer (NeurIPS 2024) both learn
   one scalar per directed layer-to-layer connection. This has been prior art since 2023.
2. **Routing innovations rather than hidden states.** ELC-BERT (2023) already does it: its Eq. 2 is
   `h_out^n = att(h_in^n) + mlp(h_in^n + att(h_in^n))` — the block contribution with no input carry — and it
   writes the standard residual as `h_in^n = Σ h_out^i`, the unrolled sum of innovations. AttnRes (2026)
   aggregates the same `f_i(h_i)` plus the embedding as source 0, input-dependent, at 48B on 1.4T tokens.
   MRLA does the same. Only DenseFormer mixes post-residual states.
3. **Negligible parameter overhead.** Every member of this family has it. Vertical Attention adds
   `L(L+1)/2` scalars; ours is 4,127 at L96 against their 4,656 at the same depth. Not a differentiator.
4. **Interpretable triangular routing heatmaps.** ELC-BERT, DenseFormer, Vertical Attention and AttnRes
   all produce and visualize them the same way.

**Genuinely ours:**

1. **The capacity–depth interaction.** Prior work either scales depth at fixed width (DenseFormer, 48
   and 72 blocks) or grows depth and width together (Vertical Attention: 6–12 blocks at D ∈ {192, 384,
   768}; AttnRes: 12–17 blocks at d_model ∈ [896, 1264]). **Nobody varies width at fixed depth**, so
   nobody can measure how routing benefit depends on the width it substitutes for. This is the paper.
2. **The residual throttle α_j — and, only if it verifies, Ghost Layers.** ReZero and LayerScale put a
   learnable scalar on the block's *update*; ours is on the *identity path*. Only the latter lets a
   layer cut the accumulated stream while still emitting. The parameterization difference is solid.
   The empirical profile in §6.1 is from a superseded config and is blocked on EXP-10 (§6.1 ⏳);
   do not lean on it until re-measured.
3. **Depth.** L96 exceeds the deepest configuration in this family (DenseFormer's 72 blocks). AttnRes's
   sweep tops out at 17 blocks and its 48B flagship at 27.
4. **Fine-tuned downstream measurement.** Everyone else reports pretraining loss or few-shot ICL
   accuracy. We are not aware of another fine-tuned extractive-QA number in this family. Our §5.4
   dissociation — the wider baseline wins on pretrain loss at L64 yet loses on F1 at every depth —
   is corroborated by Zhao et al. (2026) finding the same loss-to-downstream gap for this class of
   intervention.

**Known exposure:** data scale. WikiText-103 is ~103M tokens against Vertical Attention's 20B,
DenseFormer's 17B and AttnRes's 1.4T. Expect to be asked whether the result survives a real token
budget, and whether the comparisons clear a multi-seed noise floor (Zhao et al., 2026).

---

## Learned Depth-Wise Aggregation (the direct lineage)

### Not all layers are equally as important: Every Layer Counts BERT — ELC-BERT (Charpentier & Samuel, CoNLL BabyLM 2023)
- **Link:** https://arxiv.org/abs/2311.02265
- **Mechanism:** Replaces each layer's residual input with a softmax-normalized convex combination of
  all preceding layer outputs (Eq. 6): `h_in^n = Σ α_{i,n} · h_out^i`, one learnable scalar per (source,
  target). Raw weights init to zero except `α̂_{n-1,n} = 1`, biasing toward the previous layer.
- **Relation:** The earliest published form of our mechanism, and it already routes **innovations**: Eq. 2
  defines `h_out^n = att(h_in^n) + mlp(h_in^n + att(h_in^n))` with no `h_in^n` carried through, and the
  standard residual is written as `h_in^n = Σ h_out^i`. The softmax makes the carry and the shortcuts one
  set of coefficients that must sum to 1. Won both BabyLM tracks (24M/10M-word and 98M/100M-word).

### DenseFormer (Pagliardini, Mohtashami, Fleuret & Jaggi, NeurIPS 2024)
- **Link:** https://arxiv.org/abs/2402.02622
- **Mechanism:** Depth-Weighted-Average — scalar per (block, source), **unconstrained** (no softmax),
  identity-initialized (α_ii = 1, rest 0). Dilated variant keeps only every k-th predecessor
  (k ∈ {1,2,4,12}); DWA period p inserts modules every p blocks.
- **Scale:** 48- and 72-block models, ~378–548M params, OpenWebText2 (~17B tokens).
- **Relation:** Closest *published* peer on mechanism and the only one in the family at comparable depth.
  Its dilation is a different sparsification axis than our contiguous window. Its zero-init working fine
  is worth reconciling against our shock-init finding — see the softplus-saturation hypothesis in §3.2.
  Note AttnRes's reimplementation scores 1.767 against a 1.766 baseline, i.e. no gain in their hands.

### Attention Residuals — AttnRes (Kimi Team, 2026)
- **Link:** https://arxiv.org/abs/2603.15031
- **Mechanism:** `h_l = α_0l·h_1 + Σ_{i<l} α_il·f_i(h_i)` — softmax attention over depth from a single
  learnable pseudo-query `w_l ∈ R^d` per layer, **input-dependent**. Aggregates pre-residual sub-layer
  outputs with the embedding as source 0. Block AttnRes partitions L layers into N blocks, cutting
  memory/communication from O(Ld) to O(LN).
- **Scale:** Scaling sweep 194M–528M (12–17 blocks); flagship Kimi Linear 48B/3B-active, 27 blocks,
  1.4T tokens, coarsened to 10 depth-wise sources.
- **Relation:** The paper we cannot route around. Same dilution motivation, same source set. **Useful to
  us:** their Table 4 ablation puts input-*independent* mixing at 1.743 vs 1.737 for full input-dependent,
  so static gating retains most of the gain — cite in §5.5. Their Table 5 is a good map of the field.

### Vertical Attention (Kojima, Iwasawa, Yokota, Miyao, Suzuki & Matsuo — unpublished)
- **Link:** https://openreview.net/forum?id=A6uabXKiXc — **rejected** from ICLR 2026, not on arXiv.
  Local copy: `scratch/24363_Vertical_Attention_Autom.pdf`
- **Mechanism:** Learnable scalar scores `s_l ∈ R^l`, softmax-normalized, then reweighted by `1/‖h_i‖₂`.
  Aggregates per-layer outputs `h_i` whose relation to the residual is **unspecified**: Eqs. 5–6 as printed
  feed the aggregate to MHA→MLP with no residual term, but the prose says the Llama-3 MHA/MLP modules are
  unmodified (which carry internal residuals). Reviewer 2 raised exactly this (W3); the rebuttal we have
  does not answer it. `L(L+1)/2` added params.
- **Scale:** 6/8/12 blocks, 50M/100M/300M, Fineweb-Edu, 20B tokens, ctx 4096.
- **Results:** Perplexity 24.40 → 22.89 at 12 blocks (6.2%). At 6 and 8 blocks, *fixed* hand-crafted maps
  (U-Net, i-Net) beat learned routing — routing gain is monotone in depth, which corroborates our §5.3.
  Downstream is 4-shot accuracy on seven multiple-choice benchmarks, +0.6/+0.3/+0.5 avg, with ARC-c
  (17–20%) and OBQA (14–17%) *below* 25% chance. **No EM/F1 anywhere.**
- **Also useful:** trunk LR 1e-4 constant, routing-param LR swept and set to **1e-2 — a 100× multiplier**,
  with "too small a learning rate prevents the attention map from evolving." Independent support for the
  gate LR boost during pretraining, which §3.4 currently lists as untested.
- **Caution:** rejected partly for not distinguishing itself from ELC-BERT and DenseFormer, which the
  authors conceded. Cite as concurrent unpublished work; do not anchor our positioning to it.

### LAuReL: Learned Augmented Residual Layer (Menghani, Kumar & Kumar, 2024)
- **Link:** https://arxiv.org/abs/2411.07501
- **Summary:** Generalizes the residual with a learned (optionally low-rank, W = AB + I) transform over
  previous activations. +0.012%/+0.1% params at 1B/4B; 2.54–20.05% downstream gains.

### DeepCrossAttention (2025)
- **Link:** https://arxiv.org/abs/2502.06785
- **Summary:** Input-dependent weights combining layer outputs plus depth-wise cross-attention. Reports
  same quality up to 3× faster.

---

## Scalars on the Residual Branch (relevant to α_j)

### ReZero (Bachlechner et al., 2020) — https://arxiv.org/abs/2003.04887
### LayerScale / CaiT (Touvron et al., 2021) — https://arxiv.org/abs/2103.17239
Both attach a learnable scalar (or diagonal) to each block's **update**, holding the identity at 1.
Ours is the inverse. This must be stated explicitly in §3.1 or a reviewer reads α_j as ReZero.

### Highway Networks (Srivastava et al., 2015) — https://arxiv.org/abs/1505.00387
Learned element-wise gates interpolating between transform and identity. The ancestor of both forms.

---

## Widening the Stream Instead (the competing answer to our title)

- **Hyper-Connections** (Zhu et al., 2024) — https://arxiv.org/abs/2409.19606. Replaces the single
  residual stream with m parallel streams and learned mixing matrices.
- **Frac-Connections** (Zhu et al., 2025) — https://arxiv.org/abs/2503.14125. Partitions existing width
  instead of expanding it. 7B MoE, 3T tokens.
- **Virtual Width Networks** (ByteDance Seed, 2025) — https://arxiv.org/abs/2511.11238. Decouples
  representational width from backbone width; ~log-linear virtual-width/loss relation. **The direct
  threat to "Topology as an Alternative to Width."**
- **Variable-Width Transformers** (Wu et al., 2026) — https://arxiv.org/abs/2606.18246. Non-uniform width
  across depth, 200M–3B, 22% fewer FLOPs.
- **Hourglass Transformers** (Liao et al., 2026) — https://arxiv.org/abs/2602.06471. Depth-width trade-off
  at matched parameter budgets, 113M–8B.

---

## Dynamic Depth & Token Routing

- **Mixture-of-Depths** (Raposo et al., 2024) — https://arxiv.org/abs/2404.02258
- **LayerSkip** (Elhoushi et al., 2024) — https://arxiv.org/abs/2404.16710
- **Universal Transformers** (Dehghani et al., 2019) — https://arxiv.org/abs/1807.03819
- **Dr.LLM** (ICLR 2026) — per-layer routers attached to pretrained models.
- **PoLar** (Li et al., 2026) — https://arxiv.org/abs/2606.06574. Per-input programs that skip or loop layers.
- **SATFormer** (Gunasekaran et al., 2026) — https://arxiv.org/abs/2605.03953. Context-dependent gate on
  first-layer value access.
- **Learning to Skip the Middle Layers** (Lawson & Aitchison, 2025) — https://arxiv.org/abs/2506.21103.
  Useful **negative** result: no loss/FLOP improvement at the scales tested.

All route *tokens* through different paths. Ours routes *layers* to each other, statically.

---

## Methodology Standard We Will Be Held To

### Most Transformer Modifications Still Do Not Transfer at 1-3B (Zhao et al., 2026)
- **Link:** https://arxiv.org/abs/2605.20798
- **Summary:** Retests 20 post-2021 modifications at 1.2B/3B under iso-data/iso-compute with a multi-seed
  noise floor. Only two clear Bonferroni at 1.2B; one then fails to train at 3B. The loss-to-downstream
  gap widens several-fold for attention-output modifications.
- **Relation:** Cite in §6.5. Its conclusion — noise-floor reporting, downstream evaluation and cross-scale
  stability are now prerequisites — is both a caution on our scale and an argument for our §5.4 framing.

---

## Foundational & Interpretability

- **ResNet** (He et al., 2015) — https://arxiv.org/abs/1512.03385
- **DenseNet** (Huang et al., 2017) — https://arxiv.org/abs/1608.06993. Closest architectural ancestor;
  concatenation rather than gating.
- **Cross-Layer Attention** (Brandon et al., 2024) — https://arxiv.org/abs/2405.12981
- **Value Residual Learning / ResFormer** (Zhou et al., 2024) — https://arxiv.org/abs/2410.17897
- **Mixture-of-Experts** (Shazeer et al., 2017) — https://arxiv.org/abs/1701.06538
- **A Mathematical Framework for Transformer Circuits** (Elhage et al., 2021) —
  https://transformer-circuits.pub/2021/framework/index.html
- **Toy Models of Superposition** (Elhage et al., 2022) —
  https://transformer-circuits.pub/2022/toy_model/index.html. Capacity argument underpinning the
  capacity–depth thesis.
- **Talking Heads** (Merullo et al., 2024) — https://arxiv.org/abs/2406.15039
