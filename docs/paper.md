# Gated Skip Connections Substitute for Width in Deep Transformers

> Code: https://github.com/christianfo/skip-gate-transformer, with `README.md` for setup. All numbers: `docs/eval_results.md` in the same repository.

---

**Statement on how this work was produced.** This paper is the work of a single
author with substantial assistance from Claude (Anthropic). The model wrote most of
the code, the analysis scripts and the prose, under the author's direction. The
research questions, the architecture and design decisions, the choice of experiments,
the review of every code change and every result, and the claims made here are the
author's, who takes responsibility for them. Everything reported can be reproduced
from the public repository.

## Abstract
Modern transformers scale depth $L$ and embedding dimension $D$ together, a pattern established by empirical scaling laws (Kaplan et al., 2020). We propose *residual-stream dilution* as one mechanistic interpretation of why width is needed: as features propagate through many additive layer updates, they become embedded in sums of many subsequent contributions, and a wider hidden state keeps them separable. Widening is expensive, since each of the $L$ layers contributes $\mathcal{O}(D^2)$ parameters. We study a cheap alternative: gated skip connections, *skip gates* for short, one learnable scalar per direct route from one layer's innovation (its attention+MLP output, prior to residual fusion) to a later layer's input, the gates independent and unnormalized, beside a residual carry with its own learned scale, and with the raw token embedding as one more source. Learned depth-wise aggregation of this kind has precedents (ELC-BERT, DenseFormer, Attention Residuals). What has not been measured is whether it substitutes for width, and how its value depends on the width it replaces. The construction adds 1,497 / 2,873 / 5,184 parameters at $L \in \{32, 64, 96\}$, under 0.002% of a $D=512$ base.

In a controlled head-to-head on WikiText-103 pre-training followed by SQuAD 1.1 fine-tuning, adding these scalars to a $D=512$ base model yields +10.91 / +8.17 / +11.87 pp F1 at the three depths, while a 50% wider $D=768$ baseline (139 / 265 / 391 million additional parameters) yields +2.43 / +3.64 / +1.52 pp. Skip gates beat the wider baseline at every depth, by +4.53 to +10.35 pp F1, peaking at $L=96$, where we posit that dilution is most severe, and the advantage holds on TriviaQA rc and HotpotQA and on a second pre-training corpus. Pre-training loss does not predict this ranking. At $L=64$ the wide baseline reaches the lower pre-training loss, yet the gated model scores 4.5 pp higher on F1.

Inside the trained models, the gates take over from the residual stream. The per-layer residual carry closes across two-thirds of the depth whenever gates are present and at no layer without them, removing it entirely costs under one point of F1, and the learned routing is set in pre-training and left unchanged by three fine-tunes. A fused Triton kernel keeps the aggregation tractable, but its memory traffic means the wall-clock savings do not yet match the parameter savings: gated $D=512$ serves 1.13 to 1.34× faster than the iso-quality $D=768$ and trains 8% faster per step (§5.6).

---

## 1. Introduction
Modern transformers scale capacity along two axes, depth $L$ and embedding dimension $D$, and the conventional recipe (Kaplan et al., 2020) grows them together to absorb larger datasets. The two axes are coupled by *residual-stream dilution*: each additional layer embeds earlier features in a sum of successive updates competing for the same channel, and widening the stream is the conventional way to buy back the headroom they need (§2).

Given the quadratic-in-$D$ cost of widening, spending that capacity on what is essentially a transport problem, pushing features intact through the residual stream so later layers can read them, is wasteful. If that transport problem could be addressed directly, by adding targeted shortcuts between the layers that need to communicate, much of the residual stream's width could be freed for the feature transformations it was nominally introduced to support. This paper investigates that alternative.

We pursue this alternative through *skip gates*: a compact set of learnable scalar weights, each parameterizing a direct route from one layer's *innovation* (the output of its attention and MLP sub-blocks, before fusion into the residual stream) to a later layer's input. The receiving layer reads a gated sum of innovations from a pattern of preceding layers in addition to its standard residual input. We extend this mechanism with gates routing from the raw token embedding as a virtual source at depth zero, giving later layers unobstructed access to token identity even at extreme depth. In our settings the entire mechanism adds at most 5,184 parameters, under 0.002% of a $D=512$ base model. The construction is specified in §3.

**Empirically, the substitution holds in our setting.** In a controlled head-to-head at $L \in \{32, 64, 96\}$, skip gates outperform the 50% width increase at every depth tested, with the F1 advantage ranging from +4.53 to +10.35 pp F1 (Figure 1).

![Figure 1](figures/figure1_topology_vs_width.png)

*Figure 1: **Skip gates beat a 50% width increase at every depth.** SQuAD 1.1 F1 for three configurations at each depth $L \in \{32, 64, 96\}$: Vanilla $D{=}512$ baseline (grey), Gated $D{=}512$ (blue, ours; +1,497 / +2,873 / +5,184 parameters), and Vanilla $D{=}768$ (orange; +139 / +265 / +391 M parameters). The gated model with under 0.002% added parameters exceeds the wider baseline at every depth, by +8.48, +4.53 and +10.35 pp F1.*

**Contributions.**
- We demonstrate, in the WikiText-103 → SQuAD 1.1 setting at $L \in \{32, 64, 96\}$, that a compact scalar gating mechanism substitutes for and exceeds a 50% increase in embedding dimension on downstream F1, that is, F1 after fine-tuning on the task, at every depth tested (§5.2).
- We show that the gated advantage over the same-width baseline holds at every depth: +10.91 / +8.17 / +11.87 pp F1 at $L \in \{32, 64, 96\}$ (§5.3). With one run per depth and a seed-to-seed spread of 3 pp (§5.7), we do not rank the depths.
- We confirm the gated advantage on two structurally distinct QA tasks beyond SQuAD 1.1, TriviaQA rc and HotpotQA distractor, and on a second pre-training corpus. The gain is not SQuAD-specific, gated $D=512$ beats the 50% wider baseline on all three tasks at both depths, and the gain holds when both models are pre-trained on OpenWebText, where the vanilla model loses most of its TriviaQA accuracy and the gated model does not (§6.4).
- We show that pre-training loss does not predict the result: at $L=64$ the wide baseline leads gated $D=512$ on WikiText-103 loss and trails it by 4.53 pp on F1 (§5.4).
- We look inside the trained models (§6). With gates present, the per-layer residual carry closes across two-thirds of the depth at every depth tested, and without them it stays open at every layer; removing the carry entirely costs 0.90 pp F1 (§5.5.2); and the routing is set in pre-training, with three fine-tunes leaving it unchanged.
- We show that though skip gates are cheap in parameters they cost compute in our implementation. Each layer's cost grows with the number of sources in its skip pattern. Quality rewards the contiguous pattern: the sparse patterns we tried gave up too much quality for the cost saving, so the remaining gain lies in making dense aggregation cheaper, not in connecting less (§5.5.4, §5.6).
- We release a fused Triton kernel for the skip-gate aggregator's forward and backward passes that keeps dense routing tractable at depth: gated $D=512$ trains 8% faster per step than the iso-quality vanilla $D=768$ and serves 1.13–1.34× faster, though neither yet matches the 54% parameter saving (§5.6).

---

## 2. Background and Motivation
A standard pre-norm transformer is a stack of $L$ blocks, each updating a single $D$-dimensional hidden state, the *residual stream*, by addition:

$$x_{j} = x_{j-1} + \text{Innovation}_j, \qquad j = 1, \ldots, L,$$

where $\text{Innovation}_j$ is the output of layer $j$'s attention and feed-forward sub-blocks. This single stream serves two roles simultaneously. It is the *input* to every layer (each block reads $x_{j-1}$ to compute its innovation), and it is also the only *output channel* by which information from earlier layers reaches later ones (each block writes its innovation into the stream by addition).

The cost of this dual role is the residual-stream dilution of §1, stated here more precisely. A feature deposited by layer $k$ is still mathematically present in $x_j$ for any $j > k$, but it is embedded in a sum with $j - k$ subsequent contributions, most of which are irrelevant to the layer that needs it. Depth adds contributions between the producing layer and the consuming one. Narrow width leaves fewer dimensions to carry independent features without mutual interference. Deep, narrow configurations stress both axes at once and are the regime where the bottleneck is tightest.

The Attention Residuals work (Kimi Team, 2026) measured this effect directly at scale. Under pre-norm, residual magnitudes grow with depth, so each layer's contribution is a progressively smaller fraction of the state it is added to. Later layers learn increasingly large outputs to retain influence, a dynamic the authors report to destabilize training and to leave output magnitudes and gradient norms unevenly distributed across depth.

The mechanistic-interpretability literature describes the same object from the other side: the residual stream is a shared communication bus that heads and MLPs read from and write to (Elhage et al., 2021), with a capacity argument for why narrow streams force features into overlapping subspaces (Elhage et al., 2022). *Talking Heads* (Merullo et al., 2024) finds that trained transformers already use low-rank subspaces of the stream for inter-layer communication; skip gates make that communication explicit and individually addressable.

The conventional response is to widen the stream: increase the embedding dimension $D$, giving the residual state more dimensional headroom to carry orthogonal features without interference. This works, but it scales the entire architecture at a quadratic cost: every block contributes $\mathcal{O}(D^2)$ parameters through its attention and feed-forward projections, paid by all $L$ layers regardless of which layers are actually bandwidth-limited. The remedy is also coarse: it gives every feature, at every layer, more headroom, when the underlying problem, the right information reaching the right layer, is structural rather than purely dimensional.

Responses to this bottleneck fall into two families. One widens or multiplies the stream itself, by raising $D$ or by carrying several parallel streams. The other leaves the stream's width alone and adds explicit cross-layer routing, so that a feature can reach its consumer without surviving the intervening additions. §4 surveys both. This paper belongs to the second family, and the question it puts to the first is not which mechanism wins outright, but how the value of routing depends on the width it is offered as a substitute for.

Concretely, suppose layer $j$ could read directly from the innovation produced by some earlier layer $k < j - 1$, bypassing the intervening residual stream entirely. A single learnable scalar weight $g_{k \to j}$ suffices to control how much of $\text{Innovation}_k$ layer $j$ admits. Equipped with such connections, the network forms a directed acyclic graph (DAG) of innovation pathways laid over the sequential residual stream, rather than relying on the stream alone. The parameter cost is small: with a skip pattern of up to $R$ sources per receiving layer, the construction adds $\mathcal{O}(L \cdot R)$ scalars (fewer than 4,200 at $L=96$, $R=64$) and one LayerNorm, 5,184 parameters in all, several orders of magnitude smaller than the $\mathcal{O}(L \cdot D^2)$ cost of widening. Whether such a scalar, content-independent intervention can substitute for added width, and whether the substitution holds as that width is varied, is an empirical question; §3 specifies the mechanism and §5 addresses it directly.

---

## 3. Method
### 3.1 Architecture

We build on a standard GPT-style transformer with pre-norm residual blocks. Each block
computes an *innovation*, the residual delta produced by its attention and MLP sub-layers,
which is added to the residual stream:

$$x_j = \alpha_j \cdot x_{j-1} + \text{Innovation}_j + \sum_{k \in \mathcal{S}(j)} g_{k \to j} \cdot \text{Innovation}_k$$

where $\mathcal{S}(j) = \{\max(0, j-R), \ldots, j-2\}$ is the source pattern (contiguous, with reach $R$; §3.3),
$\alpha_j$ is a per-layer learnable residual scalar, and each $g_{k \to j}$
is a learned scalar *skip gate* on the *skip route*, or skip connection, from $k$ to $j$. The local innovation $\text{Innovation}_j$ carries an implicit gate
of 1. Note where $\alpha_j$ sits: it scales the *incoming residual stream*, while the local innovation enters at unit weight. This inverts ReZero (Bachlechner et al., 2020) and LayerScale (Touvron et al., 2021), which place the learnable scalar on the block's update and hold the identity path at 1. The inversion matters for what the parameterization can express: a layer can cut the accumulated stream it receives while continuing to write its own innovation forward, which a scalar on the update cannot. §6.1 examines whether trained models use this freedom.

The raw token embedding is a source as well. Written as $\text{Innovation}_0$, it is read
by every layer from the second through its own gate $g_{0 \to j}$, in addition to the
pattern $\mathcal{S}(j)$. This *embedding source* is not limited by the reach (§3.3);
§5.5.5 measures what it is worth. Before it is routed, the embedding passes through a
LayerNorm of its own, so that its scale matches the block innovations, which are
computed from normalized inputs. That LayerNorm carries $2D$ affine parameters
(1,024 at $D{=}512$), the only non-scalar parameters the routing adds; §3.5 counts
them.

The skip connections form a directed acyclic graph over layer innovations rather than
over residual stream states. The distinction matters: each gate routes the *transformed*
output of an earlier layer, not the accumulated hidden state, giving later layers direct
access to early-layer features without relying on the residual stream to carry them forward.
With a residual carry it is also the only consistent choice: a state already contains every
earlier state, so routing states would re-add the carried content once per source. (Summing
states additively in this architecture compounds the stream by about 1.5× per layer and
diverges within a few hundred steps; DenseFormer avoids this by making its weighted average
*replace* the carry.)

Figure 2 illustrates the mechanism for the first 4 layers of a larger model: innovations produced by each layer are routed forward through learned skip gates, allowing later layers to directly access earlier-layer features without depending on the residual stream to carry them forward.

<div align="center" style="max-width: 800px; margin: auto;">
  <img src="figures/Transformer-Graph-Architecture.svg" width="800" alt="Skip-Gate Architecture">
  <br>
  <em>Figure 2: Skip-Gate Architecture. Each layer emits an innovation that is routed forward through learned skip gates $g_{k \to j}$; the raw token embedding participates as a virtual source at depth 0. At each layer input, the gated skip contributions are summed with the residual stream, which is throttled by the learnable scalar $\alpha_j$.</em>
</div>
<br>

### 3.2 Gate parameterization

Each gate $g_{k \to j} = \text{softplus}(w_{k \to j})$, where $w_{k \to j}$ is a learned
scalar weight, ensuring positivity. We initialize all weights such that $g_{k \to j} = \kappa$
at the start of training, where $\kappa$ is a hyperparameter we call *shock-init*. Setting $\kappa > 0$
(we use $\kappa = 0.5$) is necessary: at $\kappa = 0$ the gate gradient
$\frac{d}{dw}\text{softplus}(w)\big|_{w \to -\infty} \to 0$, leaving gates permanently
closed. The residual scalar $\alpha_j$ is also softplus-activated. We initialize it to $0.5$ in all reported runs (the parameterization's default), throttling the sequential carry to roughly half-strength at the start of training so the gated paths are forced to contribute from the outset.

Two properties of this parameterization matter later. The carry can be attenuated independently
of any skip route, since $\alpha_j$ and the gates are separate scalars; §6.1 shows the trained
models using that freedom. And because the gates are non-negative and not normalized across
sources, a skip route can only add signal and the total routed mass into a layer is unconstrained,
where the softmax variants surveyed in §4 redistribute a fixed budget per layer and DenseFormer's
unconstrained weights can cancel as well as add. §6.2 shows the trained gates using that range.

### 3.3 Skip pattern

A layer's *skip pattern* is the set of distances at which it reads earlier
innovations, and its *reach* $R$ is the largest of those distances. The default
pattern is contiguous: layer $j$ reads every innovation from distance $2$ to
distance $R$, that is, the sources $\{\max(0, j-R), \ldots, j-2\}$, at most $R - 1$ of
them. Distance 1 is left to the residual carry, which already delivers the previous
layer's innovation. We set $R = \lfloor 2L/3 \rfloor$: 21, 42 and 64 at the three
depths.

The embedding source of §3.1 is not part of the pattern. Every layer from the second
reads it through its own gate, at any depth and under any pattern. §5.5.5 measures what
that route is worth (load-bearing at $L{=}32$, within noise at 64 and 96) and tests the
simpler alternative of limiting it to the pattern's reach like any other source.

§5.5.4 also examines the default reach from both sides. Below it, no sparser pattern we
tested reaches its quality; the best recovers 71% of the F1 gain with 61% of the
connections. Extending the reach to every predecessor adds 13% more gates
and returns $+0.58$ pp F1, within noise. The default sits where coverage stops paying.

### 3.4 Training recipe

All reported runs use a 50× learning-rate multiplier for the gate and residual-scalar parameters relative to the rest of the model. We adopted the boost early in the project on the intuition that scalar parameters with small gradient magnitudes might otherwise move too slowly during the available training window; a fine-tune ablation we ran after the fact finds the multiplier has no measurable effect once gates are initialized from a pre-trained checkpoint: on TriviaQA at $L{=}64$ the gated model scores 48.96 F1 with it off against 48.75 with it on (gates appear to be largely set during pre-training). Whether the boost is necessary during pre-training itself remains untested. All other hyperparameters follow standard practice: AdamW optimizer, cosine learning rate schedule, label smoothing 0.1 (fine-tune only).

### 3.5 Parameter overhead

The routing adds three sets of learned scalars and one LayerNorm, all negligible against the base model: one **innovation skip gate** per edge in the skip pattern, one **embedding skip gate** per layer from the second onward (the embedding source is not part of the pattern; §3.3, §5.5.5), one **residual-stream gate** $\alpha_j$ per layer (the learnable residual scalar of §3.1), and the $2D$ affine parameters of the **embedding LayerNorm** of §3.1. The counts below are for the contiguous pattern at the default reach $R = \lfloor 2L/3 \rfloor$ (21 / 42 / 64); the other patterns of §5.5.4 change only the first column.

| Depth | Reach $R$ | Innovation skip gates | Embedding skip gates | Residual-stream gates | Embedding LayerNorm | Total | % of D=512 base |
|------:|------------:|----------------------:|---------------------:|----------------------:|--------------------:|------:|----------------:|
| L32   |          21 |          410 |         31 |                   32 | 1,024 | 1,497 |         0.0015% |
| L64   |          42 |        1,722 |         63 |                   64 | 1,024 | 2,873 |         0.0014% |
| L96   |          64 |        3,969 |         95 |                   96 | 1,024 | 5,184 |         0.0017% |

The entire routing mechanism adds 5,184 parameters at L96, under 0.002% of a
D=512 base model.

---

## 4. Related Work
**Learned depth-wise aggregation.** One learned scalar per directed layer-to-layer connection is established prior art. ELC-BERT (Charpentier & Samuel, 2023) replaces each layer's residual input with a softmax-normalized convex combination of all preceding layer outputs, one learnable scalar per (source, target) pair, and won both tracks of the BabyLM challenge. DenseFormer (Pagliardini et al., 2024) applies the same idea to decoder-only language models under the name Depth-Weighted-Average, leaving the scalars unconstrained, initializing them to the identity, and sparsifying the connection set with a dilation factor that retains every $k$-th predecessor. *Vertical Attention* (Kojima et al., 2026), an unpublished concurrent submission, adds softmax normalization and a further reweighting by $\|h_i\|_2$. LAuReL (Menghani et al., 2024) generalizes the residual with learned low-rank projections over recent activations rather than scalars.

Our construction (§3.1, §3.2) differs from this family in two ways. The residual carry stays a path of its own, scaled by $\alpha_j$, with the skip routes added beside it, where the normalized variants fold carry and routes into one convex combination. And the gates are independent of one another: non-negative, not normalized across sources and not input-dependent, so the routed mass into a layer is unconstrained rather than a fixed budget (§6.2). Keeping the carry is also why we route innovations rather than states (§3.1). ELC-BERT and Attention Residuals (Kimi Team, 2026) route innovations too; DenseFormer routes states, which its replacing average allows.

**Content-dependent depth routing.** A more recent line makes the aggregation weights input-dependent. Attention Residuals (AttnRes; Kimi Team, 2026) replaces residual accumulation with softmax attention over depth, computed from a single learnable pseudo-query per layer, aggregating pre-residual layer outputs together with the token embedding as a depth-zero source, the ELC-BERT source set made input-dependent; MRLA and DeepCrossAttention (Heddes et al., 2025) pursue related input-dependent aggregation. It is validated at a scale we cannot approach: 48B total parameters pre-trained on 1.4T tokens. Between ELC-BERT and AttnRes, routing innovations is established at both ends of the scale range, and we make no claim to it. Our claim is bounded differently. Their own ablation finds input-*independent* mixing reaches 1.743 validation loss against 1.737 for the full input-dependent mechanism. The static scalar regime we study retains most of the available gain at a fraction of the machinery, consistent with the scalar-versus-vector comparison in §5.5. Their largest model also coarsens to ten depth-wise sources to control memory traffic. We explore only fine-grained per-layer routing; a depth-coarsened variant would cut the memory traffic that dominates our training cost (§5.6) and is a natural follow-up.

**Scalars on the residual branch.** Highway Networks (Srivastava et al., 2015) gate the residual pathway with learned element-wise gates. ReZero (Bachlechner et al., 2020) and LayerScale (Touvron et al., 2021) put a learnable scalar or diagonal on each block's update and hold the identity path at 1. Our $\alpha_j$ sits on the identity path instead (§3.1), which lets a layer cut the accumulated stream while still writing into it; §6.1 shows trained models doing so.

**Dense connectivity.** The residual connection (He et al., 2015) is the foundational skip mechanism. DenseNet (Huang et al., 2017) extends it to an all-to-all topology in convolutional networks, each layer receiving the *concatenation* of all preceding feature maps. Our topology is the transformer-side analogue with concatenation replaced by scalar gating, preserving the stream's fixed dimension and keeping the overhead at $\mathcal{O}(L \cdot R)$ scalars rather than the feature-dimension growth concatenation would induce.

**Widening the stream instead of routing through it.** A parallel line attacks the same bottleneck from the width axis, and is the direct alternative to this paper's thesis. Hyper-Connections (Zhu et al., 2024) replace the single residual stream with $m$ parallel streams and learned mixing matrices; Frac-Connections (Zhu et al., 2025) partition the existing width rather than expanding it, at up to 7B parameters on 3T tokens. Virtual Width Networks (Seed et al., 2025) decouple representational width from backbone width and report an approximately log-linear relation between virtual width and loss reduction. Variable-Width Transformers (Wu et al., 2026) and Hourglass Transformers (Liao et al., 2026) allocate width non-uniformly across depth, both finding the conventional uniform-width convention suboptimal. Collectively these results complicate any claim that width is a monolithic resource. What none of them addresses is how the benefit of explicit routing varies with the width it is meant to substitute for, the question §5.2 and §5.4 are built to answer.

**Conditional routing of tokens.** A separate body of work uses learnable gates to route *individual tokens* through different computation paths. Mixture-of-Experts (Shazeer et al., 2017) selects expert sub-networks per token; Mixture-of-Depths (Raposo et al., 2024) selects which tokens skip layers via top-$k$ routing; LayerSkip (Elhoushi et al., 2024) trains for early exit at inference; Universal Transformers (Dehghani et al., 2019) adapt depth per token through adaptive halting. The direction remains active, with per-layer routers attached to pre-trained models (Heakl et al., 2026), per-input programs that skip or loop layers (Li et al., 2026) and per-token gating of first-layer values (Gunasekaran et al., 2026), alongside a negative result on learned middle-layer skipping at the scales tested (Lawson & Aitchison, 2025). Our skip gates differ structurally from all of these: every gate is a static scalar applied uniformly to all tokens, and the topology is fixed at architecture-definition time rather than chosen per input.

**What remains open.** Across this literature the routing mechanism is well explored and the regime is not. Prior work either scales depth at fixed width (DenseFormer, at 48 and 72 blocks) or grows depth and width together (Vertical Attention at 6–12 blocks and $D \in \{192, 384, 768\}$; AttnRes at 12–17 blocks and $d_{\text{model}} \in [896, 1264]$, with a 27-block flagship). None varies width at fixed depth, so none can measure how the benefit of routing depends on the width it might replace. The evaluations are alike as well: each paper reports pre-training loss, the larger ones add few-shot benchmark accuracy, and none fine-tunes on a task, so we are not aware of a fine-tuned downstream measurement anywhere in this family. This paper is positioned on that gap: a deep, narrow regime ($L$ up to 96 at $D{=}512$), width varied independently of depth, and scored after fine-tuning on extractive QA (§5). The recent finding that most architectural modifications fail to transfer at 1–3B, and that loss-to-downstream gaps widen for precisely this class of intervention (Zhao et al., 2026), is both a caution about our scale and an argument for measuring downstream rather than on loss, a dissociation we observe directly in §5.4.

---

## 5. Experiments
### 5.1 Setup
**Datasets.** We pre-train all models on WikiText-103 and fine-tune on SQuAD 1.1. WikiText-103 provides a clean language-modelling objective at scale (~103M tokens); SQuAD 1.1 provides an extractive reasoning task in which every answer is a contiguous span drawn from the accompanying passage, enabling F1 and Exact Match (EM) measurement against gold spans. We use SQuAD 1.1 rather than SQuAD 2.0 because 2.0 additionally requires learning abstention on unanswerable questions, a separate skill that would confound the architectural comparison. We additionally evaluate on TriviaQA rc (at $L=64$ and $L=96$) and HotpotQA distractor (each question paired with its 2 gold paragraphs plus 8 retrieved distractor paragraphs, testing multi-hop reasoning amid irrelevant context) at $L=64$ and $L=96$ to test whether the gated advantage extends beyond SQuAD; results are reported in §6.4.

**Architecture.** All models use a GPT-style pre-norm transformer with $H=8$ attention heads. We vary depth $L \in \{32, 64, 96\}$ and embedding dimension $D \in \{512, 768\}$. The gated variant adds the skip connections described in §3; all other components (attention, MLP, normalization, positional embedding) are identical to the vanilla baseline.

**Training.** Pre-training runs 15,000 steps at context length 512 with AdamW and a cosine learning-rate schedule peaking at $3 \times 10^{-4}$. Fine-tuning runs an additional 15,000 steps on SQuAD 1.1 at LR $= 1 \times 10^{-5}$, with label smoothing 0.1. Each fine-tune starts from the final pre-training checkpoint of its configuration, which we call its trunk. Gate and residual-scalar parameters use a 50× LR multiplier throughout (§3.4). All depth/width comparisons share the same pre-training and fine-tuning protocol (steps, schedule, optimizer, batch size, context length, and learning rate).

**Evaluation.** We evaluate generatively: the model decodes autoregressively and is scored against the gold answer text, rather than extracting spans through a dedicated pointer head, keeping the architecture identical to what we pre-trained. Absolute F1 and EM are correspondingly lower than BERT-era extractive baselines, since generative outputs are unconstrained and can paraphrase or overrun the answer, but the gap between vanilla and gated is unaffected. We report F1 and EM on a random seed-42 shuffle of 1,000 validation examples for SQuAD 1.1 and HotpotQA, and on 3,000 TriviaQA rc examples filtered to those where at least one answer alias appears within the 512-token context window (~1,629 examples). Losses are mean per-token cross-entropy in nats, the natural-log unit, so a difference of 0.1 nats is a ratio of about 10% in the probability assigned to the correct token. Pre-training loss is measured on held-out WikiText-103 text, fine-tuned loss on the answer tokens of the validation examples.

**Checkpoint rule.** All scores are measured at each run's **final checkpoint**, a fixed budget with no checkpoint selection. Selecting by validation loss instead would not be neutral here. Every fine-tuning run reaches its loss minimum before step 15,000, but the wide baselines reach it earliest (step 5,500 for $L{=}64$ $D{=}768$, 6,500 for $L{=}96$ $D{=}768$) and the gated models latest (step 11,000 at $L{=}64$). Scoring at the minimum would therefore cost the wide baseline, the configuration §5.2 compares against, 3.05 pp of F1 at $L{=}64$ $D{=}768$, and inflate the reported advantage. The narrow baseline moves less, 0.67 pp at $L{=}64$ $D{=}512$. Neither rule changes any ranking in this paper. Generative decoding is also not bit-reproducible on this hardware. Re-scoring one checkpoint under an identical command moved F1 by 0.11 pp on SQuAD and 0.20 pp on HotpotQA, which bounds how finely runs can be ranked.

### 5.2 Topology vs. Width
We compare two ways to boost F1 and EM at fixed depth, starting from a Vanilla $D=512$ baseline. The first way adds skip gates while keeping $D=512$ (1,497–5,184 parameters; §3.5); the second increases width to $D=768$ (139–391 M extra parameters).

<table>
  <thead>
    <tr>
      <th rowspan="2">L</th>
      <th colspan="2">Vanilla D=512</th>
      <th colspan="3">Gated D=512</th>
      <th colspan="3">Vanilla D=768</th>
      <th colspan="2">Δ (Gated D=512 − Vanilla D=768)</th>
    </tr>
    <tr>
      <th>F1</th><th>EM</th>
      <th>F1</th><th>EM</th><th>+params</th>
      <th>F1</th><th>EM</th><th>+params</th>
      <th>F1</th><th>EM</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>32</td><td>47.44%</td><td>37.70%</td><td>58.35%</td><td>48.10%</td><td>+1,497</td><td>49.87%</td><td>40.10%</td><td>+139 M</td><td>+8.48</td><td>+8.00</td></tr>
    <tr><td>64</td><td>52.17%</td><td>41.90%</td><td>60.34%</td><td>50.70%</td><td>+2,873</td><td>55.81%</td><td>45.20%</td><td>+265 M</td><td>+4.53</td><td>+5.50</td></tr>
    <tr><td>96</td><td>51.06%</td><td>40.80%</td><td>62.93%</td><td>53.00%</td><td>+5,184</td><td>52.58%</td><td>42.30%</td><td>+391 M</td><td>+10.35</td><td>+10.70</td></tr>
  </tbody>
</table>

*All runs: 15k WikiText-103 pre-train, 15k SQuAD 1.1 fine-tune, evaluated on 1,000 seed-42-shuffled validation examples. Both "+params" columns are relative to the Vanilla $D{=}512$ baseline. The $\Delta$ columns are Gated $D{=}512$ minus Vanilla $D{=}768$.*

**Skip gates deliver more F1 than the 50% width increase, at every depth.** Skip gates yield +10.91 / +8.17 / +11.87 pp F1 at $L \in \{32, 64, 96\}$, adding 1,497 / 2,873 / 5,184 parameters to Vanilla $D{=}512$. Increasing the width by 50% to $D{=}768$ only yields +2.43 / +3.64 / +1.52 pp F1 at the same depths, at a cost of 139 / 265 / 391 million additional parameters. With five orders of magnitude fewer added parameters, Gated $D{=}512$ exceeds vanilla $D{=}768$ directly at every depth, by +4.53 to +10.35 pp F1, with the largest advantage at $L=96$. Over five seeds at $L{=}64$ the gap is $+8.1 \pm 3.3$ pp F1 and positive on every seed (§5.7).

### 5.3 Depth scaling
We train vanilla and gated models at $L \in \{32, 64, 96\}$ with $D=512$ fixed, under the same 15k-step WikiText-103 pre-train and 15k-step SQuAD 1.1 fine-tune, so the only difference at each depth is the routing. The $D=512$ bars of Figure 1 plot the F1 columns.

| $L$ | Vanilla F1 | Gated F1 | $\Delta$ F1 | Vanilla EM | Gated EM | $\Delta$ EM | Vanilla Val Loss | Gated Val Loss | $\Delta$ Loss |
|--:|----------:|---------:|------------:|-----------:|---------:|------------:|-----------------:|---------------:|-------------:|
| 32 | 47.44% | 58.35% | +10.91 | 37.70% | 48.10% | +10.40 | 2.8378 | 2.5309 | −0.307 |
| 64 | 52.17% | 60.34% |  +8.17 | 41.90% | 50.70% |  +8.80 | 2.7731 | 2.4333 | −0.340 |
| 96 | 51.06% | 62.93% | +11.87 | 40.80% | 53.00% | +12.20 | 2.7371 | 2.3678 | −0.369 |

*F1 and EM on 1,000 seed-42-shuffled validation examples. Val loss (answer tokens only) from the same final-checkpoint evaluation (§5.1).*

**Skip gates gain 8 to 12 pp F1 at every depth.** The gap is +10.91 / +8.17 / +11.87 pp at $L \in \{32, 64, 96\}$, and the answer-token loss gap is −0.31 / −0.34 / −0.37 nats. With one run per depth and a seed-to-seed spread of 3 pp (§5.7), the differences between depths are within training noise. The three depths establish that the gap is present at every one of them, not how it trends. §6.4 reports the same depth transition on TriviaQA and HotpotQA.

### 5.4 Pre-training
For completeness, WikiText-103 pre-training val loss for every configuration
trained at this budget. The gated model improves it at every depth, and the
improvement grows with depth, but the magnitudes are modest beside the
downstream gaps the rest of the paper reports.

| $L$ | Vanilla $D{=}512$ | Gated $D{=}512$ | $\Delta$ | Vanilla $D{=}768$ |
|--:|--:|--:|--:|--:|
| 32 | 3.7903 | 3.6916 | −0.099 | 3.6892 |
| 64 | 3.7931 | 3.6709 | −0.122 | 3.6386 |
| 96 | 3.7879 | 3.6054 | −0.183 | 3.7813 |

*Val loss on WikiText-103 raw-v1, 25,600 tokens evaluated per run. 15,000 steps,
context 512. We did not train a gated $D{=}768$ model.*

The last column is the same dissociation from a second angle. On pre-training loss
the wider baseline leads gated $D{=}512$ at $L{=}32$ and $L{=}64$ and only falls
behind at $L{=}96$, yet on SQuAD F1 the gated model beats it at every depth, by
+4.53 to +10.35 pp (§5.2). A reader ranking these architectures by pre-training
loss at $L{=}64$ would pick the wrong one.

Why fine-tuning benefits so much more than pre-training is open. The dilution
framing of §2 offers one interpretation, that extractive QA may lean on early-layer
features the residual stream dilutes most, but sample-efficiency and
optimization effects are equally plausible; we leave the decomposition to future
work.

### 5.5 Ablations
#### 5.5.1 Learnable residual without gates

The gated configuration combines two interventions: the skip-gate DAG of §3.1 and
the per-layer learnable residual scalar $\alpha_j$ of §3.2. As §4 notes, $\alpha_j$
is not novel: it is essentially a Highway-style throttle (Srivastava et al., 2015)
on the sequential channel. Could the throttle alone account for the gain, making the
gates unnecessary?

We remove the skip connections and keep $\alpha_j$ learnable under the same
learning-rate multiplier, initialised at 1.0 (identity at init, free to move).

| Configuration | Skip gates | Learnable $\alpha_j$ | Pre-train loss | $\Delta$ loss | SQuAD F1 | $\Delta$ F1 |
|---|:--:|:--:|---:|---:|---:|---:|
| Vanilla $D{=}512$ | no | no | 3.7931 | — | 52.17% | — |
| Residual only | no | yes | 3.7975 | +0.004 | 50.87% | −1.30 |
| Gated $D{=}512$ | yes | yes | **3.6709** | **−0.122** | **60.34%** | **+8.17** |

*$L{=}64$, $D{=}512$, final checkpoint (§5.1). F1 on 1,000 seed-42-shuffled SQuAD
1.1 validation examples; standard error $\approx 1.5$ pp.*

No. The throttle contributes nothing on its own. Without gates, F1 is 1.30 pp below
vanilla, a difference within noise (0.87 standard errors) and in any case not a gain,
and pre-training loss is unchanged. The $+8.17$ pp of F1 and the $-0.122$ nats of pre-training loss are
attributable to the routing.

#### 5.5.2 No-residual mode

§6.1 shows that in a trained gated model the carry closes across two-thirds of the depth,
and that without gates it stays open at every layer: once the gates exist, most of the
carry's work moves to them. Is the sequential residual still needed at all, then? We removed it entirely, no carry and
no $\alpha_j$, so that each layer's input, and the output head's, is the gated sum
of earlier innovations:

$$x_j = \sum_{k \in \mathcal{S}(j)} g_{k \to j} \cdot \text{Innovation}_k$$

| | Pre-train loss | SQuAD F1 | EM | Answer-token loss |
|---|---:|---:|---:|---:|
| Vanilla | 3.7931 | 52.17% | 41.90% | 2.7731 |
| No residual | 3.6557 | 59.44% | 49.30% | 2.4677 |
| Gated (learned $\alpha$) | 3.6709 | **60.34%** | **50.70%** | **2.4333** |

*$L{=}64$, $D{=}512$, the same configuration §5.2 and §5.3 report.*

Against the gated model the difference is small: 0.015 nats better on pre-training
loss, within noise on the answer-token loss, and 0.90 pp of F1 (0.6 standard errors at
$n{=}1000$) behind. Both results point the same way: once the gates exist, the carry does
little, and removing it costs little. That argues for dropping the sequential residual
as a simplification. We have tested it at one depth, one width and one seed, so we
leave that step to future work and keep the standard residual stream as the baseline
this paper compares against.

#### 5.5.3 Scalar vs. vector gates

A scalar gate passes one number per edge. A vector gate passes one per dimension,
turning the gate budget from $\mathcal{O}(L \cdot R)$ into
$\mathcal{O}(L \cdot R \cdot D)$. At $L{=}64$, $D{=}512$, the routing grows from
2,873 added parameters (§3.5) to 915,008. Does the richer parameterization yield higher quality?

| | Pre-train loss | SQuAD F1 | EM | Answer-token loss | ms/step |
|---|---:|---:|---:|---:|---:|
| Vanilla | 3.7931 | 52.17% | 41.90% | 2.7731 | — |
| Vector gates | 3.7126 | 55.87% | 46.30% | 2.5246 | 1,180 |
| Scalar gates | **3.6709** | **60.34%** | **50.70%** | **2.4333** | **498** |

*$L{=}64$, $D{=}512$. Step time from each run's own profiler, averaged over the
steady state.*

It does not. Vector gates keep 45% of the scalar model's gain over vanilla, cost
319 times the gate parameters, and train 2.4 times slower. Scalar gates are the
clear winner, and we keep them as the default.

Part of the speed gap is implementation rather than architecture: the fused kernel of §7
handles scalar gates only, so the vector run falls back to one launch per source. Given the
shortfall in quality, we did not extend it.

#### 5.5.4 Skip pattern
The contiguous pattern adopted in §3.3 ($R = \lfloor 2L/3 \rfloor$)
is one choice among many. We compare five patterns at $L{=}64$,
$D{=}512$, the configuration §5.2 and §5.3 report, and carry each through SQuAD
1.1 fine-tuning, so that the pattern choice is measured on the metric the paper
reports rather than on pre-training loss alone:

- **Contiguous-42 (the default adopted in §3.3):** all distances in $\{2..42\}$,
  the reach $R = \lfloor 2L/3 \rfloor$.
- **Contiguous-21:** all distances in $\{2..21\}$, half the default reach.
- **Custom (data-mined):** the 16 highest-magnitude gate distances in the
  trained Contiguous-42 model, $\{2{-}10, 13, 15{-}19, 36\}$.
- **Hybrid (hand-designed):** dense short range plus log-spaced long range,
  $\{2{-}8\} \cup \{12, 18, 27, 40\}$.
- **Contiguous-63:** all distances in $\{2..63\}$, every predecessor, the longest
  reach the depth admits.

| Pattern | Gates | % of default | Pre-train loss | SQuAD F1 | $\Delta$ F1 | F1 gain kept | per 100 gates |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 0 | — | 3.7931 | 52.17% | — | — | — |
| Hybrid (hand-designed) | 572 | 33.2% | 3.6946 | 55.51% | +3.34 | 40.9% | 7.15 |
| Custom (data-mined) | 836 | 48.5% | 3.6950 | 57.70% | +5.53 | 67.7% | 8.10 |
| Contiguous-21 | 1,050 | 61.0% | 3.6879 | 57.94% | +5.77 | 70.6% | 6.72 |
| Contiguous-42 (default) | 1,722 | 100% | 3.6709 | 60.34% | +8.17 | 100% | 5.81 |
| Contiguous-63 (every predecessor) | 1,953 | 113.4% | 3.6523 | 60.92% | +8.75 | 107.1% | 5.48 |

*Skip patterns compared at $L{=}64$, $D{=}512$, each carried through the
WikiText-103 15k pre-train and SQuAD 1.1 15k fine-tune; F1 on 1,000
seed-42-shuffled validation examples, standard error $\approx 1.5$ pp. Gates counts
the pattern's layer-to-layer skip gates. The Vanilla and default rows are the §5.3
numbers.*

**The sparse patterns cut too much quality, and reach saturates at $\lfloor 2L/3 \rfloor$.**
No sparse pattern recovers more than 71% of the F1 gain of Contiguous-42, the default.
Extending the default to every predecessor adds 231 gates, 13% more, for $+0.58$ pp F1,
under half a standard error. On the metric this paper reports the default is the best of
the six, and we adopt it. Pre-training loss would not have found this: the three sparse
patterns land within $0.025$ nats of the default, and Contiguous-63 improves the loss by
$0.019$ nats while adding no F1, which is why the comparison is run through fine-tuning.

That is the extent of what we have tested: one depth, one width, one seed, and one
task. The pattern comparison has not been run on TriviaQA or HotpotQA. We do not rank
the sparse patterns against each other; their F1 gaps are within a standard error, and
the top two swap under the val-min scoring rule. Nor do we claim the search is
exhausted: a sparser pattern trains faster, and whether one exists that recovers the
default's quality at a fraction of its gates is open. We did not pursue it, because
what the pattern buys is coverage, and coverage is what these results reward.

#### 5.5.5 Embedding source
In the DAG of §3.1 the embedding is logically the first source. Without a gated route to
it, a model amplifies the embedding at layer 1 to keep token identity alive: the no-gate
control of §6.1 reaches $\alpha_1 = 18$, and gated models trained without the embedding route reach
45 to 55 (below). For that reason we treat the embedding like an innovation and expose it
as a source to every layer from the second. Here we measure what the source is worth by
training the gated model at all three depths without it: the
same recipe, innovation skip gates and residual-stream gates only.

| | Pre-train loss | SQuAD 1.1 F1 | TriviaQA rc F1 | HotpotQA F1 |
|---|---:|---:|---:|---:|
| $L{=}32$, with / without | 3.6916 / 3.7416 | **58.35** / 52.79 | — | — |
| $L{=}64$, with / without | 3.6709 / 3.6536 | 60.34 / 60.41 | 48.75 / 49.89 | 64.58 / 63.73 |
| $L{=}96$, with / without | **3.6054** / 3.6767 | 62.93 / 62.64 | 52.14 / 50.82 | — |

*Pre-training loss and fine-tuned F1 with (default) and without the embedding source.
$D{=}512$, final checkpoint, one seed per cell; standard error $\approx 1.5$ pp (SQuAD,
HotpotQA), $1.2$ pp (TriviaQA).*

The embedding route is depth-dependent. At $L{=}32$ it is load-bearing: without it the model
loses 0.050 nats and 5.56 pp of F1 (3.7 SE), half of its gain over the vanilla
baseline (47.44). At $L{=}96$ it carries pre-training (0.071 nats, the largest of
the three depths) but no fine-tuned quality we can resolve. At $L{=}64$ it carries
nothing on three tasks, and the trunk is marginally better without it.

What the models do without the embedding route explains the pattern. Deprived of
it, they amplify the embedding at the first layer, as the no-gate control of §6.1
does: the first layer's residual scalar $\alpha_1$ reaches $45$, $50$ and $55$ at
$L \in \{32, 64, 96\}$, against $2.7$, $0.8$ and $0.7$ when the route is present. The embedding is
amplified into the first layers' innovations and routed from there, a proxy the
deeper gates treat like any other source. At 64 and 96 layers the proxy is good
enough for the tasks; at 32 it is not: the innovation skip gates open a third less
in total (4.2 against 6.1 per layer) and quality falls. A deeper model has more
innovations to reconstruct token identity from; the shallow one needs the original.
We keep the embedding route at every depth: it costs one scalar per layer, and the model
without it is worse wherever the difference resolves.

The embedding route is not part of the skip pattern: every layer from the second reads the
embedding, however deep (§3.3). Limiting it to the pattern's reach like the other
sources (41 embedding skip gates at $L{=}64$ instead of
63) improves pre-training loss by 0.033 nats and costs 2.15 pp F1 on SQuAD (1.4 SE).
The other two tasks are within noise. The two
trunks are different solutions of similar quality: the canonical unlimited trunk re-opens
its embedding skip gates and its residual at layers 43–50, visible in Figure 3(b), and the
limited one compensates earlier. The unlimited reach permits that re-opening but does not guarantee it. Of the three
unlimited trunks whose checkpoints we hold (§5.7's seeds 1337, 4 and 2), one re-opens at
those layers in full, one partially and one not at all, and their F1 orders the same way (60.34,
57.31, 53.55). We keep the unlimited form.

### 5.6 Cost decomposition
Parameter savings matter only if they lower real cost, not just parameter count. They do so most clearly at deployment, the regime that matters for a model trained once and served many times, so we lead with inference. All timings are at $L{=}64$, batch 64, context 512, compile mode, on an NVIDIA RTX PRO 6000 Blackwell GPU (188 SMs, 96 GB GDDR7); see the [repository](https://github.com/christianfo/skip-gate-transformer) for setup.

**Inference.** Gated $D{=}512$ matches vanilla $D{=}768$ on SQuAD F1 (§5.2) with 54% fewer parameters (227.8 M against 492.6 M) and about half the weight memory (0.46 against 0.99 GB in bf16), and it also serves faster:

| Config | Params | Fwd ms/pass | it/sec | tok/s |
|--------|-------:|------------:|-------:|------:|
| Vanilla $D{=}512$ | 227.7 M | 80.8 | 12.38 | 405.7k |
| Gated $D{=}512$ | 227.8 M | 133.0 | 7.52 | 246.3k |
| Gated $D{=}512$ (fp8) | 227.8 M | 111.9 | 8.93 | 292.7k |
| Vanilla $D{=}768$ | 492.6 M | 149.7 | 6.68 | 218.9k |

*$L{=}64$, batch 64, context 512, compile mode; forward only (eval, no gradient). fp8 innovation storage is the inference default (below).*

The parameter saving is the advantage that does not depend on batch size: half the weights means half the weight-loading bandwidth and a fit on smaller accelerators. The gated model also caches its per-layer innovations, an activation cost that grows with batch, so its advantage in total footprint is largest at the small batches of latency-sensitive serving.

Latency is the second advantage, and fp8 innovation storage is the lever. The gated forward reads up to $R$ cached innovations per layer and is bound by memory bandwidth, so storing them in fp8 (e4m3) halves the read volume, for a 15 to 18% faster forward at serving batches ($B \geq 8$). That takes gated $D{=}512$ from 1.13× to 1.34× faster than the iso-quality $D{=}768$. The cast is quality-neutral (SQuAD 1.1 at $n{=}1000$: EM 50.6 against 50.4, F1 60.57 against 60.52) and is applied automatically at inference, not in training. We do not benchmark autoregressive decoding. The skip aggregation routes across layers within a position, so it needs no cache of its own beyond the standard KV cache, but its cost at single-token steps, which are bound by launch overhead rather than bandwidth, is unmeasured.

**Training.** Training pays a per-step overhead that inference avoids: the gated model's backward pass is 2.43× its forward against 1.91× for vanilla, and the full step takes 627 ms against 379 ms. The cost is the accumulation of innovation gradients, which is bandwidth-bound and paid once per skip edge; Appendix A gives the profile. At fixed quality the comparison still favours routing: gated $D{=}512$ trains 8% faster per step than vanilla $D{=}768$ (627 against 680 ms), because the $\mathcal{O}(D^2)$ cost of the extra width exceeds the skip overhead, which the layer-fused kernel (§7) keeps tractable.

### 5.7 Seed variance
The tables of §5.2 through §5.6 report one training run per cell. To measure how much a single run can move, we trained the $L{=}64$ $D{=}512$ pair four
more times with different seeds, which set both the initialisation and the data order,
through the same pre-training and fine-tuning.

| seed | Vanilla F1 | Gated F1 | $\Delta$ F1 |
|---|---:|---:|---:|
| 1337 (every other table) | 52.17 | 60.34 | +8.17 |
| 2 | 48.28 | 53.55 | +5.27 |
| 3 | 50.51 | 61.12 | +10.61 |
| 4 | 52.81 | 57.31 | +4.50 |
| 5 | 48.42 | 60.38 | +11.96 |
| mean $\pm$ sd | $50.44 \pm 2.08$ | $58.54 \pm 3.15$ | $+8.10 \pm 3.25$ |

Over five seeds the gap is $+8.1 \pm 3.3$ pp F1 and positive on every seed. The paired mean is 5.6 standard errors from zero, and the seed we report elsewhere
sits near the middle on every column. The spread is the more important number:
3.2 pp of gated F1 from seed to seed, twice the evaluation standard error of 1.5 pp
at $n{=}1{,}000$. Training noise dominates evaluation noise at this scale, so a
difference of less than about 5 pp between two single runs is within noise, and we
read every such difference in this paper that way.

## 6. Analysis
This section looks inside the trained models. Three themes:
(i) the gated model learns to suppress its residual stream through most of
its depth, relying instead on skip-gate routing; (ii) the learned routing is
set in pre-training and does not change with the task; (iii) the gain holds across
tasks, depths and pre-training corpora, within a budget well short of
compute-optimal.

### 6.1 Where the residual survives
Each layer's residual carry is scaled by a learnable scalar
$\alpha_j = \mathrm{softplus}(\rho_j)$, initialised at 0.5 (§3.2). If the gated paths can
substitute for the residual, a trained model is free to close it. This section asks whether
it does, where, and whether closing is a choice or an artefact of the parameterization, since
a softplus scalar that drifts toward zero loses its gradient and cannot come back.

Two different things open and close in a gated model. The skip gates $g_{k \to j}$ open or
close the edges between layers; §6.2 reads them. This section is about the carries: we say
the carry into layer $j$ is open when $\alpha_j$ is near its initial value or above, and
closed when it is near zero.

**Two-thirds of the carries close, and only when gates are present.** The canonical gated
model at $L{=}64$ ends pre-training with a median $\alpha_j$ of 0.014; the carry is below 0.1
at 43 of its 64 layers and below 0.01 at 30. The control, the same model with $\alpha_j$ and no
skip gates (§5.5.1, $\alpha$ init 1.0), keeps every carry open: median 0.968, none below 0.1.
Same parameter, same learning-rate multiplier, opposite outcome. The fraction of carries that
close does not grow with depth: 66%, 67% and 61% at $L \in \{32, 64, 96\}$.

| Run ($D{=}512$) | median $\alpha_j$ | layers $< 0.1$ | layers $< 0.01$ | max (layer) | last three layers |
|---|---:|---:|---:|---:|---|
| Gated, $L{=}32$ | 0.038 | 21/32 (66%) | 13/32 | 2.73 (L1) | 0.000, 0.167, 1.332 |
| Gated, $L{=}64$ | 0.014 | 43/64 (67%) | 30/64 | 1.53 (L64) | 0.063, 0.504, 1.535 |
| Gated, $L{=}96$ | 0.021 | 59/96 (61%) | 45/96 | 4.26 (L66) | 1.177, 1.051, 1.393 |
| No gates (control) | 0.968 | 0/64 | 0/64 | 18.05 (L1) | 1.341, 1.510, 1.655 |

*Residual carry $\alpha_j$ at the final step of WikiText-103 pre-training. Layers 1-indexed.*

**Closing is a choice, not a trap.** Seven of the gated $L{=}64$ model's 64 carries finish
*above* their 0.5 initialisation and three above 1.0; $\alpha_{64}$ reaches 1.535. A saturating
softplus can only fall, so rises of this size mean the optimizer is steering $\alpha$, not
losing it.

![Figure 3](figures/figure_alpha_profiles.png)

*Figure 3: **The residual carry $\alpha_j$ by layer.** Gated $D{=}512$ trunks at
$L \in \{32, 64, 96\}$ and, in panel (b), the $L{=}64$ no-gate control of §5.5.1, at the
final pre-training step. Log axis; values below 0.001 are drawn at 0.001. Dashed lines
mark the initial values, 0.5 for the gated runs and 1.0 for the control.*

**Where it survives.** Figure 3 plots $\alpha_j$ by layer at the three depths, with the
control beside the $L{=}64$ trunk. The shape is the same at every depth: the carry passes
through the first layers, is erased over long runs of the middle, re-opens for a few layers
at a time, and passes again over the last layers into the output head. The control keeps the
carry open at every layer. It also amplifies the embedding at its first layer,
$\alpha_1 = 18.05$, the only way left to keep token identity alive across 64 additive
updates, where the gated model's $\alpha_1$ is 0.84 (§5.5.5). A vanilla transformer has no
such scalar: its carry is fixed at 1, so the stream can never be scaled up against the
innovations added to it. Given that one degree of freedom, the control uses it at once to
push the input forward, which is the dilution of §2 seen from inside a trained model. Given
a route instead, the gated model leaves the carry alone.

**Fine-tuning keeps the profile.** After SQuAD 1.1, TriviaQA rc and HotpotQA fine-tuning from
the same trunk, the median $\alpha_j$ is 0.0131, 0.0141 and 0.0136 against the trunk's 0.0142, and the
carry is below 0.1 at 43, 44 and 43 layers against 43. Through the closed middle (layers
13–60) no task moves any $\alpha_j$ by more than 0.1. What movement there is sits in the
layers whose carry the trunk left open (§6.3).

**Reading.** The gated model keeps its residual carry open at about a third of its layers,
concentrated at the input and the output, and that allocation is stable across depth and
across tasks. §5.5.2
measures what removing even that third costs. The pattern is the training-time counterpart of
the layer-redundancy results obtained by pruning trained models (Gromov et al., 2024).

### 6.2 Gate distribution: differentiated, not uniform

If every gate ended training near its initial value, the mechanism would be a residual
with one extra scalar per edge. The trained gates are not like that. Figure 4 shows the
1,785 skip gates of the $L{=}64$ $D{=}512$ trunk at its final step, read from the
checkpoint.

![Figure 4](figures/figure_gates_L64.png)

*Figure 4: **The trained gates of the $L{=}64$ $D{=}512$ trunk.** (a) The 1,722
innovation skip gates by softplus value, on a log axis; the dashed line is the initial
value 0.5. (b) Three profiles over the target layer: the summed innovation-gate mass
entering the layer, the embedding skip gate, and the residual scalar $\alpha_j$ (log
axis; values below 0.001 are drawn at 0.001). Dashed lines mark the initial value 0.5,
or for the mass the value at initialization, 0.5 per source.*

The innovation gates span $9 \times 10^{-7}$ to 4.2, and the distribution has two
parts: a cluster of gates driven to between $10^{-6}$ and $10^{-3}$, effectively off,
and a body between 0.05 and 1. Their median is 0.22, under half the initial value; 30%
sit below 0.1 and 54% below 0.25, while 9% exceed 1 and 3% exceed 1.5, three times
where they started. The embedding gates are wider still: 19% exceed 1.5, and the
largest gate in the model, 6.5, is one of them. In raw (pre-softplus) units the 1,785
gates span $[-13.9, +6.5]$ with a standard deviation of 3.0 around a mean of $-2.0$.

Along the depth the trunk has distinct regions. Layers 3 to 6 read virtually only the
embedding, with embedding gates of 4.3 to 6.5 and innovation gates closed. From layer 7 the
innovation gates open as the embedding gate falls below its initial value. Layers 28 to 39
are the quietest, innovation gates at 0.11 to 0.20 per source and the carry closed: the two
mechanisms are quiet together rather than one compensating for the other. At layers 43 to
50 the trunk re-anchors: the innovation mass peaks at 35, the embedding gate reopens to 3.1
and the carry reopens briefly, as Figure 3(b) shows. The last layers carry a mass of 11 to 25
with the embedding gate closed, and the carry reopens at the final two. The re-anchoring zone
belongs to this trained instance rather than to the architecture: other seeds of the same
configuration show it fully, partly or not at all (§5.5.5).

The gated model has therefore learned a selectively routed topology: some connections
carry substantial signal and others are off, and which ones varies with depth.

### 6.3 Routing inheritance and task-invariance

Does fine-tuning reshape the routing or inherit it? We compare the gates of the three
fine-tuned $L{=}64$ $D{=}512$ models with those of the trunk they started from, all at
their final step.

| | Trunk | After SQuAD | After TriviaQA | After HotpotQA |
|---|---:|---:|---:|---:|
| Gate raw mean | −2.05 | −2.09 | −2.06 | −2.08 |
| Gate raw std | 3.00 | 3.01 | 3.01 | 3.01 |
| Gate raw range | [−13.93, +6.49] | [−13.94, +6.38] | [−13.92, +6.05] | [−13.94, +6.40] |
| Mean $\lvert\Delta\rvert$ from trunk | | 0.109 | 0.099 | 0.088 |
| Median $\lvert\Delta\rvert$ from trunk | | 0.077 | 0.069 | 0.063 |
| Largest $\lvert\Delta\rvert$ | | 0.81 | 0.78 | 0.76 |
| Gates moved by more than 0.05 | | 64% | 61% | 58% |
| Residual scalar mean $\lvert\Delta\rvert$ | | 0.159 | 0.158 | 0.134 |

*All 1,785 skip gates and 64 residual scalars of the $L{=}64$ $D{=}512$ model, raw
(pre-softplus) values at step 15,000. Each fine-tune is compared with the WikiText-103
trunk it started from.*

Fine-tuning moves the gates a little and the distribution not at all. The mean
absolute change is 0.09 to 0.11 raw units against a range of 20, the largest single
change is 0.8, and the three fine-tuned distributions agree with the trunk's to the
second decimal in mean and standard deviation. Most gates do move by more than 0.05,
so fine-tuning does not leave the routing untouched, but the motion is small and the
same on all three tasks: the spread between tasks (0.088 to 0.109) is smaller than any
task's distance from zero. Whether that motion is adaptation or optimizer noise we
cannot tell from three runs.

The routing is therefore set in pre-training and inherited. The residual carries
behave the same way (§6.1): the closed middle does not move, and what motion there
is sits in the layers whose carry the trunk left open. The gate learning-rate multiplier result of
§3.4 agrees, since fine-tuning with the gates at the same learning rate as the rest of the model leaves F1
unchanged, as it would if the gates were already where they will stay. That three
structurally different tasks keep the same topology makes it a property of the
architecture and the trunk rather than of the task.

### 6.4 Cross-task and cross-corpus validation

SQuAD 1.1 is one task. To test whether the gain is specific to it, we fine-tune the
same WikiText-103 trunks on two others: TriviaQA rc, open-domain factual questions
with distant supervision, scored against an alias list, and HotpotQA distractor,
multi-hop questions over ten paragraphs of which two are relevant. The protocol is
that of §5.1. We ask the two questions of §5.2 and §5.3 again: does the gated model
beat its own baseline at both depths, and does it beat the 50% wider one?

| Task | $L$ | Vanilla $D{=}512$ | Gated $D{=}512$ | Vanilla $D{=}768$ | Gated − vanilla | Gated − $D{=}768$ |
|---|--:|--:|--:|--:|--:|--:|
| SQuAD 1.1 | 64 | 52.17 | 60.34 | 55.81 | +8.17 | +4.53 |
| | 96 | 51.06 | 62.93 | 52.58 | +11.87 | +10.35 |
| TriviaQA rc | 64 | 45.58 | 48.75 | 37.52 | +3.17 | +11.23 |
| | 96 | 38.10 | 52.14 | 49.15 | +14.04 | +2.99 |
| HotpotQA distractor | 64 | 59.84 | 64.58 | 62.11 | +4.74 | +2.47 |
| | 96 | 60.20 | 65.21 | 59.93 | +5.01 | +5.28 |

*F1 at the final checkpoint, one run per cell. SQuAD and HotpotQA on 1,000
seed-42-shuffled validation examples (standard error about 1.5 pp); TriviaQA on the
1,629 of 3,000 whose answer appears in the truncated context (about 1.2 pp). The SQuAD
rows repeat §5.2.*

![Figure 5](figures/figure_triviaqa_topology_vs_width.png)

*Figure 5: **TriviaQA rc F1 at $L \in \{64, 96\}$.** Vanilla $D{=}512$ (grey), Gated
$D{=}512$ (blue, ours), Vanilla $D{=}768$ (orange). The gated model leads at both depths.
Its margin over its own baseline grows from +3.17 to +14.04 pp as vanilla $D{=}512$
falls; vanilla $D{=}768$ moves the other way over the same depths.*

![Figure 6](figures/figure_hotpotqa_topology_vs_width.png)

*Figure 6: **HotpotQA distractor F1 at $L \in \{64, 96\}$.** Same layout as Figure 5. The
gated model leads at both depths by about 5 pp, and no score changes with depth beyond noise.*

**The gated advantage holds on both tasks at both depths.** Over vanilla $D{=}512$ it is
+3.17 and +14.04 pp on TriviaQA and +4.74 and +5.01 pp on HotpotQA; the smallest of the
four is 2.6 standard errors. Over the wider baseline, gated $D{=}512$ leads at every
point: by +11.23 and +2.99 pp on TriviaQA and by +2.47 and +5.28 pp on HotpotQA, where
the first HotpotQA margin is 1.7 standard errors and the other three are 2.5 or more.
With SQuAD, that is six comparisons against the same-width baseline and six against the
wider one, and the gated model wins all twelve.

**Depth.** The extra 32 layers do little for the vanilla models. Four of their six changes
from $L{=}64$ to $L{=}96$ are within noise (−3.23 to +0.36 pp), TriviaQA $D{=}512$ loses
7.48 pp, and the one gain, vanilla $D{=}768$ on TriviaQA at +11.63 pp, starts from the lowest
score in the table. The gated $D{=}512$ model gains on every task (+2.59, +3.39 and +0.63 pp
on SQuAD, TriviaQA and HotpotQA), modestly and partly within noise, and it leads vanilla
$D{=}768$ at both depths on all three tasks. The gap over the same-width baseline is
therefore at least as large at $L{=}96$ as at $L{=}64$ everywhere; it widens clearly on
TriviaQA alone, where answer-token loss moves with F1 (vanilla 3.12 → 3.48 nats, gated
3.03 → 2.97).

**The gain does not depend on the pre-training corpus.** We repeated the $L{=}64$
$D{=}512$ pair on OpenWebText, taking the first 500 MB of the corpus so that the token
budget matches WikiText-103, with the same recipe and the same fine-tunes. The
pre-training gap is $-0.099$ nats against $-0.122$ on WikiText-103. On SQuAD,
OpenWebText pre-training lifts both models by 3 to 4 pp (vanilla 52.17 → 55.18, gated
60.34 → 64.14) and leaves the gap where it was, $+8.96$ against $+8.17$ pp. On TriviaQA
the gated model reaches 49.93 F1 from OpenWebText and 48.75 from WikiText-103, while
the vanilla model falls from 45.58 to 33.19; the gated advantage grows from $+3.2$ to
$+16.7$ pp. TriviaQA's evidence passages are Wikipedia and web pages, so a vanilla model
pre-trained on Wikipedia text inherits factual coverage that OpenWebText does not
give it, and it loses 12 pp without that help. The gated model scores the same from
either corpus: the routing preserves what extraction needs from the passage itself,
and the gain does not depend on where the trunk was pre-trained. This is one
seed per cell, so the size of the TriviaQA gap is indicative; its direction is not in
doubt.

### 6.5 Scale and the limits of the present regime

The model studied most here ($L{=}64$, $D{=}512$) has about 228 M parameters and sees
about $4.9 \times 10^8$ tokens in pre-training, roughly 10% of the Chinchilla-optimal
budget of 20 tokens per parameter. The budget is set by the compute available to this
study, a single Colab GPU per run. Every configuration receives the same budget, so the
comparisons are controlled, but none is compute-optimal. Whether the gated advantage
persists, widens or closes at compute-optimal scale is open. The evidence we have points
toward persistence without settling it: the gated model gains modestly from depth on all
three tasks and the vanilla models do not (§6.4), which is what one would expect if
routing lets a model use capacity that the residual stream alone cannot.

In short, we do not test at compute-optimal scale. Within the regime studied here, the
gain holds across three depths, two pre-training corpora and three tasks, and at every
depth against a 50% wider baseline. Extending the study to compute-optimal budgets and
larger pre-training corpora is left to future work.

---

## 7. Implementation

Code, run configurations and the evaluation protocol are at https://github.com/christianfo/skip-gate-transformer; its `README.md` covers setup and the commands behind every table. The skip aggregation runs as a `torch.library` custom op whose forward and backward are Triton kernels, so both are opaque to `torch.compile`. The forward issues one launch per layer that iterates over that layer's sources through an array of source pointers, so the launch count grows with $L$ rather than with the number of edges. The kernels operate on the flattened token pool of shape $(B \cdot T, C)$ and return $(B, T, C)$, so that autograd hands back a gradient of matching shape. At inference the cached innovations are stored in fp8 (e4m3) and read by the same kernel (§5.6). Without a GPU the model falls back to a PyTorch loop over sources, exact but slow, which the CPU tests use. Gate values and residual scalars are logged to TensorBoard per edge, and the figures in this paper are rendered from `docs/eval_results.md` and from the checkpoints by the scripts in `docs/figures/` and `tools/`.

## Appendix A. Training cost profile
The training-step measurements behind §5.6: $L{=}64$, batch 64, context 512, compile mode, on the same GPU, every row a full compiled training step averaged over 200 profiled steps.

| Config | Extra params | it/sec | ms/step | Fwd ms | Bwd ms | Bwd/Fwd |
|--------|-------------:|-------:|--------:|-------:|-------:|--------:|
| Vanilla $D{=}512$ | — | ~2.64 | ~379 | ~94 | ~180 | 1.91× |
| Gated $D{=}512$ | +2,873 | ~1.60 | ~627 | ~139 | ~338 | 2.43× |
| Vanilla $D{=}768$ | +265 M | ~1.47 | ~680 | ~262 | ~309 | 1.18× |

*Extra params relative to Vanilla $D{=}512$; all timings averaged over 200 profiled steps. `ms/step` is the complete training step: data loading and the optimizer account for the balance beyond Fwd + Bwd.*

The overhead sits in the backward pass: gated Bwd/Fwd is 2.43× against vanilla's 1.91×. Three profiled configurations locate it within the backward, all full compiled training steps under identical settings:

| Config | Bwd | Isolates |
|---|---:|---|
| Vanilla | ~180 ms | transformer base (attn + MLP + LN) |
| Gated, gates frozen | ~290 ms | base + innovation-gradient accumulation |
| Gated | ~338 ms | base + accumulation + gate gradient |

By difference, the ~158 ms of gated overhead is about 110 ms of innovation-gradient accumulation and about 48 ms of gate gradient. The middle row freezes the gates, so the fused-skip backward skips the gate-gradient kernel and its innovation re-read while leaving the innovation gradients bit-identical. The split is an attribution by difference rather than a direct kernel timing, though every row is a full compiled training step, not an isolated microbenchmark.

The accumulation dominates the overhead, and profiling attributes its cost to bandwidth rather than arithmetic: each cached innovation takes a full-tensor read-modify-write from every later layer that consumed it, so the cost scales with the number of skip edges. Reformulating the accumulation, as batched GEMMs or with a source-outer kernel, requires every layer's output gradient resident at once, and materializing them costs about 94 ms of backward copy bandwidth, as much as the accumulation it would replace; every reformulation we tried therefore nets out flat. We do not claim this is optimal, since each shares that materialization step and whether it can be avoided is open. 

What the measurements establish is that the accumulation is bandwidth-bound and, by construction, paid once per skip edge. Fewer edges would therefore cost less, and the one comparison we have agrees (every predecessor against the default reach: 520 against 498 ms per step for 13% more edges), but §5.5.4 shows that the sparser patterns give up more quality than the saving is worth. At fixed quality, then, no lever we tried lowers the training overhead; the remaining gain lies in making dense aggregation cheaper, which is open.

---

## References
- **Bachlechner et al., 2020.** Thomas Bachlechner, Bodhisattwa Prasad Majumder, Huanru Henry Mao, Garrison W. Cottrell, Julian McAuley. *ReZero is All You Need: Fast Convergence at Large Depth.* arXiv:2003.04887.
- **Charpentier & Samuel, 2023.** Lucas Georges Gabriel Charpentier, David Samuel. *Not all layers are equally as important: Every Layer Counts BERT.* CoNLL BabyLM Challenge 2023. arXiv:2311.02265.
- **Dehghani et al., 2019.** Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser. *Universal Transformers.* ICLR 2019. arXiv:1807.03819.
- **Elhage et al., 2021.** Nelson Elhage, Neel Nanda, Catherine Olsson, Tom Henighan, Nicholas Joseph, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Nova DasSarma, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, Chris Olah. *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread. https://transformer-circuits.pub/2021/framework/index.html.
- **Elhage et al., 2022.** Nelson Elhage, Tristan Hume, Catherine Olsson, Nicholas Schiefer, Tom Henighan, Shauna Kravec, Zac Hatfield-Dodds, Robert Lasenby, Dawn Drain, Carol Chen, Roger Grosse, Sam McCandlish, Jared Kaplan, Dario Amodei, Martin Wattenberg, Chris Olah. *Toy Models of Superposition.* Transformer Circuits Thread. https://transformer-circuits.pub/2022/toy_model/index.html.
- **Elhoushi et al., 2024.** Mostafa Elhoushi, Akshat Shrivastava, Diana Liskovich, Basil Hosmer, Bram Wasti, Liangzhen Lai, Anas Mahmoud, Bilge Acun, Saurabh Agarwal, Ahmed Roman, Ahmed A. Aly, Beidi Chen, Carole-Jean Wu. *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding.* ACL 2024. arXiv:2404.16710.
- **Gromov et al., 2024.** Andrey Gromov, Kushal Tirumala, Hassan Shapourian, Paolo Glorioso, Daniel A. Roberts. *The Unreasonable Ineffectiveness of the Deeper Layers.* arXiv:2403.17887.
- **Gunasekaran et al., 2026.** Skye Gunasekaran, Téa Wright, Rui-Jie Zhu, Jason Eshraghian. *Transformers with Selective Access to Early Representations.* arXiv:2605.03953.
- **He et al., 2015.** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016. arXiv:1512.03385.
- **Heakl et al., 2026.** Ahmed Heakl, Martin Gubri, Salman Khan, Sangdoo Yun, Seong Joon Oh. *Dr.LLM: Dynamic Layer Routing in LLMs.* ICLR 2026. arXiv:2510.12773.
- **Heddes et al., 2025.** Mike Heddes, Adel Javanmard, Kyriakos Axiotis, Gang Fu, MohammadHossein Bateni, Vahab Mirrokni. *DeepCrossAttention: Supercharging Transformer Residual Connections.* ICML 2025. arXiv:2502.06785.
- **Huang et al., 2017.** Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger. *Densely Connected Convolutional Networks.* CVPR 2017. arXiv:1608.06993.
- **Kaplan et al., 2020.** Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, Dario Amodei. *Scaling Laws for Neural Language Models.* arXiv:2001.08361.
- **Kimi Team, 2026.** Kimi Team. *Attention Residuals.* Technical report. arXiv:2603.15031.
- **Kojima et al., 2026.** Takeshi Kojima, Yusuke Iwasawa, Rio Yokota, Yusuke Miyao, Jun Suzuki, Yutaka Matsuo. *Vertical Attention: Automatic Exploration of Inter-Layer Connections in Transformer-based Language Models.* Unpublished submission to ICLR 2026. https://openreview.net/forum?id=A6uabXKiXc.
- **Lawson & Aitchison, 2025.** Tim Lawson, Laurence Aitchison. *Learning to Skip the Middle Layers of Transformers.* arXiv:2506.21103.
- **Li et al., 2026.** Ziyue Li, Yang Li, Tianyi Zhou. *Skip a Layer or Loop It? Learning Program-of-Layers in LLMs.* arXiv:2606.06574.
- **Liao et al., 2026.** Feng-Ting Liao, Guan-Ting Yi, Tzu-Quan Lin, Meng-Hsi Chen, Da-shan Shiu. *Revisiting the Shape Convention of Transformer Language Models.* arXiv:2602.06471.
- **Menghani et al., 2024.** Gaurav Menghani, Ravi Kumar, Sanjiv Kumar. *LAuReL: Learned Augmented Residual Layer.* arXiv:2411.07501.
- **Merullo et al., 2024.** Jack Merullo, Carsten Eickhoff, Ellie Pavlick. *Talking Heads: Understanding Inter-Layer Communication in Transformer Language Models.* arXiv:2406.15039.
- **Pagliardini et al., 2024.** Matteo Pagliardini, Amirkeivan Mohtashami, Francois Fleuret, Martin Jaggi. *DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging.* NeurIPS 2024. arXiv:2402.02622.
- **Raposo et al., 2024.** David Raposo, Sam Ritter, Blake Richards, Timothy Lillicrap, Peter Conway Humphreys, Adam Santoro. *Mixture-of-Depths: Dynamically allocating compute in transformer-based language models.* arXiv:2404.02258.
- **Seed et al., 2025.** ByteDance Seed. *Virtual Width Networks.* arXiv:2511.11238.
- **Shazeer et al., 2017.** Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, Jeff Dean. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR 2017. arXiv:1701.06538.
- **Srivastava et al., 2015.** Rupesh Kumar Srivastava, Klaus Greff, Jürgen Schmidhuber. *Highway Networks.* arXiv:1505.00387.
- **Touvron et al., 2021.** Hugo Touvron, Matthieu Cord, Alexandre Sablayrolles, Gabriel Synnaeve, Hervé Jégou. *Going deeper with Image Transformers.* ICCV 2021. arXiv:2103.17239. (LayerScale.)
- **Wu et al., 2026.** Zhaofeng Wu, Oliver Sieberling, Shawn Tan, Rameswar Panda, Yury Polyanskiy, Yoon Kim. *Variable-Width Transformers.* arXiv:2606.18246.
- **Zhao et al., 2026.** Yang Zhao, Jiahao Lu, Bin Huang, Guhua Zhang, Jie Zhou. *Most Transformer Modifications Still Do Not Transfer at 1-3B: A 2020-2026 Update to Narang et al. (2021) with Downstream Evaluation and a Noise Floor.* arXiv:2605.20798.
- **Zhu et al., 2024.** Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, Xun Zhou. *Hyper-Connections.* arXiv:2409.19606.
- **Zhu et al., 2025.** Defa Zhu, Hongzhi Huang, Jundong Zhou, Zihao Huang, Yutao Zeng, Banggu Wu, Qiyang Min, Xun Zhou. *Frac-Connections: Fractional Extension of Hyper-Connections.* arXiv:2503.14125.

*MRLA is mentioned only in passing; it is surveyed in Kimi Team (2026), Table 5.*
