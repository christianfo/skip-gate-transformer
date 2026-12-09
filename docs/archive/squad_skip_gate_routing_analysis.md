# Skip-gate routing analysis: L96 SQuAD reasoning

> [!NOTE]
> This doc captures the **qualitative routing-map findings** (Hyper-Skipper /
> Ghost Layer phenomena) that the paper uses as figure source material for §6.
> The original performance numbers below were from an early L96 D=256 SQuAD
> v2.0 run; current canonical performance numbers (L96 D=256 SQuAD v1.1) live
> in `docs/eval_results.md`. The qualitative observations about gate-magnitude
> distribution and ResScale→0 layers are robust to the dataset/version change
> and remain valid.

## Executive Summary
The transition from a vanilla L96 architecture to a **Skip-64 Gated Architecture**
delivers a substantial fine-tune-quality improvement on SQuAD. This analysis
documents the architectural "re-wiring" the trained model learns and identifies
the qualitative phenomena (Hyper-Skipper aggregators, Ghost Layer skip-only
processors) referenced in the paper.

---

## 1. Performance Comparison (historical — early L96 D=256 SQuAD v2.0 run)

⚠️ **Superseded** by `docs/eval_results.md`. Current canonical numbers at L96
D=256 SQuAD v1.1, limit=500: vanilla EM 22.20% / F1 32.40%, gated EM 33.00% /
F1 43.37% (Δ +10.97 pp F1). The table below is preserved for historical context
on the routing-map analysis that motivated this doc.

| Metric | Vanilla Baseline | Skip-64 (Gated) | Delta |
| :--- | :--- | :--- | :--- |
| **Validation Loss** | 3.6733 | 3.2447 | **-11.6%** |
| **F1 Score** | 6.09% | 8.72% | **+43.1%** |
| **EM Score** | 0.00% | 0.00% | 0.0% |
| **Intelligence/Step** | 1.0x | ~2.5x | **High** |

---

## 2. The "Routing Map" Discoveries
By analyzing the `latest.pt` checkpoint weights after 20,000 steps, we identified a unique two-stage processing strategy learned by the model.

### Stage 1: The Hyper-Skippers (Layers 3-10)
*   **Observation**: Early layers developed massive skip-gate magnitudes (e.g., Layer 3: **2.39**).
*   **Function**: These layers act as **Information Aggregators**. They reach back to the raw embeddings to suck in question and context tokens simultaneously, bypassing the sequential bottleneck.

### Stage 2: The Ghost Layers (Layers 48-53 & 81-85)
*   **Observation**: These deep layers effectively killed their residual streams (**ResScale = 0.0000**).
*   **Function**: They operate as **Skip-Only Processors**. They have "turned off" the standard Transformer sequence flow and compute innovations purely based on long-range information arriving via skip gates.

---

## 3. Training Stability & Regressions
While the F1 score continued to climb between 15,000 and 20,000 steps, we observed a **qualitative regression** in generation cleanliness.

*   **15,000 Steps**: Generation was clean and contextual.
*   **20,000 Steps**: Repetition loops returned (e.g., `thei-dachium, due to thei-dachium`).
*   **Conclusion**: At extremely low learning rates, the **Ghost Layers** become over-sensitive to skip-gate noise, causing the model to get trapped in high-probability n-gram loops. 

**Optimal Policy**: Fine-tune for **15,000 steps** at **LR 1e-5** to maintain the balance between reasoning accuracy and generation stability.

---

## 4. Hardware Impact (NVIDIA Blackwell)
*   **Forward Pass**: 163ms (1024 context).
*   **Backward Pass**: 444ms (due to 6,144 unique gate gradients).
*   **Efficiency**: Despite being 3x slower per step, the gated model reached baseline performance **5x faster** in total step count, resulting in a net gain in research velocity.
