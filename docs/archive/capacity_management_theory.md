# Theoretical Foundation: Skip-Gates as Capacity Management

> [!NOTE]
> This is the theoretical/intuition companion to the paper's empirical results.
> The "+43% F1 SQuAD 2.0" number quoted in §3 below is from an early L96 D=256
> run and is superseded by current numbers in `docs/eval_results.md`. The
> conceptual argument (narrow residual streams → capacity-bound carrying →
> skip-gates as bypass) is unchanged and is the framing the paper §6 uses.

## 1. The "Cramped Highway" Problem
In a "Thin but Deep" Transformer (e.g., L96, Embedding 256), the residual stream acts as a highly constrained communication channel. In a standard dense architecture, every layer must perform two conflicting tasks:
1.  **Redundant Carrying**: Re-calculating and passing forward existing information to prevent it from vanishing or being corrupted by subsequent MLP/Attention updates.
2.  **Novel Computation**: Adding new insight or transformations.

In models with small embedding dimensions (256), **Task 1 (Carrying)** consumes the majority of the representational capacity. This leads to **Information Stagnation**, where deep layers merely act as "repeaters" to keep the question and context alive.

## 2. The "Backstage Pass" Mechanism
The **Skip-Gate Architecture** (specifically the Skip-64 variant) fundamentally changes the layer's responsibility. 

By providing a direct link from early layers (e.g., Layer 2) to deep layers (e.g., Layer 50), the intermediate layers (3-49) are **liberated** from the burden of "carrying" those facts. 
*   They no longer need to dedicate embedding dimensions to preserving the raw question text.
*   They can instead utilize all **256 dimensions** for **unique, non-redundant transformations**.

## 3. Hypothesis: Reasoning as Efficient Capacity Use
Our findings on SQuAD 2.0 (+43% F1 gain) suggest that **Reasoning is not a separate skill, but a byproduct of available capacity.**

The dense model failed not because it lacked "depth," but because its depth was wasted on redundant storage. The gated model succeeded because it moved **Storage** to the skip-connections and **Computation** to the residual stream.

### Observed Evidence
*   **Ghost Layers**: Layers that turned off their residual scales (`ResScale = 0.0000`) to operate purely on skip signals. This is the model explicitly separating "Global Facts" (Skips) from "Local Logic" (Innovation).
*   **Repetition Loops**: The dense model's tendency to repeat phrases was a "Survival Mechanism" for its cramped residual stream—a way to keep the signal active through depth.

## 4. Conclusion for Scaling
This theory suggests a **Inverse Scaling Law for Gates**:
> The narrower the embedding dimension relative to the model depth, the more critical gated skip-connections become.

For frontier-level performance on reasoning tasks using constrained hardware (like the L96 model on a single Blackwell GPU), the Skip-Gate architecture is not just an optimization—it is the **enabling technology** that allows the model to finally use its depth for logic instead of memory.
