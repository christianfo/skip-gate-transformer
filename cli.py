"""Single source of truth for train.py's command-line interface.

`train.py` owns the flags; this module owns their *definition*, so anything that
needs to read, validate, or predict the effect of a flag string can do so with
the real parser instead of a re-implementation. `Notebooks/colab_paper_runbook.ipynb`
uses it to turn a flag string into a run name via `run_names.run_name_from_args`,
which is what keeps a run's name and its command from ever disagreeing.

Stdlib-only by design (argparse + os), so importing it costs nothing.
"""

import argparse
import os

from run_names import DEFAULT_N_CONTEXT


def build_parser():
    p = argparse.ArgumentParser()
    # Data
    p.add_argument("--dataset", type=str, default="wikitext-103", help="tinyshakespeare, wikitext-2, wikitext-103, squad, squad1, triviaqa, github-python, or None")
    p.add_argument("--data-path", type=str, default=None, help="Path to custom UTF-8 text file")
    p.add_argument("--data-dir", type=str, default=os.environ.get("DATA_DIR", "data"), help="Folder for datasets")
    p.add_argument("--from", dest="finetune_from", type=str, default=None, help="Pre-trained model to fine-tune from (run name or path)")
    p.add_argument("--checkpoint", type=str, default=None, help="Resume an interrupted run (run name or path)")
    # Model 
    p.add_argument("--n-layer", type=int, default=12)
    p.add_argument("--n-head", type=int, default=12)
    p.add_argument("--max-skip", dest="max_router_skip", type=int, default=0, help="If > 0, add learned skip gates with this max skip distance")
    p.add_argument("--n-embd", type=int, default=768)
    p.add_argument("--n-context", type=int, default=DEFAULT_N_CONTEXT, help="Context window length in tokens (a.k.a. sequence length)")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing (recommended 0.1 for fine-tuning, 0.0 for pre-training)")
    # Train
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.95))
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-samples", type=int, default=100, help="Number of samples to evaluate EM/F1 metrics on")
    p.add_argument("--eval-answerable-only", dest="eval_answerable_only", action="store_true", default=False,
                   help="Filter in-training QA eval to rows where an answer alias appears in the "
                        "truncated context (matches --answerable-only in evaluate.py). "
                        "Use with --eval-samples large enough that the filtered subset is still "
                        "statistically meaningful (e.g. --eval-samples 300 → ~200 scored rows).")
    p.add_argument("--best-delta", type=float, default=0.001, help="Val-loss tolerance for best.pt update: new checkpoint wins if val_loss < best_val_loss + delta. Favors later checkpoints when loss is within noise of the current best.")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", type=str, default="default", choices=["default", "reduce-overhead", "max-autotune"], help="torch.compile mode (default: default; reduce-overhead uses CUDA graphs, incompatible with gated models)")
    p.add_argument("--fused-ce", action="store_true", help="Use Liger fused linear+CE (avoids materializing [B*T, V] logits; ~9 GB headroom at L64 D768). Adds graph-break overhead — only worth it under memory pressure; off by default.")
    p.add_argument("--profile", action="store_true", help="Print granular CUDA event timings every 100 steps")
    p.add_argument("--verbose", action="store_true",
                   help="Log everything: config dump, checkpoint and dataloader bookkeeping, compile notes, "
                        "eval samples. Off, the log keeps the recipe echo, checkpoint events and eval lines.")
    p.add_argument("--profile-decomp", action="store_true",
                   help="Backward-decomposition diagnostic: freeze the skip-gate weights so the "
                        "fused-skip backward skips d_gate (+ its ~60GB innov re-read) via skip_dgate. "
                        "The profiler's Bwd then measures dP-only skip cost; (gated Bwd) - (this Bwd) "
                        "= the d_gate share, and (this Bwd) - (vanilla Bwd) = the d_innov share. "
                        "Diagnostic only -- the model does not train correctly (gates frozen).")
    # Skip Gate Specific
    p.add_argument("--gates-lr-multiplier", dest="router_lr_multiplier", type=float, default=1.0, help="Multiply LR for skip-gate parameters")
    
    p.add_argument("--gate-type", type=str, default="scalar", choices=["scalar", "vector", "cross_attn"], help="Skip-gate parameterization: one scalar per edge (default), one vector per edge, or shared cross-layer attention")
    p.add_argument("--cross-attn-dim", type=int, default=32, help="Dimension of Q/K/V projections for cross_attn gate type")
    def _skip_pattern(s):
        if s in {"contiguous", "log", "hybrid"}:
            return s
        if s.startswith("custom:"):
            parts = [p.strip() for p in s[len("custom:"):].split(",") if p.strip()]
            if not parts or any(not p.isdigit() or int(p) <= 0 for p in parts):
                raise argparse.ArgumentTypeError(
                    f"--skip-pattern custom must be 'custom:d1,d2,...' with positive integer distances, got: {s}"
                )
            return s
        raise argparse.ArgumentTypeError(
            f"--skip-pattern must be one of contiguous|log|hybrid|custom:d1,d2,..., got: {s}"
        )

    p.add_argument("--skip-pattern", type=_skip_pattern, default="contiguous", help="Skip connection pattern: contiguous (all layers in window), log (power-of-2 distances), hybrid (dense short + log long), or custom:d1,d2,... for an explicit set of distances")
    p.add_argument("--reset-optimizer", action="store_true", help="If set, ignore the optimizer/scheduler state in the checkpoint and start fresh (useful for changing LR during fine-tuning)")
    p.add_argument("--learnable-residual", action="store_true", help="Enable learnable per-layer residual scaling")
    p.add_argument("--init-residual-scale", type=float, default=0.5, help="Initial value for the learnable residual scalar (canonical value; throttles the sequential carry at init so gated paths engage from the start)")
    p.add_argument("--residual-curriculum-steps", type=int, default=0, help="Ramp residual scale from init-residual-scale to 1.0 over this many steps (0 = disabled)")
    p.add_argument("--no-residual", action="store_true", help="Disable the standard residual connection (x = innovation)")
    p.add_argument("--reach-limited-embedding", action="store_true", help="Limit the embedding source to the skip pattern's reach (--max-skip) like any other source. Default off: the embedding reaches every layer, as in every run to date. The paper recommends this flag for future work: at L64 it improves pre-training loss by 0.033 nats and moves fine-tuned F1 within noise on three tasks (docs/eval_results.md)")
    p.add_argument("--no-embedding-source", action="store_true", help="Drop the embedding as a skip-gate source: no embedding skip gates; the residual stream is the only route for token identity. Ablation control; every canonical run keeps the source (docs/eval_results.md)")
    p.add_argument("--shock-init", type=float, default=0.0, help="Initial value for skip gate scalars (0.0 = closed baseline, 1.0 = fully open shock)")
    p.add_argument("--fused-layer-kernel",    dest="fused_layer_kernel", action="store_true",  default=True,  help="(no-op, kept for back-compat) Layer-fused Triton kernel is now the default.")
    p.add_argument("--no-fused-layer-kernel", dest="fused_layer_kernel", action="store_false",                help="Opt out of the layer-fused Triton kernel; revert to per-source micro-dispatch.")
    
    
    # Checkpointing
    p.add_argument("--out-dir", type=str, default=os.environ.get("OUTPUT_DIR", "checkpoints"))
    p.add_argument("--max-chars", type=int, default=None, help="limit dataset loading to N characters (for fast testing)")
    p.add_argument("--mask-unanswerable", action="store_true", help="Mask unanswerable SQuAD questions (loss=0). Default: train on all questions")
    return p


def get_args():
    """Parse this process's argv — train.py's entry point."""
    return build_parser().parse_args()
