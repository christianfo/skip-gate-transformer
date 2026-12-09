"""
Depth Scaling Comparison Tool for Transformer Graph.
Generates Table #1 from the research plan by querying TensorBoard event logs for baseline and gated runs.

Usage:
    python tools/compare_depths.py 32 64 96 --heads 8 --width 256 --steps 15000
"""
import argparse
import os
import sys
from pathlib import Path

# Add parent to path to import analyze_tb
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))
from analyze_tb import load_scalars, get_best_metrics, DEFAULT_LOG_DIR
from run_names import (default_skip_window, finetune_run_name,
                       pretrain_run_name)

def find_run_dir(log_dir, depth, heads, width, steps, origin, is_gated):
    if not os.path.isdir(log_dir):
        return None
        
    skip_window = default_skip_window(depth)

    # Fuzzy regex-like match for robustness
    for name in os.listdir(log_dir):
        if not os.path.isdir(os.path.join(log_dir, name)):
            continue
            
        # Match baseline parameters
        if f"L{depth}_H{heads}_emb{width}_steps{steps}" not in name:
            continue
        if origin not in name:
            continue
            
        has_skip = "skip" in name.lower()
        if is_gated and has_skip:
            if f"skip{skip_window}" in name or "_" in name:
                return os.path.join(log_dir, name)
        elif not is_gated and not has_skip:
            return os.path.join(log_dir, name)
            
    # Fallback to the canonical name if the scan found nothing. Built through
    # run_names so it tracks train.py rather than drifting from it.
    gate_recipe = dict(max_router_skip=skip_window, gate_type="scalar",
                       shock_init=0.5, router_lr_multiplier=50.0,
                       learnable_residual=True, init_residual_scale=0.5)
    trunk = pretrain_run_name(dataset=origin, n_layer=depth, n_head=heads,
                              n_embd=width, max_steps=steps,
                              **(gate_recipe if is_gated else {}))
    fallback = finetune_run_name(trunk, dataset="squad1", max_steps=steps,
                                 router_lr_multiplier=50.0 if is_gated else 1.0)
    return os.path.join(log_dir, fallback)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("depths", type=int, nargs="+", help="Depths to compare (e.g. 32 64 96)")
    p.add_argument("--heads", type=int, default=8, help="Number of heads")
    p.add_argument("--width", type=int, default=256, help="Embedding dimension")
    p.add_argument("--steps", type=int, default=15000, help="Number of steps")
    p.add_argument("--origin", type=str, default="wikitext-103", help="Origin dataset")
    p.add_argument("--log-dir", type=str, default=DEFAULT_LOG_DIR, help="Base folder for logs")
    args = p.parse_args()

    headers = ["Depth", "Width", "Baseline SQuAD Loss", "Gated SQuAD Loss", "Loss Rel. Impr.", "Baseline SQuAD F1", "Gated SQuAD F1", "F1 Rel. Impr."]
    print("\n| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---" for _ in headers]) + "|")

    for depth in sorted(args.depths):
        base_dir = find_run_dir(args.log_dir, depth, args.heads, args.width, args.steps, args.origin, is_gated=False)
        gated_dir = find_run_dir(args.log_dir, depth, args.heads, args.width, args.steps, args.origin, is_gated=True)
        
        base_loss, base_f1 = None, None
        if base_dir and os.path.isdir(base_dir):
            base_data = load_scalars(base_dir, show_gates=False)
            if base_data:
                base_metrics = get_best_metrics(base_data)
                if "Loss/val" in base_metrics:
                    base_loss = base_metrics["Loss/val"]["best"]
                if "Metrics/F1_Clean" in base_metrics:
                    base_f1 = base_metrics["Metrics/F1_Clean"]["best"]
                    
        gated_loss, gated_f1 = None, None
        if gated_dir and os.path.isdir(gated_dir):
            gated_data = load_scalars(gated_dir, show_gates=False)
            if gated_data:
                gated_metrics = get_best_metrics(gated_data)
                if "Loss/val" in gated_metrics:
                    gated_loss = gated_metrics["Loss/val"]["best"]
                if "Metrics/F1_Clean" in gated_metrics:
                    gated_f1 = gated_metrics["Metrics/F1_Clean"]["best"]

        loss_impr = None
        if base_loss is not None and gated_loss is not None:
            loss_impr = (base_loss - gated_loss) / base_loss * 100
            
        f1_impr = None
        if base_f1 is not None and gated_f1 is not None:
            f1_impr = (gated_f1 - base_f1) / base_f1 * 100 if base_f1 != 0 else 0.0

        row = [
            f"L{depth}",
            str(args.width),
            f"`{base_loss:.4f}`" if base_loss is not None else "`[ ]`",
            f"`{gated_loss:.4f}`" if gated_loss is not None else "`[ ]`",
            f"`+{loss_impr:.2f}%`" if loss_impr is not None else "`[ ]`",
            f"`{base_f1 * 100:.2f}%`" if base_f1 is not None else "`[ ]`",
            f"`{gated_f1 * 100:.2f}%`" if gated_f1 is not None else "`[ ]`",
            f"`+{f1_impr:.2f}%`" if f1_impr is not None else "`[ ]`"
        ]
        print("| " + " | ".join(row) + " |")

if __name__ == "__main__":
    main()
