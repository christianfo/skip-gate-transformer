"""
TensorBoard Log Analyzer for Transformer Graph experiments.
Reads event files from a run directory and produces structured summaries
and comparison tables for arXiv paper preparation.

Usage:
    python analyze_tb.py <run_dir>
    python analyze_tb.py <run_dir> --compare <baseline_dir>
    python analyze_tb.py <run_dir> --compare <baseline1> <baseline2>
    python analyze_tb.py <run_dir1> <run_dir2> --baseline <baseline_dir> --markdown
    python analyze_tb.py --list
"""
import argparse
import os
import sys
from collections import defaultdict

# Prefer $OUTPUT_DIR when the environment sets it (the notebook's bootstrap
# does), so these tools work wherever the runs actually live. The Windows
# Drive mount stays the fallback for a local session.
DEFAULT_LOG_DIR = os.environ.get("OUTPUT_DIR", r"G:\My Drive\skip_gate_transformer_outputs")

def list_runs(log_dir):
    print(f"\nAvailable runs in: {log_dir}\n")
    for name in sorted(os.listdir(log_dir)):
        full = os.path.join(log_dir, name)
        if os.path.isdir(full) and not name.startswith('.'):
            print(f"  {name}")

def load_scalars(run_dir, show_gates=False):
    import struct
    from tensorboard.compat.proto.event_pb2 import Event

    data = {}
    if not os.path.exists(run_dir):
        return data

    if os.path.isdir(run_dir):
        event_files = [os.path.join(run_dir, f) for f in os.listdir(run_dir) if f.startswith("events.out.tfevents.")]
    else:
        event_files = [run_dir]

    for f_path in sorted(event_files):
        try:
            with open(f_path, "rb") as f:
                while True:
                    length_bytes = f.read(8)
                    if len(length_bytes) < 8:
                        break
                    length, = struct.unpack("<Q", length_bytes)
                    f.read(4) # skip crc_length
                    data_bytes = f.read(length)
                    f.read(4) # skip crc_data

                    if not show_gates:
                        lower_bytes = data_bytes.lower()
                        if (b"skip" in lower_bytes or b"gate" in lower_bytes or b"residual_scale" in lower_bytes) and b"params" not in lower_bytes:
                            continue
                    
                    event = Event()
                    event.ParseFromString(data_bytes)
                    if event.HasField("summary"):
                        for value in event.summary.value:
                            tag = value.tag
                            is_gate = 'skip' in tag.lower() or 'gate' in tag.lower() or 'residual_scale' in tag.lower()
                            if not show_gates and is_gate and 'params' not in tag.lower():
                                continue
                            if value.HasField("simple_value"):
                                if tag not in data:
                                    data[tag] = []
                                data[tag].append((event.step, value.simple_value))
        except Exception:
            continue
    return data

def get_best_metrics(data):
    # Find the step corresponding to the best validation loss.
    val_loss_tags = [t for t in data if 'loss/val' in t.lower() or ('loss' in t.lower() and 'val' in t.lower())]
    if not val_loss_tags:
        val_loss_tags = [t for t in data if 'val' in t.lower()]
    if not val_loss_tags:
        val_loss_tags = [t for t in data if 'loss' in t.lower()]

    best_loss_step = None
    if val_loss_tags:
        preferred = [t for t in val_loss_tags if 'loss/val' in t.lower()]
        best_tag = preferred[0] if preferred else val_loss_tags[0]
        steps_vals = data[best_tag]
        if steps_vals:
            # Step with the minimum validation loss
            best_loss_step = min(steps_vals, key=lambda x: x[1])[0]

    metrics = {}
    for tag, steps_vals in data.items():
        if not steps_vals: continue
        final_val = steps_vals[-1][1]
        
        # Best is the value recorded at best_loss_step
        if best_loss_step is not None:
            # Direct match or closest matching step
            best_val = min(steps_vals, key=lambda x: abs(x[0] - best_loss_step))[1]
        else:
            if 'loss' in tag.lower():
                best_val = min(v for _, v in steps_vals)
            else:
                best_val = max(v for _, v in steps_vals)
                
        metrics[tag] = {"final": final_val, "best": best_val, "best_step": best_loss_step}
    return metrics

def summarize_run(run_dir, verbose=False, show_gates=False, label=None):
    name = os.path.basename(run_dir)
    header = f"{label}: {name}" if label else f"Run: {name}"
    print(f"\n{'='*80}\n{header}\n{'='*80}")
    
    data = load_scalars(run_dir, show_gates=show_gates)
    if not data:
        print("  No scalar data found!")
        return
    
    metrics = get_best_metrics(data)
    
    print("\n--- Performance Metrics (Best vs Final) ---")
    for tag in sorted(metrics.keys()):
        m = metrics[tag]
        best_step = m["best_step"]
        if best_step is None:
            steps_vals = data[tag]
            if 'loss' in tag.lower():
                best_step = min(steps_vals, key=lambda x: x[1])[0]
            else:
                best_step = max(steps_vals, key=lambda x: x[1])[0]
            
        print(f"  {tag:25}: best={m['best']:.4f} (step {best_step}), final={m['final']:.4f}")

    if show_gates:
        # Residuals & Gates
        res_tags = [t for t in data if 'residual_scale' in t.lower()]
        if res_tags:
            vals = [data[t][-1][1] for t in res_tags]
            print(f"\n--- Residual Scales ({len(res_tags)} layers) ---")
            print(f"  Max: {max(vals):.4f}, Median: {sorted(vals)[len(vals)//2]:.4f}, Active (>0.1): {sum(1 for v in vals if v > 0.1)}")

        gate_tags = [t for t in data if 'skip' in t.lower() or 'gate' in t.lower()]
        gate_tags = [t for t in gate_tags if 'residual' not in t.lower() and 'params' not in t.lower()]
        if gate_tags:
            vals = [data[t][-1][1] for t in gate_tags]
            print(f"\n--- Skip Gates ({len(gate_tags)} connections) ---")
            print(f"  Max: {max(vals):.4f}, Median: {sorted(vals)[len(vals)//2]:.4f}, Active (>0.1): {sum(1 for v in vals if v > 0.1)}/{len(vals)}")

def generate_markdown_table(runs, baseline_dir, log_dir, show_gates=False):
    all_run_dirs = []
    if baseline_dir:
        all_run_dirs.append(baseline_dir if os.path.isabs(baseline_dir) else os.path.join(log_dir, baseline_dir))
    
    all_run_dirs += [r if os.path.isabs(r) else os.path.join(log_dir, r) for r in runs]
    
    all_metrics = []
    for d in all_run_dirs:
        data = load_scalars(d, show_gates=show_gates)
        all_metrics.extend(get_best_metrics(data).keys())
    
    unique_metrics = sorted(list(set(all_metrics)))
    priority = ["Loss/val", "Metrics/F1_Clean", "Metrics/EM", "Loss/train"]
    display_metrics = [m for m in priority if m in unique_metrics]
    display_metrics += [m for m in unique_metrics if m not in display_metrics]

    # Create Headers: Run, Metric1(Best), Metric1(Final), ...
    headers = ["Run"]
    for m in display_metrics:
        headers.append(f"{m} (Best)")
        headers.append(f"{m} (Final)")
    headers.append("Steps")
    
    print("\n| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---" for _ in headers]) + "|")
    
    for d_path in all_run_dirs:
        data = load_scalars(d_path, show_gates=show_gates)
        metrics = get_best_metrics(data)
        
        max_step = 0
        for tag in data:
            if data[tag]: max_step = max(max_step, data[tag][-1][0])
            
        row = [os.path.basename(d_path)]
        for m_tag in display_metrics:
            if m_tag in metrics:
                best_val = metrics[m_tag]['best']
                final_val = metrics[m_tag]['final']
                is_pct = any(k in m_tag.upper() for k in ['EM', 'F1'])
                
                if is_pct:
                    row.append(f"{best_val*100:.2f}%")
                    row.append(f"{final_val*100:.2f}%")
                else:
                    row.append(f"{best_val:.4f}")
                    row.append(f"{final_val:.4f}")
            else:
                row.append("-")
                row.append("-")
        row.append(str(max_step))
        run_label = os.path.basename(d_path)
        if baseline_dir and d_path.endswith(baseline_dir):
            run_label = f"**{run_label} (Baseline)**"
        row[0] = run_label
        print("| " + " | ".join(row) + " |")

def query_at_step(run_dir, target_step, log_dir):
    run_path = run_dir if os.path.isabs(run_dir) else os.path.join(log_dir, run_dir)
    data = load_scalars(run_path, show_gates=False)
    if not data:
        print("No data found.")
        return

    print(f"\n{'='*80}")
    print(f"Run: {os.path.basename(run_path)}")
    print(f"{'='*80}")

    # Last recorded step across all tags
    all_steps = [sv[-1][0] for sv in data.values() if sv]
    print(f"\nLast recorded step (any tag): {max(all_steps) if all_steps else 'none'}")

    print(f"\n--- Values nearest to step {target_step} ---")
    for tag in sorted(data.keys()):
        steps_vals = data[tag]
        if not steps_vals:
            continue
        nearest_step, nearest_val = min(steps_vals, key=lambda x: abs(x[0] - target_step))
        marker = " <-- nearest found" if nearest_step != target_step else ""
        print(f"  {tag:35}: {nearest_val:.4f}  (step {nearest_step}){marker}")

    print(f"\n--- Last recorded value per tag ---")
    for tag in sorted(data.keys()):
        if data[tag]:
            last_step, last_val = data[tag][-1]
            print(f"  {tag:35}: {last_val:.4f}  (step {last_step})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", help="Run directories to analyze")
    p.add_argument("--baseline", nargs="+", help="Baseline/comparison run(s)")
    p.add_argument("--compare", nargs="+", help="Alias for --baseline")
    p.add_argument("--markdown", action="store_true", help="Output as Markdown table")
    p.add_argument("--list", action="store_true")
    p.add_argument("--at-step", type=int, default=None, help="Show all scalar values at (or nearest to) this step")
    p.add_argument("--show-gates", action="store_true", help="Include gate and residual metrics in analysis")
    p.add_argument("--log-dir", type=str, default=DEFAULT_LOG_DIR)
    args = p.parse_args()

    baseline = (args.baseline or []) + (args.compare or [])

    if args.list:
        list_runs(args.log_dir)
        return

    if not args.runs:
        p.print_help()
        return

    if args.at_step is not None:
        for r in args.runs:
            query_at_step(r, args.at_step, args.log_dir)
        return

    if args.markdown:
        generate_markdown_table(args.runs, baseline[0] if baseline else None, args.log_dir, show_gates=args.show_gates)
    else:
        n_comparisons = len(baseline)
        for i, b in enumerate(baseline):
            b_dir = b if os.path.isabs(b) else os.path.join(args.log_dir, b)
            label = "COMPARISON" if n_comparisons == 1 else f"COMPARISON {i+1}"
            summarize_run(b_dir, show_gates=args.show_gates, label=label)
        for r in args.runs:
            r_dir = r if os.path.isabs(r) else os.path.join(args.log_dir, r)
            summarize_run(r_dir, show_gates=args.show_gates)

if __name__ == "__main__":
    main()
