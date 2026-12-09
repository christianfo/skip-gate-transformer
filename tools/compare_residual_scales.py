"""Compare the learned per-layer residual scalars across runs.

`alpha_j = softplus(rho_j)` is logged per layer as `ResidualScale/L{j}`. The
question this answers: does alpha collapse because the network is deep, or because
the skip gates give it something to defer to? Comparing a gated run against one
with the same alpha and no gates separates those.

Usage:
    python tools/compare_residual_scales.py <run> [<run> ...] [--buckets 8] [--csv out.csv]

Run names resolve under OUTPUT_DIR. Reads TensorBoard scalars only — no
checkpoints, no GPU, and safe to run while training is in progress (it reports
the last logged value per layer and says which step that was).
"""

import argparse
import csv
import os
import re
import statistics as st
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAG = re.compile(r"^ResidualScale/L(\d+)$")


def read_profile(run_dir):
    """{layer: (value, step)} from the last logged point of each layer's tag."""
    out = {}
    for f in sorted(Path(run_dir).rglob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            m = TAG.match(tag)
            if not m:
                continue
            events = ea.Scalars(tag)
            if events:
                layer = int(m.group(1))
                if layer not in out or events[-1].step >= out[layer][1]:
                    out[layer] = (events[-1].value, events[-1].step)
    return out


def summarise(profile, buckets):
    """Per-bucket means, so a 64-layer profile fits on one line."""
    layers = sorted(profile)
    if not layers:
        return [], {}
    size = max(1, len(layers) // buckets)
    means = []
    for i in range(0, len(layers), size):
        chunk = [profile[l][0] for l in layers[i:i + size]]
        means.append((layers[i], layers[min(i + size, len(layers)) - 1], st.mean(chunk)))
    vals = [profile[l][0] for l in layers]
    stats = {"n": len(vals), "min": min(vals), "max": max(vals),
             "mean": st.mean(vals), "median": st.median(vals),
             "below_0.1": sum(v < 0.1 for v in vals),
             "within_5pct_of_1": sum(abs(v - 1.0) <= 0.05 for v in vals),
             "step": max(s for _, s in profile.values())}
    return means, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run names (resolved under OUTPUT_DIR) or paths")
    p.add_argument("--buckets", type=int, default=8, help="depth buckets to average over")
    p.add_argument("--csv", type=str, default=None, help="also write per-layer values here")
    args = p.parse_args()

    root = os.environ.get("OUTPUT_DIR", "checkpoints")
    rows = []
    for name in args.runs:
        d = Path(name) if Path(name).is_dir() else Path(root) / name
        if not d.is_dir():
            print(f"[missing] {name}")
            continue
        profile = read_profile(d)
        if not profile:
            print(f"[no ResidualScale tags] {d.name}  (a vanilla run has none)")
            continue
        means, stats = summarise(profile, args.buckets)
        print(f"\n{d.name}")
        print(f"  last logged step {stats['step']}, {stats['n']} layers")
        print(f"  mean {stats['mean']:.4f}   median {stats['median']:.4f}   "
              f"min {stats['min']:.4f}   max {stats['max']:.4f}")
        print(f"  below 0.1: {stats['below_0.1']}/{stats['n']} layers   "
              f"within 5% of 1.0: {stats['within_5pct_of_1']}/{stats['n']}")
        print("  by depth: " + "  ".join(f"L{a}-{b} {m:.3f}" for a, b, m in means))
        for layer, (val, step) in sorted(profile.items()):
            rows.append({"run": d.name, "layer": layer, "alpha": val, "step": step})

    if args.csv and rows:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["run", "layer", "alpha", "step"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
