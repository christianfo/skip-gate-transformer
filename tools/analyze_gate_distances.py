"""
Gate-distance analyzer for skip-gate transformer runs.

Reads SkipGates/{j}_to_{i} scalars from a run's TensorBoard events, aggregates
gate magnitudes by skip distance (i - j), and proposes a `custom:d1,d2,...`
skip pattern using the top-K most-used distances.

Useful to data-mine an empirically-optimal skip pattern from a fully-trained
contiguous-skip run, instead of relying on hand-designed (log / hybrid) patterns.

Usage:
    python tools/analyze_gate_distances.py <run_dir>
    python tools/analyze_gate_distances.py <run_dir> --top-k 12
    python tools/analyze_gate_distances.py <run1> <run2> <run3>     # cross-run consistency
    python tools/analyze_gate_distances.py --list                    # list available runs

Recommend: triangulate across multiple runs (different L / different seeds)
to pick distances that are *robustly* used, not artifacts of one run.
"""
import argparse
import os
import re
import statistics
import sys
from collections import defaultdict

# Reuse the loader from analyze_tb.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_tb import load_scalars, list_runs, DEFAULT_LOG_DIR

# Current runs label gates `SkipGates/L{j}_to_L{i}`; older runs used bare
# integers. Accept both, or mining silently returns nothing on current runs.
GATE_TAG_RE = re.compile(r"^SkipGates/L?(\d+)_to_L?(\d+)$")


def resolve_run(query, names):
    """Run names matching `query`, exact match first.

    A canonical name is a prefix of its own variants — `..._lres0.5` is a
    substring of `..._lres0.5_missing_tb` — so a plain substring search can
    silently analyse the wrong run. An exact hit wins outright.
    """
    if query in names:
        return [query]
    return sorted(n for n in names if query in n)


def aggregate_gates(data, window=1000):
    """Return dict[distance] -> list of mean-magnitudes (one per (i,j) gate)."""
    per_distance = defaultdict(list)
    per_distance_with_depth = defaultdict(list)  # (distance, target_layer) -> magnitude

    for tag, points in data.items():
        m = GATE_TAG_RE.match(tag)
        if not m:
            continue
        j, i = int(m.group(1)), int(m.group(2))

        # Under the L-label convention L0 is the embedding, not a layer, so an
        # L0->Li gate is the embedding source rather than a distance-i skip.
        # Including it would inflate every distance bucket it lands in and skew
        # the mined pattern. Layer-to-layer gates only.
        if j == 0 and "_to_L" in tag:
            continue

        distance = i - j
        if distance <= 0:
            continue

        # Steady-state mean over the last `window` steps
        last_window = points[-window:] if len(points) >= window else points
        if not last_window:
            continue
        mean_mag = statistics.mean(v for _, v in last_window)
        per_distance[distance].append(mean_mag)
        per_distance_with_depth[(distance, i)].append(mean_mag)

    return per_distance, per_distance_with_depth


def print_per_run_analysis(run_name, per_distance, per_distance_with_depth, top_k=10):
    print(f"\n=== Run: {run_name} ===")

    if not per_distance:
        print("  (no SkipGates/* scalars found)")
        return None

    rows = []
    for d in sorted(per_distance):
        vals = per_distance[d]
        rows.append({
            "distance": d,
            "count": len(vals),
            "mean": statistics.mean(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "min": min(vals),
            "max": max(vals),
        })

    rows_by_mean = sorted(rows, key=lambda r: -r["mean"])

    print("\n  Per-distance, ranked by mean magnitude (steady state):")
    print(f"  {'Dist':>5} {'Count':>6} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
    print(f"  {'-'*5:>5} {'-'*6:>6} {'-'*8:>8} {'-'*8:>8} {'-'*8:>8} {'-'*8:>8}")
    for r in rows_by_mean:
        print(f"  {r['distance']:>5d} {r['count']:>6d} {r['mean']:>8.4f} {r['std']:>8.4f} {r['min']:>8.4f} {r['max']:>8.4f}")

    # Per-depth-bucket view (split target layer i into thirds)
    all_targets = sorted({i for (_, i) in per_distance_with_depth})
    if all_targets:
        n_targets = len(all_targets)
        edges = [all_targets[0], all_targets[n_targets // 3], all_targets[2 * n_targets // 3], all_targets[-1] + 1]

        def bucket_of(i):
            if i < edges[1]: return "early"
            if i < edges[2]: return "mid"
            return "late"

        per_bucket = defaultdict(lambda: defaultdict(list))
        for (d, i), vals in per_distance_with_depth.items():
            per_bucket[d][bucket_of(i)].extend(vals)

        print(f"\n  Per-distance × depth-bucket (early={edges[0]}-{edges[1]-1}, mid={edges[1]}-{edges[2]-1}, late={edges[2]}-{edges[3]-1}):")
        print(f"  {'Dist':>5} {'early':>8} {'mid':>8} {'late':>8}")
        for d in sorted(per_distance, key=lambda x: -statistics.mean(per_distance[x])):
            row = per_bucket[d]
            e = statistics.mean(row["early"]) if row["early"] else float("nan")
            m = statistics.mean(row["mid"])   if row["mid"]   else float("nan")
            l = statistics.mean(row["late"])  if row["late"]  else float("nan")
            print(f"  {d:>5d} {e:>8.4f} {m:>8.4f} {l:>8.4f}")

    top_distances = sorted([r["distance"] for r in rows_by_mean[:top_k]])
    print(f"\n  Top-{top_k} distances (sorted): {top_distances}")
    print(f"  Suggested pattern: custom:{','.join(map(str, top_distances))}")

    return {r["distance"]: r["mean"] for r in rows}


def print_cross_run_consistency(per_run_means, top_k=10):
    """Aggregate across multiple runs, prefer distances that are heavy in all of them."""
    print(f"\n=== Cross-run consistency ({len(per_run_means)} runs) ===")

    all_distances = set()
    for means in per_run_means.values():
        all_distances.update(means.keys())

    rows = []
    for d in sorted(all_distances):
        per_run_vals = [means.get(d) for means in per_run_means.values()]
        present_in = sum(1 for v in per_run_vals if v is not None)
        if present_in == 0:
            continue
        present_vals = [v for v in per_run_vals if v is not None]
        rows.append({
            "distance": d,
            "present_in": present_in,
            "geo_mean": statistics.geometric_mean(max(v, 1e-6) for v in present_vals),
            "min_across_runs": min(present_vals),
            "per_run": per_run_vals,
        })

    # Rank by min-across-runs (robustness) then by geo-mean (magnitude)
    rows.sort(key=lambda r: (-r["min_across_runs"], -r["geo_mean"]))

    run_names = list(per_run_means.keys())
    short_names = [n[:25] for n in run_names]

    print(f"\n  Distances ranked by min-across-runs magnitude (most robust first):")
    header = f"  {'Dist':>5} {'In':>3} {'Min':>8} {'GeoMean':>9}  " + "  ".join(f"{n:>10}" for n in short_names)
    print(header)
    for r in rows:
        per_run_str = "  ".join(
            f"{(v if v is not None else float('nan')):>10.4f}" for v in r["per_run"]
        )
        print(f"  {r['distance']:>5d} {r['present_in']:>3d} {r['min_across_runs']:>8.4f} {r['geo_mean']:>9.4f}  {per_run_str}")

    robust_top = sorted([r["distance"] for r in rows[:top_k]])
    print(f"\n  Top-{top_k} most-robust distances (sorted): {robust_top}")
    print(f"  Suggested pattern (robust): custom:{','.join(map(str, robust_top))}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dirs", nargs="*", help="One or more run directories (or substrings of names under --log-dir).")
    p.add_argument("--top-k", type=int, default=10, help="How many distances to include in the suggested custom pattern.")
    p.add_argument("--window", type=int, default=1000, help="Number of trailing steps to average (steady state).")
    p.add_argument("--log-dir", default=DEFAULT_LOG_DIR, help="Base directory for TB runs.")
    p.add_argument("--list", action="store_true", help="List available runs and exit.")
    args = p.parse_args()

    if args.list:
        list_runs(args.log_dir)
        return

    if not args.run_dirs:
        p.error("Pass one or more run directories (or --list).")

    # Resolve run_dirs: each can be an absolute path or a substring matching a name under log_dir
    resolved = []
    for r in args.run_dirs:
        if os.path.isdir(r):
            resolved.append(r)
        else:
            matches = resolve_run(r, os.listdir(args.log_dir))
            if len(matches) == 0:
                print(f"WARN: no run matches '{r}' under {args.log_dir}", file=sys.stderr)
                continue
            if len(matches) > 1:
                print(f"WARN: '{r}' matches {len(matches)} runs; using first: {matches[0]}",
                      file=sys.stderr)
                print("      pass the full directory name or an absolute path to disambiguate.",
                      file=sys.stderr)
            resolved.append(os.path.join(args.log_dir, matches[0]))

    per_run_means = {}
    for run_dir in resolved:
        run_name = os.path.basename(run_dir.rstrip(os.sep))
        data = load_scalars(run_dir, show_gates=True)
        per_distance, per_distance_with_depth = aggregate_gates(data, window=args.window)
        means = print_per_run_analysis(run_name, per_distance, per_distance_with_depth, top_k=args.top_k)
        if means:
            per_run_means[run_name] = means

    if len(per_run_means) >= 2:
        print_cross_run_consistency(per_run_means, top_k=args.top_k)


if __name__ == "__main__":
    main()
