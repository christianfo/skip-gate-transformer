"""Settle the skip kernel's bound-ness (bandwidth / compute / latency) by direct
measurement, not by proxy — the standing procedure in docs/triton_perf_analysis.md §9.

Why this exists
---------------
"Is the skip path bandwidth- or compute-bound?" has been re-argued for nearly every
perf-hopeful change, and kept flip-flopping, because every method used was inferential
(subtraction attribution, isolated memcpy benches, the fp8 A/B). This wraps Nsight to
ask the GPU which resource is actually saturated:

  Step 1 (ncu Speed-Of-Light): profiles `fused_skip_fwd_layer_kernel` AS IT RUNS in the
    real compiled evaluate.py forward, and reads back Memory Throughput % and Compute
    (SM) Throughput %. Whichever is near peak is the bottleneck; BOTH low => latency /
    occupancy / launch-overhead-bound (the third outcome the proxies can't see).

  Step 2 (nsys timeline): needs no HW counters (works on locked-down Colab). Shows
    whether the forward skip overhead lives IN the kernel or in the orchestration around
    it (per-layer fp8 casts, pointer-list builds, launches).

On ERR_NVGPUCTRPERM (ncu counters blocked, common on managed Colab) Step 1 degrades
gracefully to Step 2 + a printed notice.

Target model
------------
Profiles a REAL gated checkpoint through evaluate.py --time-forward, deliberately: the
whole point of §9 is the real compiled path, not an isolated bench. Must be a *gated*
D512 scalar / fused-layer checkpoint (a vanilla one launches no skip kernel), and the
box needs the checkpoint + wikitext-103 in DATA_DIR (evaluate.time_forward reads a real
eval batch). Bound-ness is weight-independent — a random model of the same config yields
the same roofline — so a --synth seam is left open (see build_synth_target) for when a
checkpoint isn't mounted or you want to sweep configs; it is not wired yet.

Run (Colab GPU):
    python bench/profile_skip_bound.py checkpoints/<gated_D512_run>/latest.pt
    python bench/profile_skip_bound.py <ckpt> --nsys-only        # skip ncu (no counters)
    python bench/profile_skip_bound.py <ckpt> --skip-launches 500 # nudge past a long warmup
"""
import argparse
import csv
import io
import os
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The kernel to profile, by regex on the Triton JIT name (which may carry a hash suffix).
KERNEL_REGEX = {"fwd": "fused_skip_fwd_layer", "bwd": "fused_skip_bwd_layer"}

# Speed-Of-Light + duration, as %-of-peak so the verdict is threshold-comparable.
# dram__bytes.sum lets a bf16-vs-fp8 (--fp8) run pair compare ABSOLUTE traffic: if fp8
# doesn't halve the bytes, the storage isn't actually quantizing the reads.
NCU_METRICS = [
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",     # Compute (SM) Throughput %
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",   # Memory Throughput %
    "dram__bytes.sum",                                       # total DRAM bytes moved / launch
    "gpu__time_duration.sum",                                # per-launch duration (context)
]

# Classification thresholds (% of peak). Near a ceiling => that resource binds.
HIGH_PCT = 70.0
LOW_PCT = 60.0


def build_target_cmd(args):
    """The process ncu/nsys wraps: the real inference forward via evaluate.py."""
    cmd = [
        sys.executable, os.path.join(REPO_ROOT, "evaluate.py"), args.checkpoint,
        "--time-forward",
        "--time-batch", str(args.batch),
        "--time-warmup", str(args.warmup),
        "--time-iters", str(args.iters),
    ]
    if args.compile:
        cmd.append("--compile")
    return cmd


def subprocess_env(args):
    """Env for the profiled child. --fp8 flips the inference fp8 skip-source path
    (SKIP_FP8_INNOV=1) so its roofline + byte count can be compared against the default
    bf16 run; otherwise the child inherits the current environment unchanged."""
    if not getattr(args, "fp8", False):
        return None
    return {**os.environ, "SKIP_FP8_INNOV": "1"}


def build_synth_target(args):
    """SEAM (not yet wired). evaluate.py requires a checkpoint, so a synth roofline needs
    its own random-init forward driver: build a TransformerConfig with the requested
    L/D/skip (scalar gates, fused_layer_kernel=True, learnable_residual=True), random-init
    the model, torch.compile it, and loop model(idx) under no_grad + autocast — mirroring
    evaluate.time_forward. See bench/bench_inference_fwd.py:_cfg for the config recipe.
    Bound-ness is weight-independent (docs/triton_perf_analysis.md §9), so a random model of
    the same config gives the same verdict; wire this when checkpoint-mounting is friction
    or to sweep configs."""
    raise NotImplementedError(
        "--synth is a documented seam, not yet implemented; see build_synth_target(). "
        "Use a real gated checkpoint for now."
    )


def run_ncu(args, target_cmd):
    """Run ncu Speed-Of-Light around the target. Returns (parsed_or_None, blocked: bool)."""
    ncu = shutil.which(args.ncu) or args.ncu
    ncu_cmd = [
        ncu, "--target-processes", "all",
        "-k", f"regex:{KERNEL_REGEX[args.kernel]}",
        "-s", str(args.skip_launches), "-c", str(args.count),
        "--metrics", ",".join(NCU_METRICS),
        "--csv",
    ] + target_cmd
    mode = "fp8" if args.fp8 else "bf16"
    print(f"\n[Step 1] ncu Speed-Of-Light on {KERNEL_REGEX[args.kernel]}*  [{mode} sources]  "
          f"(skip {args.skip_launches}, avg {args.count})\n  $ {' '.join(ncu_cmd)}\n")
    try:
        proc = subprocess.run(ncu_cmd, capture_output=True, text=True, env=subprocess_env(args))
    except FileNotFoundError:
        print(f"  ncu not found ({args.ncu}). Install the CUDA toolkit, or run --nsys-only.")
        return None, True

    blob = proc.stdout + "\n" + proc.stderr
    if "NVGPUCTRPERM" in blob or "does not have permission" in blob:
        print("  ERR_NVGPUCTRPERM — GPU perf counters are blocked (typical on managed Colab).")
        print("  Fix: run where you can `sudo ncu`, or set NVreg_RestrictProfilingToAdminUsers=0.")
        print("  Falling back to the nsys timeline (Step 2).")
        return None, True
    if proc.returncode != 0 and "Metric Value" not in proc.stdout:
        print(f"  ncu exited {proc.returncode}. stderr tail:\n{proc.stderr[-800:]}")
        return None, True
    return parse_ncu_csv(proc.stdout), False


def parse_ncu_csv(stdout):
    """Average each metric across the profiled launches. Returns {sm, dram, dur_us} or None."""
    # ncu prints a preamble before the CSV; start at the header row.
    lines = stdout.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith('"ID"') or '"Metric Name"' in ln), None)
    if start is None:
        return None
    reader = csv.DictReader(io.StringIO("\n".join(lines[start:])))
    buckets = {"sm": [], "dram": [], "bytes": [], "dur": []}
    bytes_unit = ""
    for row in reader:
        name = row.get("Metric Name", "")
        raw = (row.get("Metric Value", "") or "").replace(",", "").strip()
        try:
            val = float(raw)
        except ValueError:
            continue
        if "sm__throughput" in name:
            buckets["sm"].append(val)
        elif "dram__throughput" in name:
            buckets["dram"].append(val)
        elif "dram__bytes" in name:
            buckets["bytes"].append(val)
            bytes_unit = (row.get("Metric Unit", "") or "").strip()
        elif "gpu__time_duration" in name:
            buckets["dur"].append(val)
    if not buckets["sm"] or not buckets["dram"]:
        return None
    avg = lambda xs: sum(xs) / len(xs) if xs else None
    return {"sm": avg(buckets["sm"]), "dram": avg(buckets["dram"]),
            "bytes": avg(buckets["bytes"]), "bytes_unit": bytes_unit,
            "dur_us": avg(buckets["dur"]), "n": len(buckets["sm"])}


def classify(sm, dram):
    if dram >= HIGH_PCT and dram > sm:
        return "DRAM-BANDWIDTH-BOUND", "lever: fewer/smaller bytes (fp8/int8) — but the fp8 fwd A/B came back flat, so double-check"
    if sm >= HIGH_PCT and sm > dram:
        return "COMPUTE-BOUND", "lever: cheaper per-element math (fewer converts / simpler gate)"
    if sm < LOW_PCT and dram < LOW_PCT:
        return "LATENCY / OCCUPANCY / OVERHEAD-BOUND", "lever: fuse launches, cut _build_ptr_tensor host cost, restructure the serial S-loop — byte/FLOP cuts won't help"
    return "MIXED / NEAR-ROOFLINE ON BOTH", "both resources contended; read the raw numbers"


def report_ncu(parsed, mode):
    print("=" * 68)
    if parsed is None:
        print("[Step 1] no usable ncu metrics parsed (see output above).")
        print("=" * 68)
        return
    sm, dram = parsed["sm"], parsed["dram"]
    verdict, lever = classify(sm, dram)
    print(f"[Step 1 verdict: {mode} sources]  Compute (SM): {sm:5.1f}% peak   "
          f"Memory (DRAM): {dram:5.1f}% peak   (avg of {parsed['n']} launches)")
    if parsed["bytes"] is not None:
        print(f"                  DRAM bytes/launch: {parsed['bytes']:.3g} {parsed['bytes_unit']}"
              f"   <- compare bf16 vs --fp8 (should ~halve if fp8 quantizes the reads)")
    if parsed["dur_us"] is not None:
        print(f"                  per-launch duration: {parsed['dur_us']:.1f} (ncu units)")
    print(f"  => {verdict}")
    print(f"     {lever}")
    print("=" * 68)


def run_nsys(args, target_cmd):
    """Timeline + per-kernel GPU-time summary. No HW counters, so always available."""
    nsys = shutil.which(args.nsys) or args.nsys
    tmp = tempfile.mkdtemp(prefix="skip_bound_")
    rep = os.path.join(tmp, "skip_bound")
    prof_cmd = [nsys, "profile", "-o", rep, "--trace", "cuda", "--force-overwrite", "true"] + target_cmd
    print(f"\n[Step 2] nsys timeline  [{'fp8' if args.fp8 else 'bf16'} sources]"
          f"\n  $ {' '.join(prof_cmd)}\n")
    try:
        p = subprocess.run(prof_cmd, capture_output=True, text=True, env=subprocess_env(args))
    except FileNotFoundError:
        print(f"  nsys not found ({args.nsys}). Install Nsight Systems (ships with CUDA).")
        return
    if p.returncode != 0:
        print(f"  nsys exited {p.returncode}. stderr tail:\n{p.stderr[-800:]}")
        return
    stats_cmd = [nsys, "stats", "--report", "cuda_gpu_kern_sum", rep + ".nsys-rep"]
    s = subprocess.run(stats_cmd, capture_output=True, text=True)
    print("=" * 68)
    print("[Step 2] per-kernel GPU time (is the skip overhead in the kernel or around it?)")
    print("=" * 68)
    out = s.stdout or s.stderr
    for ln in out.splitlines():
        low = ln.lower()
        mark = "  <-- skip" if "fused_skip" in low else (
               "  <-- cast/convert" if any(k in low for k in ("fp8", "convert", "_to_copy", "cast")) else "")
        print(ln + mark)
    print(f"\n(report kept at {rep}.nsys-rep — open in nsys-ui for the launch-gap timeline)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", help="Path to a GATED D512 scalar/fused-layer checkpoint")
    ap.add_argument("--kernel", choices=("fwd", "bwd"), default="fwd",
                    help="Which skip kernel to profile (fwd is wired; bwd is a seam — see below)")
    ap.add_argument("--batch", type=int, default=64, help="Forward batch (default 64, the §5.6 config)")
    ap.add_argument("--warmup", type=int, default=20, help="Warmup passes (triggers torch.compile)")
    ap.add_argument("--iters", type=int, default=5, help="Timed passes")
    ap.add_argument("--skip-launches", type=int, default=300,
                    help="ncu -s: matching launches to skip before profiling (past compile+warmup)")
    ap.add_argument("--count", type=int, default=10, help="ncu -c: launches to profile and average")
    ap.add_argument("--no-compile", dest="compile", action="store_false", default=True,
                    help="Disable torch.compile (default: on, matches §5.6 methodology)")
    ap.add_argument("--nsys-only", action="store_true", help="Skip ncu; go straight to the timeline")
    ap.add_argument("--fp8", action="store_true",
                    help="Profile the fp8 skip-source path (SKIP_FP8_INNOV=1); run once without and "
                         "once with to compare achieved GB/s + DRAM bytes vs the default bf16 path")
    ap.add_argument("--synth", metavar="L,D,SKIP", help="SEAM (not wired): synth model instead of a checkpoint")
    ap.add_argument("--ncu", default="ncu", help="ncu binary (default: on PATH)")
    ap.add_argument("--nsys", default="nsys", help="nsys binary (default: on PATH)")
    args = ap.parse_args()

    if args.synth:
        build_synth_target(args)  # raises NotImplementedError with the wiring plan
    if not args.checkpoint:
        ap.error("a gated checkpoint path is required (or wire --synth). See --help.")
    if args.kernel == "bwd":
        ap.error("bwd needs a training-step target (train.py --profile), not evaluate.py — not "
                 "yet wired. Profile it manually per docs/triton_perf_analysis.md §9 Step 1 with "
                 "-k regex:fused_skip_bwd_layer around train.py --profile.")

    target_cmd = build_target_cmd(args)

    blocked = args.nsys_only
    if not args.nsys_only:
        parsed, blocked = run_ncu(args, target_cmd)
        report_ncu(parsed, "fp8" if args.fp8 else "bf16")

    if blocked:
        run_nsys(args, target_cmd)


if __name__ == "__main__":
    main()
