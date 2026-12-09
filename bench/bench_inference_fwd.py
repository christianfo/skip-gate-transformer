"""Inference forward-pass benchmark: gated D512 vs the vanilla D768 it matches on F1.

Motivation
----------
The training backward carries a large skip-overhead (~110ms d_innov at L64/D512, near its floor —
see docs/triton_perf_analysis.md Phase 7). But INFERENCE is forward-only: the backward bottleneck
does not exist. The architecture's thesis is that dense routing lets a NARROW model match a WIDE
one's quality — and a narrow model is cheaper at inference (O(D^2) attention/MLP scales with width).
So the deployment-relevant claim is: gated D512 delivers wider-model quality at narrower-model
inference cost.

This measures the real inference forward — eval mode, no_grad, autocast bf16, no loss — across a
batch sweep (serving batch sizes vary; the skip aggregation is bandwidth-bound so its relative cost
can shift with batch), for three configs:

  vanilla D512  : same width as gated (the skip overhead is gated_D512 - this)
  gated   D512  : the model (D512 + dense skip routing)
  vanilla D768  : the wider model gated D512 beats on F1 (the iso-QUALITY comparison)

Reads:
  gated D512 vs vanilla D512 : the skip engine's forward overhead (what dense routing costs)
  gated D512 vs vanilla D768 : the deployment claim — is gated D512 FASTER than the model it
                               matches on quality? (expected yes, ~2x, since D768's O(D^2) matmuls
                               dwarf D512 + skip aggregation)

Run (Colab GPU):
    python bench/bench_inference_fwd.py
    python bench/bench_inference_fwd.py --n-layer 64 --seq 512 --batches 1,8,32,64
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch


def _cfg(TransformerConfig, *, n_layer, n_embd, n_head, max_skip, gated):
    return TransformerConfig(
        vocab_size=50257, n_context=512, n_layer=n_layer, n_head=n_head, n_embd=n_embd,
        dropout=0.0, max_router_skip=(max_skip if gated else 0), gate_type="scalar",
        learnable_residual=gated, init_residual_scale=0.5, shock_init=0.5,
        skip_pattern="contiguous",
        fused_layer_kernel=True,
    )


def _time_fwd(model, idx, autocast_ctx, *, iters, warmup, grad=False, tgt=None):
    """CUDA-event timed forward, ms/iter.

    grad=False : pure inference — no_grad, no activation retention (the deployment condition).
    grad=True  : forward with autograd ACTIVE (activations retained for a backward that we never
                 run) and the loss computed (needs tgt), matching what the training profiler's
                 Fwd window measures. Isolates the activation-retention cost: (grad − no_grad) per
                 config is the training-forward tax the inference forward doesn't pay. No .backward()
                 is called, so this is forward + graph-build only."""
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ctx = torch.enable_grad() if grad else torch.no_grad()

    def once():
        with autocast_ctx:
            if grad:
                model(idx, tgt)   # build the full training-shaped graph incl. loss
            else:
                model(idx)

    with ctx:
        for _ in range(warmup):
            once()
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(iters):
            once()
        ev1.record()
        torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def run_decompose(args):
    """Per-operator forward decomposition via torch.profiler, for the gated config.

    Answers "where does the forward time go" — attention vs MLP vs skip-aggregation vs the
    fp8 cast — which the whole-forward timing (the config sweep) can't. Run once bf16 and once
    with --fp8: the delta on the skip line is fp8's win, any new _to_copy/cast line is its tax.
    Op times are shape-determined, so the synth model is faithful (same basis as the roofline)."""
    import os
    from torch.profiler import profile, ProfilerActivity
    from model import TransformerConfig, GPT

    assert torch.cuda.is_available(), "GPU required."
    if args.fp8:
        os.environ["SKIP_FP8_INNOV"] = "1"   # GPT.__init__ reads this — must be set before build
    device = "cuda"
    use_bf16 = torch.cuda.is_bf16_supported()
    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16)
    mode = "fp8" if args.fp8 else "bf16"

    torch.manual_seed(0)
    model = GPT(_cfg(TransformerConfig, n_layer=args.n_layer, max_skip=args.max_skip,
                     n_embd=args.d_narrow, n_head=args.h_narrow, gated=True)).to(device).eval()
    if args.compile:
        model = torch.compile(model)
    B, T = args.decompose_batch, args.seq
    idx = torch.randint(0, 50257, (B, T), device=device)

    print("=" * 78)
    print(f"  FORWARD OP DECOMPOSITION | gated D{args.d_narrow} L{args.n_layer} | B={B} T={T} | "
          f"{mode} sources | compile={args.compile}")
    print("=" * 78)
    with torch.no_grad():
        for _ in range(args.warmup):
            with autocast_ctx:
                model(idx)
        torch.cuda.synchronize()

        # Peak CUDA memory — weights + peak activations + the innovation pool. Measured clean
        # (before the profiler, which adds its own overhead). Two comparisons of interest:
        #   fp8 vs bf16 (same everything else) -> the innovation-pool dtype saving (~half the pool)
        #   eager vs compiled                  -> whether the pool is held for all L layers, or
        #                                         freed per skip-window by Inductor buffer liveness
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            with autocast_ctx:
                model(idx)
        torch.cuda.synchronize()
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"  Peak CUDA memory: {peak_gb:.2f} GB   ({mode} sources, compile={args.compile}, "
              f"L{args.n_layer} D{args.d_narrow} B{B})\n")

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(args.iters):
                with autocast_ctx:
                    model(idx)
            torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=args.rows))
    print("  How to read the CUDA table:")
    print("    _to_copy / *convert* / *cast   -> fp8 cast tax  (appears only with --fp8; the negative contributor)")
    print("    *sdpa* / *attention* / *flash  -> attention     (irreducible base)")
    print("    *mm / addmm / *gemm            -> MLP matmuls    (irreducible base)")
    print("    skiptriton::fused_skip*        -> skip aggregation (fp8's win: compare bf16 vs --fp8)")
    print("  With --compile the cast may be FUSED into the innovation-add (a kernel name containing both")
    print("  _to_copy and add) -> tax ~0; a standalone cast kernel is what to fuse. Eager (no --compile)")
    print("  gives readable aten:: names but cannot show compile-time fusion.")
    print("  Peak memory: run the 4 combos {bf16,--fp8} x {eager,--compile}. fp8-vs-bf16 delta = the")
    print("  pool-dtype saving; eager-vs-compiled delta shows if Inductor already frees the pool per")
    print("  skip-window (compiled ~flat with L) or holds all L (eager grows with L -> add sliding-window del).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-layer", type=int, default=64)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--max-skip", type=int, default=42)
    ap.add_argument("--d-narrow", type=int, default=512)
    ap.add_argument("--h-narrow", type=int, default=8)
    ap.add_argument("--d-wide", type=int, default=768)
    ap.add_argument("--h-wide", type=int, default=12)
    ap.add_argument("--batches", type=str, default="1,8,32,64",
                    help="comma-separated inference batch sizes to sweep")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--compile", action="store_true", help="torch.compile each model (serving-realistic)")
    ap.add_argument("--grad-fwd", action="store_true",
                    help="ALSO time the forward with autograd active (activations retained, loss "
                         "computed, no backward) — the training-forward condition. The "
                         "grad − no_grad gap per config is the activation-retention tax; use it to "
                         "check whether the wide model's inflated training forward (§4) is that tax.")
    ap.add_argument("--decompose", action="store_true",
                    help="Per-operator forward decomposition (torch.profiler) for the gated config, to "
                         "see where forward time goes (attention / MLP / skip-agg / fp8 cast). Ignores "
                         "the config sweep.")
    ap.add_argument("--fp8", action="store_true",
                    help="With --decompose: set SKIP_FP8_INNOV=1 before building. Run --decompose with and "
                         "without to isolate the fp8 cast tax vs the skip-aggregation saving.")
    ap.add_argument("--decompose-batch", type=int, default=64, help="Batch size for --decompose (default 64)")
    ap.add_argument("--rows", type=int, default=25, help="Rows in the --decompose op table")
    args = ap.parse_args()

    if args.decompose:
        run_decompose(args)
        return

    assert torch.cuda.is_available(), "GPU required."
    import gc
    from model import TransformerConfig, GPT

    device = "cuda"
    T = args.seq
    batches = [int(b) for b in args.batches.split(",")]
    use_bf16 = torch.cuda.is_bf16_supported()
    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16)

    configs = [
        ("vanilla D%d" % args.d_narrow, dict(n_embd=args.d_narrow, n_head=args.h_narrow, gated=False)),
        ("gated   D%d" % args.d_narrow, dict(n_embd=args.d_narrow, n_head=args.h_narrow, gated=True)),
        ("vanilla D%d" % args.d_wide,   dict(n_embd=args.d_wide,   n_head=args.h_wide,   gated=False)),
    ]

    print("=" * 78)
    print(f"  INFERENCE forward | L{args.n_layer} T{T} | max_skip={args.max_skip} | "
          f"compile={args.compile} | bf16={use_bf16}")
    print(f"  claim: gated D{args.d_narrow} (matches vanilla D{args.d_wide} on F1) should be "
          f"FASTER at inference")
    print("=" * 78)
    header = "  {:<14}".format("config") + "".join(f"{'B=%d' % b:>10}" for b in batches)
    print(header)
    print("-" * 78)

    results = {}
    grad_results = {}
    for label, kw in configs:
        row = {}
        grow = {}
        for B in batches:
            torch.manual_seed(0)
            model = GPT(_cfg(TransformerConfig, n_layer=args.n_layer, max_skip=args.max_skip,
                             **kw)).to(device).eval()
            if args.compile:
                model = torch.compile(model)
            idx = torch.randint(0, 50257, (B, T), device=device)
            tgt = torch.randint(0, 50257, (B, T), device=device) if args.grad_fwd else None
            try:
                ms = _time_fwd(model, idx, autocast_ctx, iters=args.iters, warmup=args.warmup)
                row[B] = ms
                if args.grad_fwd:
                    grow[B] = _time_fwd(model, idx, autocast_ctx, iters=args.iters,
                                        warmup=args.warmup, grad=True, tgt=tgt)
            except Exception as e:
                row[B] = None
                print(f"  {label} B={B}: CRASHED ({type(e).__name__}: {str(e)[:40]})")
            del model, idx
            if args.compile:
                torch._dynamo.reset()
            gc.collect(); torch.cuda.empty_cache()
        results[label] = row
        grad_results[label] = grow
        cells = "".join((f"{row[b]:>10.1f}" if row.get(b) is not None else f"{'—':>10}") for b in batches)
        print(f"  {label:<14}{cells}")

    if args.grad_fwd:
        print("-" * 78)
        print("  GRAD-TRACKING FORWARD (activations retained + loss, NO backward — training-Fwd cond.):")
        print(header)
        for label, _ in configs:
            grow = grad_results[label]
            cells = "".join((f"{grow[b]:>10.1f}" if grow.get(b) is not None else f"{'—':>10}") for b in batches)
            print(f"  {label:<14}{cells}")
        print("  ACTIVATION-RETENTION TAX (grad − no_grad, per config):")
        for label, _ in configs:
            r, gr = results[label], grad_results[label]
            taxes = "".join(
                (f"{gr[b]-r[b]:>+10.1f}" if (gr.get(b) is not None and r.get(b) is not None) else f"{'—':>10}")
                for b in batches)
            print(f"  {label:<14}{taxes}")
        print("  → If the wide model's tax is much larger than the narrow models', the §4 training")
        print("    Fwd gap (D768 262ms vs inference ~150ms) is activation retention, not an")
        print("    inference property — confirming the deployment latency gap is only the no_grad row.")

    print("-" * 78)
    # Derived comparisons per batch
    v_narrow = "vanilla D%d" % args.d_narrow
    g_narrow = "gated   D%d" % args.d_narrow
    v_wide   = "vanilla D%d" % args.d_wide
    print("  SKIP FORWARD OVERHEAD (gated D%d vs vanilla D%d, same width):" % (args.d_narrow, args.d_narrow))
    for B in batches:
        g, v = results[g_narrow].get(B), results[v_narrow].get(B)
        if g and v:
            print(f"    B={B:<3}: {g - v:+.1f} ms ({100*(g-v)/v:+.0f}%)")
    print("  DEPLOYMENT CLAIM (gated D%d vs vanilla D%d, iso-quality):" % (args.d_narrow, args.d_wide))
    for B in batches:
        g, w = results[g_narrow].get(B), results[v_wide].get(B)
        if g and w:
            faster = w / g
            verdict = f"{faster:.2f}x FASTER" if faster > 1 else f"{1/faster:.2f}x slower"
            print(f"    B={B:<3}: gated {g:.1f} vs wide {w:.1f} ms -> gated is {verdict}")
    print("=" * 78)
    print("  If gated D%d is consistently faster than vanilla D%d across batches, the deployment"
          % (args.d_narrow, args.d_wide))
    print("  story is: wider-model quality at narrower-model inference cost (backward overhead")
    print("  is a training-only cost, absent at inference).")
    print("=" * 78)


if __name__ == "__main__":
    main()
