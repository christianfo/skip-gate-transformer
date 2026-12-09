# Triton Kernel Performance Analysis

> [!NOTE]
> Some sections of this doc describe earlier kernel designs (Super-Fusion
> Chunk-8 dispatch, V12.5 hybrid engine). The **current** kernel is the
> **layer-fused** design described in §2 below, one launch per layer that
> iterates over all S sources via a pointer-of-pointers. The §3 history
> chronologically tracks how we got here. For the current state of perf
> investigation (including the open question of whether the kernel is
> bandwidth-bound at training scale), see §4 of this document.

## 1. Hardware Profile

### Current Target: NVIDIA RTX PRO 6000 Blackwell Server Edition

| Property | Value |
| :--- | :--- |
| **Architecture** | Blackwell (GB202) |
| **Compute Capability** | 12.0 |
| **Streaming Multiprocessors** | 188 SMs |
| **Total VRAM** | 96 GB GDDR7 (ECC) |
| **Max Shared Memory** | 48.0 KB / block |
| **Max Threads / Block** | 1024 |
| **Max Memory Clock** | 12,481 MHz |
| **Max SM Clock** | 2,430 MHz |
| **Tensor Cores** | 5th Generation (FP4/FP8/BF16/TF32) |
| **PyTorch** | 2.10.0+cu128 |
| **Triton** | 3.6.0 |

### Theoretical Peak Performance

With 188 SMs and 2,430 MHz boost clock, this GPU has roughly **1.4× the SM count** of an H100 (132 SMs) and **1.3× the SM count** of an A100 (108 SMs). For memory-bandwidth-bound workloads (like our element-wise fused kernels), the GDDR7 interface should deliver substantially higher bandwidth than the HBM3 on datacenter GPUs, though at higher latency per access.

---

## 2. Kernel Architecture

### What the Triton Kernels Do

The custom Triton kernels implement the **fused skip-gate accumulation** — the core bottleneck operation in the Transformer Graph's forward and backward passes. At each layer `i`, the model must compute:

$$x_i = x_{i-1} + \sum_{j \in \text{sources}(i)} \text{softplus}(\theta_{j \to i}) \cdot \text{innovation}_j$$

Where `sources(i)` can contain up to `--max-skip` earlier layers. At the current paper config (L96, contiguous, `--max-skip 64`), that's up to 63 source layers per target.

### Why Custom Kernels Are Required

Without Triton, this sum requires **3 CUDA kernel launches per source** (softplus, multiply, add), executed sequentially because each iteration reads and writes `x`. The historical performance regression was catastrophic:

 > [!WARNING]
> The numbers in this table are of unclear origin — likely early development measurements on pre-Blackwell hardware at an unknown configuration — and do not match the §7 performance log. The "Triton Super-Fusion (current)" row is also stale: the current kernel is the layer-fused design (V14, §2), not Super-Fusion Chunk-8 (V13). This table should be updated or removed.

| Approach | Throughput | Kernel Launches (L64, S=62) |
| :--- | :--- | :--- |
| Baseline (no skip gates) | ~8.0 it/sec | N/A |
| Naive Python loop | ~4.0 it/sec | 5,856 / fwd pass |
| Fully batched (`torch.stack`) | ~2.8 it/sec | Fewer, but 130MB alloc/layer |
| Einsum (`torch.stack`) | ~4.5 it/sec | Stack bottleneck |
| Unbind + `addcmul` (CPU fallback) | ~7.5 it/sec | S per layer |
| **Triton Super-Fusion (current)** | **~7.5+ it/sec** | **ceil(S/8) per layer** |

### Current Kernel Design: Layer-Fused Dispatch

The skip kernel issues **one Triton launch per layer**, regardless of how many sources that layer has. Source pointers are passed in via a pointer-of-pointers buffer (an `(S,)` int64 tensor of source base addresses), and the kernel iterates over them internally:

```python
@triton.jit(do_not_specialize=["S"])
def fused_skip_fwd_layer_kernel(OUT_ptr, INNOV_PTRS_ptr, GATES_ptr, ...):
    acc = tl.load(OUT_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    for s in range(S):  # runtime loop, not tl.static_range
        gate = tl.load(GATES_ptr + s).to(tl.float32)
        src_addr = tl.load(INNOV_PTRS_ptr + s)
        src_ptr  = src_addr.to(tl.pointer_type(INNOV_DTYPE))
        innov    = tl.load(src_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        acc += gate * innov
    tl.store(OUT_ptr + offsets, acc, mask=mask)
```

This reduces kernel launches from `O(L · S)` to `O(L)`. For L96 with `S=64`, that's **96 launches per forward** instead of 6048. Scalar gates only (the path is dispatched via `--fused-layer-kernel`, on by default; `--no-fused-layer-kernel` reverts to the per-source `step` kernel for vector/MLP gate types).

**Forward kernel**: `fused_skip_fwd_layer_kernel`
- Loads base `x` once, keeps `acc` in registers across all S iterations
- Each iteration loads one source pointer + one gate + one innovation tile
- Final store back to `OUT_ptr`

**Backward kernel**: `fused_skip_bwd_layer_kernel`
- Reads `grad_output` once, keeps in registers
- For each source s: loads source ptr + d_innov ptr, computes `d_innov = grad_output * gate` (store) and `d_gate += sum(grad_output * innov)` (atomic_add)
- One launch per layer; pointer-of-pointers for both INNOV and DINNOV

### Tile-Size Tuning

Tile shape is env-tunable via `SKIP_LAYER_BT` (default 16) and `SKIP_LAYER_NUM_WARPS` (default 4). The accumulator lives in registers across all S iterations, so per-program tile size drives register pressure. Empirical sweet spot at L96 D=256: `BT=16`, `num_warps=4`. `BT=64` caused spills.

> **Note:** This tuning was done at D=256. The optimal tile shape at D=512 has not been validated — register pressure changes with embedding size, and the current defaults may not be optimal. Re-sweeping `BT`/`BLOCK_SIZE_C`/`num_warps` at D=512 is Phase 2 option 1 in §4.

### Pointer-of-Pointers Build

The `(S,)` int64 source-pointer tensor is built once per kernel call:

```python
ptrs_cpu = torch.tensor([int(t.data_ptr()) for t in sources],
                        dtype=torch.int64, pin_memory=True)
return ptrs_cpu.to(device, non_blocking=True)
```

Pinned-memory staging avoids the host-side synchronization that a direct `torch.tensor(..., device='cuda')` would otherwise trigger; at 96 calls/step, that overhead was measurable.

---

## 3. Performance History & Evolution

### Phase 1: Naive PyTorch (V1–V9)

The original implementation used a Python `for` loop with per-gate `F.softplus()`, multiply, and add. Each of the 3 operations launched a separate CUDA kernel, and because every iteration performed a read-modify-write on `x`, the GPU was forced into strict sequential execution.

- **Result**: ~525ms per forward pass, <2 it/sec on deep models

### Phase 2: Contiguous Cache (V10)

Pre-allocated a ~1.5GB buffer and copied all innovations into it so Triton could read them as one contiguous block.

- **Problem**: Required `.detach().copy_()`, which severed gradient flow. Layers before the skip gates stopped learning entirely.
- **Result**: Fast forward pass, but **broken convergence**

> **Mechanism, recovered from history (Sep 2026).** Worth recording because "preallocate the pool
> and write innovations straight into it" is a recurring idea (see Phase 9), and the reason it failed
> was *autograd*, not bandwidth. In `5912570` / `56b1e12` the pool was a plain `torch.empty(n_layer,
> B*T, C)` written with `innov_pool[i].copy_(innovation.view(B*T, -1))`. That target does not require
> grad, so **the write creates no autograd edge** and skip-path gradient reaching `pool[i]` had
> nowhere to go. The workaround was a side channel: the Triton backward atomic-added into a second
> `grad_innov_pool` buffer, and an `InjectSkipGrad` autograd Function spliced it back by hand
> (`return grad_output + skip_grad, None, None`). That routes gradient through a **buffer rather than
> a graph edge**, so nothing in the graph orders the consumer nodes that *fill* `grad_innov_pool[i]`
> before the `InjectSkipGrad` node that *reads* it — incidental in eager reverse-topological order,
> and not guaranteed at all under `torch.compile`, where Inductor may reorder, fuse, or DCE mutations
> to a buffer that is not a declared graph input/output. `56b1e12` ("Bypass PyTorch autograd inplace
> version tracking") then moved the pool off `save_for_backward` onto raw `ctx` attributes, which
> silenced the version-counter check that exists precisely to catch stale reads. Which of these
> produced the observed divergence was never isolated — the code is history-only and was not rerun.

### Phase 3: Scattered Pointer Jumping (V11)

Passed raw memory addresses (`data_ptr()`) to the Triton kernel to avoid the contiguous buffer.

- **Problem**: `torch.compile` / AOTAutograd crashed when tracing `data_ptr()` calls, permanently baking zero gradients into the execution graph.
- **Result**: Fast forward pass, but **gradient severance under compilation**

### Phase 4: Hybrid Engine (V12–V12.5)

Split the execution: **Triton for forward** (fused accumulation), **native PyTorch for backward** (independent gradient generation).

- Forward: Triton kernel fused all S operations — fast (<30ms)
- Backward: Native PyTorch generated S independent gradient tensors via `grad_out * gate[j]`. While these are theoretically zero-dependency parallel tasks, **in practice the backward pass was very slow**. The Python-level loop and per-tensor allocation overhead dominated, and the GPU could not effectively parallelize the S small kernel launches.
- **Result**: Fast forward pass, but **very slow backward pass**. Overall throughput was significantly below baseline. Gradients were correct.

### Phase 5: Super-Fusion Chunk-8 (V13)

Moved **both** forward and backward passes into Triton, using vectorized chunk-8 kernels that processed 8 sources per launch.

- Cut launches from `O(S)` to `O(S/8)` per layer (6 launches/layer at L96 S=48)
- Signature padding stabilized `torch.compile` by bucketing source counts to multiples of 8
- Registered via `torch.library.custom_op` with `register_fake` for full Dynamo/Inductor compatibility
- **Result**: ~4 it/sec on L32/S31 — a significant improvement over the V12.5 hybrid engine, but still well below the ~8 it/sec vanilla baseline. Full gradient correctness confirmed.

### Phase 6: Layer-Fused Dispatch (V14 — Current)

One kernel launch per layer (regardless of S), iterating over all sources internally via pointer-of-pointers. See §2 for kernel details.

- Cut launches from `O(L · S/8)` to `O(L)` (96 launches/forward at L96 vs 576 with chunk-8)
- Accumulator stays in registers across all S iterations of the inner loop
- Tile size (`SKIP_LAYER_BT`) tuned to 16 to fit register budget; `BT=64` spilled
- **Result on L96/D=256/S=64 (RTX PRO 6000 Blackwell)**: ~20% step-time reduction vs Phase 5 chunk-8 dispatch
- Same `--fused-layer-kernel` opt-in originally, now default; `--no-fused-layer-kernel` reverts to the per-source `fused_skip_fwd_step_kernel` for vector/MLP gate types

---

## 4. Current Investigation: Closing the Backward Gap (Phases 1-8) + Forward Host Overhead (Phase 9)

The `triton.autotune` and BF16-native accumulation experiments that were drafted in earlier versions of this section were tried-and-reverted or superseded by the layer-fused design. This section captures the current state of the perf investigation.

### Verified Measurements

**fp8 innovation storage — inference, B=1, L96 D=256**
- Quality: EM 33.20% / F1 43.43% vs bf16 baseline 33.00% / 43.37%. Cast bf16→fp8 is essentially lossless for layernormed innovations.
- Speed: 1.48 it/s vs bf16 1.52 it/s. Flat-to-slightly-worse; at B=1 the kernel is launch/setup-bound, not bandwidth-bound. Not a useful data point for the training-scale question.

**fp8 skip-source storage — inference (`SKIP_FP8_INNOV=1`, gated D512 L64, Blackwell, compiled)**

> An earlier version of this note reported the fp8 forward as "flat → forward *not* bandwidth-bound."
> **That was wrong — a non-test.** The "flat" A/B had fp8 not actually engaging (run on a build
> without the fp8 code, and/or at B=1 where the kernel is launch-bound, so both arms were really bf16).
> Measured properly via §9's roofline procedure + a batch sweep, the conclusion inverts. Kept as a
> cautionary example of the proxy-vs-direct-measurement trap ([[perf-diagnosis-method]]).

- **The forward skip kernel IS DRAM-bandwidth-bound.** ncu Speed-Of-Light on
  `fused_skip_fwd_layer_kernel` (real compiled `evaluate.py --time-forward`, B=64):
  **93.9% memory throughput, 12.7% compute** → bandwidth-bound. This *confirms* Phase 4's
  "~85% of peak" (it's 94%) and the §5.6 (paper) fp8/int8 lever — the opposite of the old note.
- **fp8 genuinely halves the kernel's bytes and speeds it up.** DRAM bytes/launch 1.57e9 → 0.87e9
  (−44%), kernel duration −42%, at the same ~1.45 TB/s (still bandwidth-bound, moving fewer bytes).
  The cast is **free**: Inductor fuses `innovation.to(fp8)` into the innovation-add epilogue
  (kernel name `triton_poi_fused__to_copy_add_fused_skip_layer_mul_softplus`, +0.2 ms), so there
  is no standalone cast kernel to eliminate.
- **End-to-end forward is batch-gated** (skip kernel is ~⅓ of the forward → Amdahl-capped; matmuls
  are ~42% and untouched). Batch sweep, compiled, fp8 vs bf16 ms/forward:

  | B | bf16 | fp8 | Δ |
  |---|---:|---:|---:|
  | 1 | 11.2 | 11.4 | **−2% (loss)** |
  | 8 | 22.3 | 18.7 | +16% |
  | 32 | 65.6 | 53.5 | +18% |
  | 64 | 132.1 | 112.1 | +15% |

  fp8 only pays once the batch saturates bandwidth (B≥8); at B=1 the kernel is launch-bound and the
  cast overhead makes it a slight *loss*. This is why the SQuAD eval (B=1 greedy generate, eager) is
  flat-to-slightly-slower while `--time-forward` (B=64) is −15%.
- **No peak-memory benefit under compile.** At B=64 the peak is dominated by the (B,T,vocab) logits
  transient (~3.3 GB), not the innovation pool; Inductor frees the pool per-liveness, so fp8's
  half-size pool is invisible to the peak (4.31 GB bf16 = 4.31 GB fp8). The pool halving shows only
  in *eager* (7.25 → 6.19 GB), which is not the deployment path.
- **Quality neutral:** EM 53.0 → 52.0, F1 66.55 → 66.22 (SQuAD-1); e4m3 near-lossless on layernormed
  innovations.

**Net:** fp8 is a **batched-inference latency win** — ~+15–18% forward / ~+20% tok/s at B≥8,
quality-neutral, cast-free, memory-neutral under compile — and a slight loss at single-stream B=1.
Enabled by **default at inference** (GPU, no-grad) and auto-disabled under autograd (training) and
on CPU, since fp8 has no backward; `SKIP_FP8_INNOV=0` force-disables (e.g. for an exact-bf16 A/B).
Gated at forward time by `GPT._use_fp8_innov()`. The backward d_innov story (Phase 7) is unchanged
— this is forward-only.

**L96 D=512 eager vs compile, gated (Blackwell)**
- Compile: ~1.01 it/s (~990 ms/step). Eager: ~1.25 s/it (~1250 ms/step). Compile is ~21% faster despite 96 graph breaks from the custom op. Inductor's gains on the attention+MLP path outweigh the break-management overhead.

**L64 D=512 three-way baseline (Jun 2026, Blackwell, compile mode)**

| Config | it/sec | ms/step | Fwd ms | Bwd ms | Bwd/Fwd |
|--------|-------:|--------:|-------:|-------:|--------:|
| Vanilla D=512 | ~2.64 | ~379 | ~94 | ~180 | 1.91× |
| Gated D=512 | ~1.60 | ~627 | ~139 | ~339 | 2.44× |
| Vanilla D=768 | ~1.47 | ~680 | ~262 | ~309 | 1.18× |

*L=64, B=64, ctx=512. Timings averaged over profiling steps 101–701; ms/step is wall-clock excluding eval pauses.*

Key findings from this comparison:

**Gated D=512 is 8% faster than Vanilla D=768** (627 ms vs 680 ms/step), confirming the paper's §5.6 claim that parameter savings translate into a training-compute win.

**The backward is the bottleneck.** Skip-kernel overhead breaks down as:
- Forward: 139−94 = +45ms (+48%)
- Backward: 339−180 = +159ms (+88%)

The backward carries 78% of the total skip-kernel overhead. The Bwd/Fwd ratio jumps from 1.91× (vanilla D=512) to 2.44× (gated), while vanilla D=768 sits at 1.18× (large tensor-core matmuls dominate both passes symmetrically at higher D, making them nearly equal in cost).

**There is additional wall-clock overhead beyond profiled fwd+bwd+opt:**
- Vanilla D=512: profiled 292ms, wall-clock 379ms → ~87ms overhead
- Gated D=512: profiled 496ms, wall-clock 627ms → ~131ms overhead
- Vanilla D=768: profiled 605ms, wall-clock 680ms → ~75ms overhead

The gated model carries ~44ms more per-step overhead than vanilla D=512. Most likely cause: 64 compile-mode graph breaks (one per layer from `skiptriton::fused_skip_layer`), each incurring a fixed CUDA/Python sync cost.

### Open Questions

- **Is the skip backward bandwidth-bound or serial-latency-bound at training scale (B≥32)?** Tonight's Bwd/Fwd divergence (2.44× vs 1.91×) points toward serial latency — a pure bandwidth bottleneck would scale forward and backward overhead proportionally — but this is not yet definitive.
- **Can the ~44ms graph-break overhead be reduced?** Restructuring the custom op to handle multiple layers per call would reduce the 64 breaks, but requires non-trivial changes to the `torch.library` registration.
- **Is the forward launch-bound at small batch, and would a contiguous innovation pool fix it?** The forward kernel is at DRAM roofline (93.9%), so the only remaining forward cost is per-layer *host* setup. Hidden at B=64, plausibly dominant at B=1. See Phase 9 — unmeasured.

### Phase 1 — fp8 innovation storage ✗ ABANDONED

Branch `exp/fp8-bwd-fix` was opened and closed without merging (Jun 2026). Two blockers made it not worth pursuing:

1. **No memory saving with `--learnable-residual`:** The bf16 innovations are already saved for the `d_alpha` backward (`x = x + alpha * innovation` requires the innovation value to compute `d_alpha = Σ d_x * innovation`). fp8 storage adds a second fp8 copy on top — 1.5× baseline memory, not 0.5×.

2. **Triton LLIR PassManager can't handle fp8 in auto-generated backward kernels:** AOT autograd inserts `_to_copy(bf16→fp8)` to normalize gradient accumulators for fp8-typed tracked tensors; that cast lands in an Inductor-generated Triton kernel that fails at `pm.run(mod, 'make_llir')`. Workarounds tried: (a) declaring true fp8 dtype in `register_fake` → LLIR error; (b) declaring bf16 (lying) → Inductor reads fp8 memory as bf16, causing `cudaErrorIllegalAddress`. The clean fix would require a dual-source `fused_skip_layer` op (tracked bf16 sources for gradient routing + untracked fp8 sources for kernel computation) — a non-trivial refactor with unmeasured payoff.

The bandwidth-only argument (no memory saving with learnable-residual) needs a clear >5% throughput measurement to justify the refactor. **Full post-mortem in `docs/code_cleanup_backlog.md`.**

### Phase 2 — Bottleneck hypotheses (if Phase 1 is flat)

Try in priority order; stop when one moves the needle >5%:

| Priority | Fix | Cost | Status | Mechanism |
|---|---|---|---|---|
| 1 | Re-sweep BT/BC/warps at D=512 | ~1 hour, no code changes | ✗ **Flat — ruled out** | Tile tuning done at D=256; different register pressure at D=512 may hurt occupancy |
| 2 | Prefetch next pointer+data in inner loop | ~30 lines | ✗ **Flat — ruled out** | Removes serial `load(ptr)` → `load(data)` dependency that stalls the pipeline each iteration |
| 3 | Parallel d_gate reduction (eliminate atomic_add) | ~150 lines / new micro-kernel | ✗ **Flat — ruled out** | Replace atomic_add with per-program partial sums + reduction pass |
| 4 | GEMM restructure (batched dP/dG) | ~2 GB dout buffer + custom-op rewrite | ✓ **Chosen — prototype 8ms vs 161ms (Phase 4)** | The whole backward is `dG = dOutᵀ@innov`, `dP = G@dOut`; batchable because all innovations exist by backward time (unlike the forward). Reads pool once, not per-edge |

**Option 1 results (Jun 2026, Blackwell, L64 D=256 skip=42, compile, B=64):**

| SKIP_LAYER_BT | SKIP_LAYER_NUM_WARPS | Fwd ms | Bwd ms |
|---|---|---|---|
| 8  | 4 | 76.7 | 159.4 |
| 16 | 4 | 76.8 | 159.5 |
| 32 | 4 | 76.9 | 165.0 |
| 32 | 8 | 76.4 | 159.3 |

All within noise (±0.5ms fwd, ±6ms bwd); BT=32/warps=4 is marginally *worse*. Tile shape doesn't move the needle because the bottleneck is the serial S-iteration dependency chain (`load ptr → load data → fma → load next ptr`), not per-program parallelism across tokens. The inner loop stalls regardless of BT. Note: run at D=256 (not D=512 as intended); result would be the same — the stall is in the S dimension, not the C dimension.

**Option 2 results (Jun 2026, Blackwell, L64 D=256, compile, B=64, branch `exp/prefetch-skip-ptr`):**

Prefetch pipeline added to the forward and backward kernels: pre-load gate/pointer for `s+1` at the top of each iteration. Result: Fwd 159.7–159.8ms, flat vs baseline. TLP (2048 concurrent programs) already hides the load latency via warp switching; the prefetch cannot provide additional benefit when occupancy is high enough to fill latency slots.

**Option 3 attempted (Jun 2026, Blackwell, L64 D=512, compile, B=64, branch `exp/two-pass-dgate`):**

A `SKIP_LAYER_SKIP_ATOMIC=1` diagnostic (constexpr flag that lets Triton DCE the entire d_gate path) measured Bwd=290ms vs 340ms baseline. This appeared to show 50ms of atomic_add contention. The two-pass implementation replaced `tl.atomic_add` with per-program stores to a `(num_programs, S)` partial buffer + a reduction micro-kernel, in two variants (serial loop and parallel gather). Both measured ~340ms — flat vs baseline.

**Root cause:** The 50ms diagnostic gap was NOT from atomic serialization. `SKIP_ATOMIC` is a `tl.constexpr`, so Triton's MLIR optimizer dead-code-eliminates the entire `if not SKIP_ATOMIC:` branch. Since `innov` is only used inside that branch (`block_sum = tl.sum(dout * innov)`), the `tl.load(innov_ptr + offsets, ...)` instruction is also eliminated. The 50ms saving came from **not loading the innovation tensors at all** for the d_gate computation — not from removing the atomic. The two-pass implementation still loads `innov` (correctly, to compute d_gate), so it pays the same bandwidth cost as baseline.

**~~True backward floor at D=512: ~340ms~~ — SUPERSEDED (see Phase 4 below).** The reasoning
here — that the backward must re-read the innovation pool per edge and this is irreducible — was
**wrong**. It assumed the *target-outer* loop structure (loop targets, re-read each source's
innovation). The backward has no sequential dependency (all innovations exist by backward time),
so it can be **batched**: each innovation is read once. The Phase 4 microbenchmark disproved the
floor — an isolated batched-GEMM backward does the same work in ~8ms. Kept here to show the
reasoning that the measurement overturned.

### Phase 3 — ~~Paper-level decisions~~ (superseded by Phase 4)

The claim "backward is at its practical floor" was disproven. See Phase 4.

### Phase 4 — Calibration + batched-backward prototype (Jun–Jul 2026)

<!-- Originated on branch exp/source-outer-bwd (since deleted; its benchmark + calibration are on
     main, superseded by the --dp-probe additions and the Phase 6 findings below). -->


**Calibration — the real in-model skip cost (Blackwell, L64 D512 B64 T512, compile):**

| Config | Fwd | Bwd |
|---|---|---|
| Gated (skip=42) | 139 ms | 340 ms |
| Vanilla (`--max-skip 0`, same dims) | 94 ms | 180 ms |
| **Skip engine adds** | **+45 ms** | **+161 ms** |

The 340ms is the *full* backward; the skip engine's share is **~161 ms (47%)** — the number to
beat. (The earlier doc conflated the full 340ms backward with the skip cost.)

**Isolated microbenchmark (`bench/bench_skip_backward.py`, Blackwell, kernel-only, host setup
hoisted out; all three verified against an fp32 reference):**

| Variant | Structure | Bwd ms | Notes |
|---|---|---|---|
| A target-outer | current kernel, L launches, S d_innov partials/edge | 645* | *isolated overstates: forces all partials to DRAM; real compiled model fuses accumulation → its share of the 340ms is ~161ms |
| B source-outer | 1 launch, innovation resident, dout read per edge | 40 | eliminates partial materialization; in-register dP accumulation; fp32-accurate |
| **C dP/dG GEMM** | **2 matmuls, reads each stack once** | **8** | **the winner** — see split below |

**The dP/dG split (variant C) — the key structural insight:**
- `dP = G @ dOut_stack` : (num_src, L) @ (L, M). Grad to innovations. **Reads no innovations at
  all** — just gated sums of douts. Reads the dout stack once.
- `dG = dOut_stack @ innov_stackᵀ` : (L, M) @ (M, num_src). Grad to the L·S gate scalars.
  Reduction GEMM (K = B·T·C = 16.7M); reads each stack once. **Must accumulate in fp32**
  (`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False`) — bf16
  reduction over 16.7M terms saturates. bf16 inputs give ~0.3% dG error vs the current
  fp32-atomic kernel — fine for training; can run dG in fp32 for exactness if needed.

Both are plain `torch.matmul` on `(L, M)` stacks, so cuBLAS handles the read-once operand reuse —
**no custom Triton kernel required.** The expensive innovation re-read (60GB in the target-outer
structure) exists purely to produce the 1785 gate-grad scalars; the GEMM reads the pool once (~4GB).

**Forward is NOT batchable — and near its floor.** The forward skip is a sequential recurrence:
`P[i]` depends on `x_{i-1}` which depends on earlier contributions. With min-skip-distance 2, every
window of consecutive layers has intra-window dependencies, so the innovation stack doesn't exist
upfront and can't be handed to a GEMM. The push model (scatter each innovation once) trades
innovation-reads for accumulator RMWs over an S-wide (~1.4GB) working set that exceeds L2, so it's
*worse* traffic. And the forward already runs at ~64GB / 45ms ≈ **1.4 TB/s (~85% of GDDR7 peak)**.
The forward is genuinely at its bandwidth floor; only reducing bytes/innovation (fp8, shelved)
could help. **This asymmetry — forward irreducible, backward batchable — is the honest §7 story.**

### Phase 5 — Integration plan (batched dP/dG backward)

> ⚠️ **Superseded by Phase 6.** The prediction below (~161ms → ~8–15ms) rests on a mis-diagnosis:
> most of the 161ms was structural gradient-flow bandwidth, not replaceable kernel work. Kept for
> the record; read Phase 6 for what actually happened and the corrected conclusion.

Target: replace the L per-layer target-outer skip-backward kernels with the batched dP/dG GEMMs.
Expected: skip backward ~161ms → ~8–15ms, full backward 340ms → ~185–195ms (~15% of total step).

Requirements the prototype surfaced:
1. **Stacked layout.** Need innovations and douts as contiguous `(L, M)` stacks. Innovations:
   write each into a preallocated stack slot as the forward produces it (cheap, no extra copy).
   Douts: buffer during the backward sweep (~2GB at L64/D512).
2. **Single global skip op** (or a coordinated backward) instead of L per-layer ops, so the
   batched GEMMs fire once over the full stacks. This is the real architectural change — it
   touches the forward dispatch and the custom-op autograd wiring. Forward stays sequential
   (per-layer contributions via GEMV/current kernel); only the backward batches.
3. **fp32 dG accumulation** (see above); optional fp32 dG inputs for exactness.
4. Guard with `tests/gpu/test_skip_gate_grads.py` + a new equivalence test vs the current kernel.

This was scoped as a separate branch (one-branch-at-a-time): the benchmark + calibration + this
decision record landed on main; the wire-in was a follow-up branch. **What actually happened to
that wire-in is Phase 6 below** — the plan above rested on a mis-diagnosis and was abandoned.

### Phase 6 — Integration attempt + decomposition (what actually happened)

> **TL;DR** The Phase 5 plan was built on a mis-diagnosis. The batched dP/dG idea was integrated
> (dG half only, branch `archive/batched-skip-backward-investigation`) and made the backward
> **worse**, not better. Decomposing the backward showed the founding "+161ms" was mostly
> **irreducible gradient-flow bandwidth**, not replaceable kernel work. The real, capturable win
> turned out to be a **drop-in kernel swap** (source-outer d_innov), not the GEMM. Full arc and
> the surprises below.

Benchmarks that produced these numbers live in `bench/`: `bench_skip_backward.py` (A/B/C +
`--dp-probe`), `decompose_bwd.py` (real-model arm decomposition + `--sweep-skip`),
`attribute_batched_bwd.py`, `diagnose_compile.py`.

**Surprise 1 — the founding +161ms was ⅔ irreducible.** The Phase 4 delta
(`Bwd_gated − Bwd_vanilla = +161ms`) was assumed to be skip-*kernel* cost a GEMM could replace.
Decomposing it on the real model (`decompose_bwd.py`, L64/D512, compiled) split it cleanly:

| Component | Cost (compiled) | Replaceable? |
|---|---:|---|
| d_gate kernel (`G − Gk`, via `skip_dgate`) | **~48 ms** | yes — the GEMM's target |
| grad-propagation + d_innov (`Gk − V`) | **~95 ms** | **no** — structural gradient flow |

Only ~⅓ of the +161ms was ever GEMM-addressable. The prototype's "8ms vs 161ms" compared 8ms
against a number that was ~113ms structural cost. This matches the old `SKIP_LAYER_SKIP_ATOMIC`
diagnostic (DCE-ing d_gate recovered only ~50ms) — which had been in the record and pointed the
right way all along.

**Surprise 2 — integrating the dG GEMM made the backward worse.** Wiring the batched dG into the
model (detach gates → `skip_dgate` saves ~48ms; finalizer supplies dG) regressed compiled Bwd
from ~471ms to ~524ms. Attribution (`attribute_batched_bwd.py`) showed the batched machinery
itself is only ~30ms — so the regression wasn't the new code's arithmetic. The culprit
(`decompose_bwd.py` arm `B − Bc`): the per-layer **`dout_capture` custom op cost +91ms under
`torch.compile`** (but ~0ms eager). Inserting a custom op into every layer's forward graph blocks
Inductor fusion across the layer boundary. The ~48ms d_gate saving was real but swamped by the
+91ms capture tax → net worse.

**Surprise 3 — the "structural" 95ms is edge-bound d_innov *bandwidth*, and it's on `main`.** A
FLOP view says the skip engine only adds an elementwise `gate·dout` per edge — trivial next to 64
layers of attention+MLP. So why ~95ms? A `max_skip` sweep (`--sweep-skip 4,16,42` → 246/888/1785
edges) showed `Gk − V` scales with **edge count** (sublinear, converging to ~47µs/edge): it's
**d_innov accumulation bandwidth** — ~1785 full `(B,T,C)` tiles read-modify-written, tens of GB of
DRAM traffic with no compute to hide it, invisible to FLOP intuition. Critically this cost is on
`main` (flag-off) unchanged — the batched branch never touched d_innov (it batched only dG).

**Surprise 4 — the win we chased (GEMM) exists, but a simpler lever captures ~90% of it.** The
`--dp-probe` head-to-head (dP only, canonical scale) against main's target-outer d_innov kernel:

| dP implementation | kernel-only | vs main's A (117ms) |
|---|---:|---|
| **A** target-outer (main today) | 117 ms | — |
| **B** source-outer kernel | **12.5 ms** | −105 ms |
| **C** dP GEMM (realistic, + dout-stack build) | **5.8 ms** | −111 ms |

C beats B (refuting a prior worry that the dout-stack build would sink the GEMM — it's only
~3ms). **But both annihilate main's 117ms**; C's extra ~7ms buys the full GEMM-plus-stack
integration surface — the same class of per-layer-graph machinery that cost +91ms in the dG
attempt. **B (source-outer) is a backward-only drop-in kernel swap** — no `dout_capture`, no
forward-graph custom op — so it captures ~90% of the win at a fraction of the integration risk.

**Decision.** Abandon the batched dP/dG direction (archived, not merged). Pursue the **source-outer
d_innov kernel** as a drop-in replacement for the target-outer backward, on branch
`perf/source-outer-dinnov`. Validate in the *real compiled model* before trusting the isolated
12.5ms — Surprises 2 and 4 both show isolated kernel numbers can be overturned by
compile-interaction once integrated.

**Caveat carried forward:** all dP-probe numbers are kernel-only ceilings. The decisive test is
whether source-outer's ~12ms survives integration under `torch.compile` — a backward-only kernel
swap *should* avoid the fusion-blocking that sank dG, but that is a hypothesis to measure, not
assume.

### Phase 7 — Trustworthy decomposition + why source-outer is also blocked (final)

> **TL;DR** The definitive backward decomposition, measured by the **training-loop profiler** (not
> an isolated microbench), is **338ms = 180 base + 110 d_innov + 48 d_gate** (L64/D512/B64/B,
> Blackwell, compiled). Source-outer turned out **not** to be a cheap drop-in either: feeding it
> requires buffering every layer's dout, which costs ~94ms of backward copy bandwidth — as much as
> the d_innov it would replace. The backward is at its practical floor for the dense-DAG
> architecture; the only real lever on the 110ms d_innov is **fewer gated edges** (a quality
> tradeoff, §5.5), not a kernel.

**Two corrections to Phase 6, from later measurement.** Phase 6's numbers came from an isolated
CUDA-event microbench (`decompose_bwd.py`) that runs **~1.8× hot** vs the real training step (it
force-syncs every iteration, no cross-step overlap). Two Phase-6 claims were overturned:
- The Phase-6 split (~48ms d_gate / ~95ms d_innov) had the *ratio* right but inflated absolutes.
- Phase 6 attributed the batched dG regression's +91ms to a **forward-fusion break**. A direct
  probe (`bench/probe_dout_capture.py`, compiled, all mechanisms) showed the forward is
  **unaffected** (+0.6–2.5ms); the cost is entirely **backward-side dout-copy bandwidth**
  (+94ms `autograd_fn` … +127ms `custom_op`). Capturing L douts = ~L×34MB ≈ 2.2GB of extra
  backward writes. The mechanism was wrong; the "capture is expensive" conclusion was right.

**The trustworthy decomposition (training profiler, `train.py --profile [--profile-decomp]`).**
Three arms — vanilla (`--max-skip 0`), gated, and gated-with-`--profile-decomp` (freezes gates →
`skip_dgate` fires → the fused-skip backward skips d_gate + its innovation re-read). The `Bwd:`
profile line, L64/D512/B64, Blackwell, compiled, reproduces the §5.6 / Phase-4 baseline (V=180,
G=338) exactly — confirming the harness is faithful:

| Arm | Bwd | Isolates | Share of gated Bwd |
|---|---:|---|---:|
| V vanilla | **180 ms** | transformer base (attn+MLP+LN bwd) | 53% |
| Gk gated, d_gate off | **290 ms** | base + d_innov (dP) | — |
| G gated (full) | **338 ms** | base + d_innov + d_gate | 100% |
| → **d_innov** (`Gk − V`) | **110 ms** | per-edge `dP = gate·dout` accumulation | 33% |
| → **d_gate** (`G − Gk`) | **48 ms** | `Σ dout·innov` + the ~60GB innov re-read | 14% |

So the ~158ms skip overhead is **110ms d_innov (bandwidth-bound, dominant) + 48ms d_gate**. This is
the number §5.6's "backward-dominated" discussion should cite; correctness of the split is guarded
by `tests/gpu/test_skip_dgate.py` (freezing gates leaves dP + all non-gate grads bit-identical).

**Why source-outer is blocked too (not just the GEMM).** Phase 6 hoped source-outer was a cheap
backward-only drop-in. It isn't: source-outer's win requires **all** layers' douts resident at once
(each source streams the douts of every target that uses it), but the per-layer op only has one
layer's dout at a time during the sweep. Feeding it needs the same dout-buffering as the GEMM —
and the probe above shows that buffering costs ~94ms. So: **~94ms capture + ~12.5ms kernel ≈ 106ms
to replace the ~110ms d_innov** — no net win. Every d_innov reformulation (dG batch, dP GEMM,
source-outer) hits the same wall: **the douts must be gathered, and the gather costs as much as the
d_innov compute.** This is why the backward is at its practical floor.

**Does removing the residual bypass eliminate d_innov? No — the opposite.** A natural question
(if `dout` and `d_innov` differ because of the residual carry $\alpha_i x_{i-1}$, would the pure
gated DAG `no_residual` collapse them?). It does not. `d_innov`$_s = \sum_{i:\,s\to i}
\text{gate}_{s\to i}\cdot\text{dout}_i$ is a **gate-weighted sum over every target that consumes
source $s$** — it is not equal to any single `dout`, with or without a residual, because an
innovation feeds *many* downstream layers. The residual is the **cheap** gradient path (one scaled
add per layer); the gated edges are the **expensive** one (a full-tile `gate·dout` accumulation per
edge). `no_residual` removes the cheap path while keeping every expensive gated edge, so it makes
the backward **equal or slightly costlier per edge**, not cheaper. The d_innov cost is intrinsic to
the *gates*, not the residual. Corollary: the only lever that reduces the 110ms is **fewer gated
edges** (sparser skip pattern) — which trades away model quality (§5.5 shows sparse patterns
recover only ~50% of the dense gain). The dense-DAG backward cost is the price of dense routing.

---

### Phase 8 — What the floor claim does and does not establish (open)

> **TL;DR** "Practical floor" is scoped to the *current formulation*, not proven in general.
> Phases 4–7 tested three reformulations that all share one step — **materializing** every layer's
> dout into a contiguous buffer — and measured that step at ~94ms. What is established is that
> *this* step costs about as much as the d_innov it would feed. What is **not** established is that
> the step is necessary. Three directions remain untried; none is measured, and none should be
> cited as a result.

**The three attempts are not independent samples.** Batched dG, the dP GEMM, and source-outer look
like three shots at the problem, but Phase 7 showed they fail for the *same* reason: each needs all
L douts resident at once, and the only mechanism tried for that was a copy. Notably, source-outer's
own kernel was never the problem — its isolated cost is ~12.5ms against the ~110ms d_innov it would
replace. It is disqualified by its **feeder**, not by its arithmetic. That makes the
disqualification *conditional*: if the materialization cost goes away, source-outer returns to the
table at roughly the cost Phase 4 projected.

**What the 94ms actually measured.** `bench/probe_dout_capture.py` measured the cost of *copying*
~L×34MB ≈ 2.2GB of douts into a buffer (+94ms `autograd_fn`, +127ms `custom_op`, forward unaffected
at +0.6–2.5ms). That is copy bandwidth for one family of mechanisms. It is not a demonstration that
the douts must be copied, nor that the accumulation must be a separate pass.

**Untested directions.** Hypotheses only — reasoning about kernels without measuring is exactly what
Phase 6 got wrong (see the mechanism correction at the top of Phase 7). Listed so the claim's scope
is legible, not as a roadmap with expected wins:

1. **Reference douts in place instead of copying them.** The *forward* layer-fused kernel already
   reaches its S sources through a pointer-of-pointers — an `(S,)` int64 tensor of base addresses —
   rather than gathering them (§4, and the `--fused-layer-kernel` design). Whether the same applies
   on the backward is a question about **autograd tensor lifetimes** (retaining L douts costs
   ~2.2GB of residency) rather than about bandwidth. If the douts can be kept alive and addressed
   in place, the 94ms becomes a *memory* cost rather than a *time* cost — and directly unblocks
   source-outer.
2. **Fuse the accumulation into the block backward.** Phase 7 characterizes the 110ms as bandwidth
   with *no compute to hide it*. But the attention/MLP backward at the same layer is compute-heavy
   and already has `dout_i` resident. Fusing the gate-weighted scatter into that kernel would
   overlap the traffic with existing compute instead of adding a separate bandwidth-bound pass.
   This is the "better GPU utilization" angle, and it is orthogonal to the materialization question.
3. **Reduced-precision accumulation.** fp8 innovation storage cut the *forward* aggregation kernel
   ~42% purely by halving read volume (§5.6). The backward `dP = gate·dout` accumulation is the
   analogous bandwidth-bound read-modify-write, and it currently runs at full precision. Phase 4
   listed "fp32-accurate in-register dP accumulation" as a source-outer *advantage*, which shows
   precision is a live design dimension here, not a fixed constraint.

**Track record.** The "backward is at its practical floor" claim was asserted before Phase 4,
**disproven** there (see the note above Phase 4), and re-established in Phase 7 on much better
evidence. It has been wrong once. That is an argument for stating the measurements and letting them
carry the conclusion, rather than asserting the conclusion directly.

**Consequence for the paper.** §5.6 should report the decomposition (338 = 180 + 110 + 48) and the
~94ms capture probe, state that no reformulation *we tried* nets a win, and decline the universal
claim. The paragraph's actual job is to motivate **fewer skip edges** as the demonstrated lever —
which the measurements support outright, and which §5.5 quantifies. The specific ideas above should
stay in this document: naming them in the paper invites "so why didn't you try it?" without
strengthening the argument.

---

### Phase 9 — Forward path: what is left to try (open, NOT MEASURED)

> **TL;DR** The forward *kernel* is done — 93.9% memory throughput at ~1.45 TB/s, nothing left to win
> inside it. Two smaller things remain. **Neither is measured.** The numbers below are arithmetic from
> known tensor sizes, not benchmarks — do not cite them as results.

#### Worth evaluating

| # | Candidate | What it removes | Helps where | Risk | Order |
|---|---|---|---|---|---|
| 1 | Fold the per-layer `x.clone()` into the kernel | ~2 of ~12 tensor-units of traffic per layer | **All batch sizes, training included** | Low — self-contained kernel-arg change | **First** |
| 2 | Contiguous innovation pool, fp8 inference only | 64 pinned allocs + 64 H2D transfers per forward | B=1 single-stream inference only | Medium — free only if the fp8 cast destination can be redirected | Second |

**Ruled out:** rewriting the accumulation as a matmul, and a contiguous pool in *training* — it adds
bytes exactly where they cost most, and re-opens the V10/V11 autograd problem (section 3, Phase 2).

#### Item 1 — fold the `x.clone()` into the kernel

`model.py:368` does `out = x.clone()`, and the kernel then re-reads `out` as its accumulator. Passing
`X_ptr` as its own kernel argument and allocating `torch.empty_like(x)` folds that copy into the load
the kernel already performs, so the clone's read+write disappears — roughly 2 tensor-units out of ~12
at S=8. The clone exists so `out` cannot alias `x`; a fresh buffer preserves that.

This is the **only forward item that helps at training batch sizes**, because it removes bytes rather
than host time. Unverified: the clone sits inside the custom op, so it is eager and invisible to
Inductor, but it has not been confirmed to appear as its own copy kernel.

#### Item 2 — contiguous innovation pool (inference only)

Before each layer's kernel can launch, the CPU does: S x `data_ptr()` calls, one pinned host alloc
plus a list->tensor build, one H2D transfer, and S+1 `.contiguous()` dispatches
(`model.py:351-362`). At L=64 that is 64 pinned allocations and 64 H2D transfers per forward. A
contiguous pool collapses all of it to one tensor argument plus a stride, since the source indices
are already a permanent device buffer (`_layer_sources_idx_{i}`).

Whether that matters depends entirely on batch size (D=512, T=512, bf16, S=8; kernel moves S+1 reads
plus one write, ~10 tensor-units):

| | one tensor | kernel bytes/layer | GPU time @1.45 TB/s | host prep |
|---|---:|---:|---:|---:|
| B=64 | 33.5 MB | 335 MB | ~230 us | fixed |
| B=1 | 0.5 MB | 5.2 MB | ~3.6 us | fixed |

At B=64 the CPU runs ahead of the launch queue and the prep is invisible. At B=1 it plausibly exceeds
the GPU work outright — consistent with the already-measured "launch-bound at B=1", and with fp8
being a **-2% loss** there (halving bytes on a kernel waiting for the host buys nothing).

**The catch.** Today `innov_pool[i] = innovation` (`model.py:1089`) is a dict insert holding a
reference — free. A real pool means writing into a slice: +2 tensor-units per layer. That is ~+0.7 us
at B=1 (worth it) but **+20% bytes at B=64** on a kernel already at roofline (not worth it). Hence
inference-only.

**Where it is free.** At fp8 inference — the default — `model.py:1089` already casts to a fresh
tensor, and Inductor fuses that cast into the innovation-add epilogue. Redirecting that **existing**
write into a pool slice is the same bytes to a different address. Inference also runs under
`no_grad`, so the V10/V11 gradient failure does not apply.

#### Ruled out — "make the accumulation a matmul"

Gates are scalars per edge (`gates.dim() == 1`, `model.py:360`), so as a GEMM the op is
`(1 x S) @ (S x B*T*C)` — M=1. That is a GEMV: ~2 FLOPs per element loaded, memory-bound by
construction, reading exactly the bytes the current loop at `model.py:269-275` already reads. No win
is available on a kernel at 94% of peak.

The version that *would* win is `(L x S) @ (S x B*T*C)`, which loads the pool once and reuses it
across all L consuming layers. It is structurally impossible here: `innov_i` does not exist until
layer *i* has run, and layer *i* consumes the output of the row above it, so the matrix can never be
resident before the rows are computed. **The blocker is the sequential layer dependency, not the
kernel.**

#### How to evaluate

1. **One nsys timeline at B=1** (section 9, Step 2 procedure), gated inference — answers both items.
   Look for (a) gaps *between* consecutive `fused_skip_fwd_layer_kernel` launches, which confirm or
   kill item 2, and (b) whether a standalone copy kernel appears per layer, which sizes item 1.
2. **Item 1**, if that copy kernel is real: kernel-arg change, then an `evaluate.py --time-forward`
   A/B. Expect a win at every batch size.
3. **Item 2**, only if step 1 shows real host gaps: prototype the fp8 redirect and A/B across the
   B=1/8/32/64 sweep already used for the fp8 table. Expect a win at B=1 that *shrinks* with batch —
   the opposite shape from fp8's curve. A win at B=64 would mean this cost model is wrong.

---

## 5. Key Constraints & Invariants

These constraints are documented in [project_invariants.md](project_invariants.md) and must be respected by all kernel changes:

1. **3D Shape Invariant**: All kernel outputs must be reshaped to `(B, T, C)` before returning to PyTorch. The Triton kernel operates on flattened `(B*T, C)` internally, but `forward()` must return 3D to ensure `grad_out` has the correct shape in the backward pass.

2. **BLOCK_SIZE Initialization**: `self.BLOCK_SIZE = triton.next_power_of_2(config.n_embd)` must be pre-computed during model construction.

3. **Relative Source Indices**: Buffer `_layer_sources_idx_{i}` must contain relative indices `0..S-1`, not absolute layer indices. Using absolute indices causes Illegal Memory Access.

4. **Padding Safety**: Padded innovation slots reuse the base `x` pointer and are multiplied by zero-valued gates. This is safe because the gate values are post-softplus weights (always non-negative), and padding slots get exactly `0.0`.

5. **Autograd Split**: Forward pass uses Triton (fused accumulation). Backward pass uses Triton backward kernel via `torch.library.custom_op` with `register_fake` to maintain full `torch.compile` compatibility.

---

## 6. Profiling Guide

### Collecting Baseline Metrics

Run with the `--profile` flag to get per-step CUDA event timings:

```bash
python train.py --profile --max-steps 200 --compile \
    --n-layer 32 --n-embd 512 --max-skip 21 \
    --gate-type scalar --shock-init 0.5 \
    --gates-lr-multiplier 50 --learnable-residual --init-residual-scale 0.5 \
    --batch-size 64
```
(Recipe matches the L32 D=512 gated row in `eval_results.md`; adjust depth / width / max-skip to profile other configs.)

The Step 100 profile log will print:
```
[Step 100 Profile] Data: {ms} | Fwd: {ms} | Bwd: {ms} | Opt: {ms} | Total: {ms}
```

### Interpreting Results

- **Fwd**: Should be dominated by attention + MLP compute. The skip-gate Triton kernel should be a small fraction (<10%) of forward time.
- **Bwd**: The backward kernel uses `atomic_add` for gate gradients, which can serialize under high contention. If Bwd is disproportionately large, the backward kernel block sizes may need tuning.
- **Data**: Should be <5ms. If higher, the DataLoader is the bottleneck.
- **Opt**: AdamW step. Should be constant regardless of kernel tuning.

### Key Metric: `it/sec`

The tqdm progress bar reports iterations per second. Historical targets:

| Config | Baseline (no gates) | With Gates (target / main) |
| :--- | :--- | :--- |
| L16 / emb128 / skip8 | - | Measured by `test_triton.py` bench |
| L32 / emb256 / skip16 | ~8.0 it/sec | ~7.5 it/sec |
| L64 / emb256 / skip48 | - | - |
| L96 / emb256 / skip48 | `7.25 it/sec` (137ms/step) | `~4.1 - 4.7 it/sec` (213ms/step) |

> **Note**: The historical numbers for smaller configurations were collected on earlier hardware. The L96 models have been explicitly benchmarked natively on the Blackwell 188 SM architecture where `~4.0 it/sec` represented the unoptimized PyTorch `main` integration, and `4.70 it/sec` (213ms core step time) reflects the heavily optimized `Super-Fusion` Triton GPU bounds natively using `BF16` memory scaling.

---

## 7. Performance Log

| Date | Event | Hardware | Config | Fwd (ms) | Bwd (ms) | Total (ms) | it/sec | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pre-2026 | Naive loop | H100-class | L64/S62 | ~525 | - | - | <2.0 | 5,856 kernel launches |
| Pre-2026 | Einsum stack | H100-class | L64/S62 | - | - | - | ~4.5 | `torch.stack` 130MB/layer |
| Pre-2026 | Unbind+addcmul | H100-class | L32/S31 | - | - | - | ~7.5 | CPU fallback path |
| Pre-2026 | Hybrid V12.5 | H100-class | L32/S31 | <30 | very slow | - | <3.0 | Triton fwd + PyTorch bwd; bwd bottleneck |
| Apr 2026 | Super-Fusion V13 | H100-class | L32/S31 | <30 | ~60 | - | ~4.0 | Triton fwd+bwd; chunk-8 + signature pad |
| Apr 2026 | PyTorch Fallback | **Blackwell 188SM** | L96/S48 | - | - | - | ~4.0 | Evaluated on `main` branch directly. |
| Apr 2026 | Baseline (no gates) | **Blackwell 188SM** | L96 | ~42.0 | ~84.8 | ~136.7 | ~7.25 | Standard vanilla transformer without skips. |
| Apr 2026 | + Static Chunk-8 | **Blackwell 188SM** | L96/S48 | ~53.0 | ~150.8 | ~214.4 | ~4.07 | Replaced dynamic autotune to eliminate buffer corruption. |
| Apr 2026 | + BF16 Native (Step 2) | **Blackwell 188SM** | L96/S48 | ~52.8 | ~128.1 | ~213.5 | ~4.70 | Eliminated `zeros_like` allocation and reduced VRAM loads to half bandwidth via `dout.dtype`. Core step runs ~4.7 it/sec (tqdm reports ~4.1 it/s natively with dataloader drops). |
| May 2026 | Micro-dispatch (current) | **A100** | L64/D512/S=42+emb-gate | ~183 | ~1221 | ~1433 | ~0.70 | Bwd/Fwd ratio 6.7× vs 2.4× on Blackwell. Fwd scales ~3.5× slower (108 vs 188 SMs + D=512 vs D=256). Bwd scales ~9.5× slower — consistent with `dout` (32MB at D=512) evicting from A100 L2 between the 2688 sequential kernel launches, forcing ~86GB of redundant HBM re-reads per backward pass. On Blackwell with D=256, `dout`=16MB is more likely to stay resident. **Key implication**: a persistent per-layer backward kernel (load `dout` once, iterate all S sources) would help A100 far more than Blackwell. |
| Jun 2026 | Pure gated DAG (no-residual) | **Blackwell 188SM** | L64/D512/S=43+emb-gate | ~136 | ~328 | ~464 | ~2.16 | Bwd/Fwd ratio 2.41× — matches L96/D256 Blackwell ratio (2.43×), confirming D512 dout (32MB) stays resident in Blackwell L2 despite 2× larger embedding vs D256. No perf penalty vs residual runs at this config. First Blackwell measurement at D512. ms/step derived from fwd+bwd profile sum (not wall-clock). |
| Jun 2026 | Three-way baseline: Vanilla D=512 | **Blackwell 188SM** | L64/D512, compile, B=64 | ~94 | ~180 | ~379 | ~2.64 | Wall-clock excluding eval pauses. Bwd/Fwd 1.91×. Profiled fwd+bwd+opt=292ms; ~87ms additional per-step overhead (Python/CUDA scheduling). |
| Jun 2026 | Three-way baseline: Gated D=512 (confirmed) | **Blackwell 188SM** | L64/D512/S=43+emb-gate, compile, B=64 | ~139 | ~339 | ~627 | ~1.60 | Wall-clock; Bwd/Fwd 2.44×. Skip backward adds +159ms vs vanilla (+88%); forward adds +45ms (+48%). ~44ms extra wall-clock overhead vs vanilla — likely 64 compile-mode graph breaks. Gated is 8% faster per step than D=768. Supersedes the ~2.16/~464ms row above (different methodology). |
| Jun 2026 | Three-way baseline: Vanilla D=768 | **Blackwell 188SM** | L64/D768, compile, B=64 | ~262 | ~309 | ~680 | ~1.47 | Wall-clock; Bwd/Fwd 1.18×. Large D makes tensor-core matmuls dominate both passes symmetrically. D=768 fwd is 2.79× D=512 fwd; bwd only 1.72× — large matmuls efficient in both directions. |
| Jun 2026 | BT sweep (SKIP_LAYER_BT=8/16/32, warps=4/8) | **Blackwell 188SM** | L64/D256/skip=42, compile, B=64 | ~77 | ~159–165 | — | ~3.15 | All configs within noise. BT=32/warps=4 marginally slower (165ms bwd). Tile shape ruled out as a lever — bottleneck is the serial S-source inner loop dependency chain, not per-program token parallelism. See Phase 2 Option 1 table in §4. |

---

## 8. Theoretical vs. Empirical FLOPs Analysis

A critical analysis comparing the standard baseline Transformer to the Transformer-Graph (Skip-Gate) variant reveals that the execution bottleneck definitively stems from memory bandwidth rather than computational load.

### Theoretical Compute (FLOPs) Overhead
For a standard Transformer layer (Forward + Backward compute), dense matrix multiplications approximate **~72 * C² FLOPs** per token/layer. At `C=256`, this equates to ~4.71M FLOPs per token per layer.

The mathematical operations intrinsically added by the skip-gate arithmetic include:
* **Forward Pass**: `x += gate * innov` (2 FLOPs per source).
* **Backward Pass**: `d_innov` (1 FLOP) and `d_gate` reduction (2 FLOPs).
* **Total Added**: `5 * C * S` FLOPs per token/layer. 

At the current paper config (L96, `--max-skip 64`), the gates add roughly `5 · C · S` ≈ **82k FLOPs** per token/layer (at `C=256`). Algorithmically, the Transformer-Graph architecture computes roughly **1-2% more operations** than the vanilla baseline. (See `params.py` for the canonical scalar-count calculation: ~4,065 added parameters at L96 S=64, under 0.005% of the base model.)

### Empirical Hardware Throughput (TFLOPs/s)
Despite adding `<1.5%` extra compute, the variant steps at ~213ms compared to the baseline's ~137ms. 

Evaluating this against roughly ~7.4 TFLOPs of core operations per batched iteration (`B*T=16384`):
* **Baseline Utilization**: ~54.2 hardware TFLOPs/s.
* **Variant Utilization**: ~35.1 hardware TFLOPs/s.

### Conclusion: Memory Bandwidth Dominance (under investigation)

> [!IMPORTANT]
> The "memory bandwidth dominance" framing below is the **arithmetic-intensity
> upper-bound** argument: the skip operation has ~2 FLOPs per byte read, so
> *if* bandwidth-bound it could not run faster than bandwidth allows. But that
> argument doesn't say we *are* hitting the bandwidth ceiling.
>
> A three-way wall-clock comparison (Jun 2026, §4) showed the gated backward
> adds +159ms over vanilla D=512 backward (+88%), while the forward adds only
> +45ms (+48%). The Bwd/Fwd ratio jumps from 1.91× (vanilla) to 2.44× (gated)
> — an asymmetry inconsistent with a pure bandwidth bottleneck, which would
> scale forward and backward overhead proportionally. The leading hypothesis is
> serial accumulation latency in the inner kernel loop (see §4 Phase 2).
>
> The training-scale fp8 A/B that would definitively rule bandwidth in or out
> has not yet run due to a backward-pass crash in `experimental/fp8-innov`.
> The fix is described in §4 Phase 1. The "bandwidth-bound" claim remains
> **plausible but unlikely to be the sole contributor** given the Bwd/Fwd
> divergence.

The original framing: the 35% reduction in overall iterations-per-second is consistent with memory-bandwidth starvation. While the Tensor Cores easily handle the math, the GPU is hypothesized to stall on ~9 GB of GDDR7 memory writes for scattering `d_innovation` and accumulating `d_gate` across 48 non-contiguous target layers. The architecture secures a ~3% val-loss improvement on WikiText-103 pretraining at an estimated `<1.5%` computational tax and an empirical wall-clock penalty whose exact attribution to bandwidth vs other factors is the subject of ongoing investigation.

---

---

## 9. Settling bound-ness definitively (standing roofline procedure)

> [!IMPORTANT]
> This project has re-argued "bandwidth-bound vs compute-bound" for nearly every
> perf-hopeful change, and kept flip-flopping, because every method used was
> **inferential** — subtraction attribution (gated − vanilla), isolated memcpy
> benches, the fp8 A/B — each a proxy that can be read two ways. This section is
> the standing rule that ends the debate: **do not infer the bottleneck — ask the
> GPU which resource is saturated.** Nsight Compute's *Speed Of Light* section
> reports, for one kernel, both ceilings at once.

### It is not a binary — there are three outcomes

The bandwidth-vs-compute dichotomy is a false choice; the third outcome is the one
the proxy methods cannot see, and is the most likely answer for the skip kernels
(serial per-source inner loop, 64 per-layer launches, per-layer pointer builds):

| Memory Throughput | Compute (SM) Throughput | Verdict | Real lever |
|---|---|---|---|
| high (≳70% peak) | low | **DRAM-bandwidth-bound** | fewer/smaller bytes (fp8/int8) — but the fp8 forward A/B (§4) already came back flat, so this is *unlikely* for the forward |
| low | high (≳70% peak) | **compute-bound** | cheaper per-element math (fewer converts, simpler gate) |
| **low** | **low** | **latency / occupancy / overhead-bound** | fuse launches, cut `_build_ptr_tensor` host cost, restructure the serial S-loop — *no byte- or FLOP-reduction helps* |

A fp8-vs-bf16 proxy will read the third case as "not bandwidth-bound" and tempt the
wrong conclusion "so it's compute-bound." Speed Of Light shows all three because it
prints both numbers.

Both steps are wrapped in **`bench/profile_skip_bound.py`** (real gated checkpoint by
default; parses the ncu metrics into a verdict; falls back to nsys on `ERR_NVGPUCTRPERM`).
The raw commands below are what it runs, kept here for eyeballing and manual tweaks.

### Step 1 — classify the kernel (ncu Speed Of Light, in the real compiled run)

`ncu` profiles the kernel *as it runs in the real process*, so it avoids the
isolated-bench trap. Profile a **gated** checkpoint (so the skip kernel actually
fires), bf16 (flag off — the default kernel's roofline is what settles the standing
question):

```bash
CKPT=checkpoints/<gated_D512_run>/latest.pt
ncu --target-processes all \
    -k "regex:fused_skip_fwd_layer" \      # matches the Triton kernel (may carry a hash suffix)
    -s 300 -c 10 \                          # skip past torch.compile+warmup, average 10 steady-state launches
    --section SpeedOfLight \
    python evaluate.py --checkpoint "$CKPT" \
        --time-forward --time-batch 64 --time-warmup 20 --time-iters 5 --compile
```

Read off **"Compute (SM) Throughput"** and **"Memory Throughput"** (both % of peak)
and apply the table above. Compact, scriptable variant (numbers only, no GUI):

```bash
ncu --target-processes all -k "regex:fused_skip_fwd_layer" -s 300 -c 10 \
    --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum \
    python evaluate.py --checkpoint "$CKPT" --time-forward --time-batch 64 \
        --time-warmup 20 --time-iters 5 --compile
```

For the backward kernel, repeat with `-k "regex:fused_skip_bwd_layer"` and a training
step (`train.py --profile …`) so the backward actually runs — this settles the
Phase 7 d_innov question by the same direct method.

### Step 2 — if "neither" (both low), find where the time lives (nsys timeline)

Speed Of Light classifies the *kernel*; but the forward skip overhead (~+45ms, §5.6)
is split between the kernel and the orchestration around it (64 per-layer fp8 casts,
pointer-list builds, launches). If Step 1 says "latency/overhead-bound," confirm
whether the time is even *inside* the kernel:

```bash
nsys profile -o skip_fwd_timeline --trace cuda --force-overwrite true \
    python evaluate.py --checkpoint "$CKPT" --time-forward --time-batch 64 \
        --time-warmup 12 --time-iters 5 --compile
nsys stats --report cuda_gpu_kern_sum skip_fwd_timeline.nsys-rep | head -30
```

- `fused_skip_fwd_layer_kernel` dominates GPU time → cost is in-kernel; Step 1's verdict stands.
- fp8-cast kernels / inter-launch gaps dominate → cost is **orchestration**, and no kernel-internal change helps (fuse the cast into the kernel, or cut launches).

### Caveat — HW counters on Colab

`ncu` needs GPU perf-counter access. On restricted / root-less Colab you may hit
`ERR_NVGPUCTRPERM`. Fixes: run where you can `sudo ncu`, or set
`NVreg_RestrictProfilingToAdminUsers=0` on the driver. If neither is possible, `nsys`
(timeline, no counters) always works and, combined with the fp8 A/B logic (§4),
distinguishes "bandwidth-bound" (fp8 would have helped) from "not" (it didn't) — a
weaker but still-usable substitute until a counter-capable box is available.

**Status:** procedure defined and run (2026-07, Blackwell). Speed-Of-Light on
`fused_skip_fwd_layer_kernel` (compiled, B=64): **93.9% memory / 12.7% compute →
DRAM-bandwidth-bound**, vindicating Phase 4's "~85% of peak" (it's 94%). The proxy-based
"not bandwidth-bound" reading (from the fp8 non-test) was overturned by this direct
measurement — see §4's fp8 note for the corrected story and the fp8 batch-sweep it enabled.

---

*Last meaningful update: Sep 2026 (Phase 9 opened: forward host overhead + contiguous-pool question — hypothesis only, unmeasured; section 3 Phase 2 annotated with the recovered V10/V11 autograd mechanism). Prior: Jul 2026 (§9 roofline run: forward 94% bandwidth-bound; §4 fp8 corrected — the "flat" was a non-test; fp8 is a +15–18% batched-inference win, now the inference default). Prior: Jun 2026 (Phase 1 fp8 abandoned; BT tile sweep — flat).*
*Historical sections (V12.5 hybrid, Super-Fusion Chunk-8) preserved as chronology.*
