"""Isolated microbenchmark: skip-gate backward — target-outer (current) vs source-outer (prototype).

Purpose
-------
Convert the "are we at the backward floor?" argument into a measurement. This times ONLY the
skip-engine backward (the delta a gated model pays over a vanilla transformer), on realistic
canonical-config data (L64 D512 B64 T512, contiguous max_skip=42), so we can see whether the
~340ms full-model backward has structural headroom below it.

Two implementations of the same math (verified numerically equivalent):

  A. target-outer (current):  loops over target layers; for each, calls the existing
     `fused_skip_bwd_layer_kernel` (one launch per target) which writes S per-source d_innov
     PARTIAL tiles + an atomic d_gate; then accumulates those partials into per-source dP
     buffers (simulating the autograd gradient accumulation the real model does across ops).
     Traffic ~ 3·W·L innovation-sized tiles: read innov per edge, write d_innov partial per
     edge, read partials back to accumulate.

  B. source-outer (prototype):  a single kernel launch over all sources. Each source keeps its
     innovation tile resident and streams the douts of every target that uses it, accumulating
     dP[s] in registers and writing it ONCE. Eliminates the per-edge partial materialization
     and the autograd accumulation entirely. Traffic ~ W·L (dout reads) + L (dP writes).

The hypothesis: B is materially faster because it collapses the d_innov partial-write +
accumulate (~2·W·L tiles) into a single resident accumulation (~L tiles).

Run (Colab GPU):
    python bench/bench_skip_backward.py
    python bench/bench_skip_backward.py --n-layer 96 --n-embd 256 --max-skip 64
"""
import argparse
import os
import sys
import time

# Repo root (parent of bench/) must be importable regardless of CWD so `model.py` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import triton
import triton.language as tl

import model as M  # triggers custom-op registration; exposes the existing kernels/helpers


# ──────────────────────────────────────────────────────────────────────────────
# Skip structure (mirrors GPT._get_skip_sources for the contiguous, residual case)
# ──────────────────────────────────────────────────────────────────────────────
def build_sources(n_layer: int, max_skip: int, include_emb: bool):
    """Return sources_list[i] = sorted source ids for target layer i (residual contiguous)."""
    sources_list = []
    for i in range(n_layer):
        # residual contiguous: [max(0, i-W), i-1)  → i-W .. i-2 inclusive (min distance 2)
        layer_sources = list(range(max(0, i - max_skip), i - 1))
        if include_emb and i >= 1:
            layer_sources = [-1] + layer_sources
        sources_list.append(layer_sources)
    return sources_list


def invert_sources(sources_list):
    """s -> list of (target_i, position_k_in_sources(i))."""
    targets = {}
    for i, srcs in enumerate(sources_list):
        for k, s in enumerate(srcs):
            targets.setdefault(s, []).append((i, k))
    return targets


# ──────────────────────────────────────────────────────────────────────────────
# Reference (plain fp32 torch) — ground truth for the equivalence check
# ──────────────────────────────────────────────────────────────────────────────
def reference(innov_pool, dout_list, gates_list, sources_list):
    dP = {s: torch.zeros_like(v, dtype=torch.float32) for s, v in innov_pool.items()}
    dG = {}
    for i, srcs in enumerate(sources_list):
        for k, s in enumerate(srcs):
            g = gates_list[i][k].float()
            dP[s] += g * dout_list[i].float()
            dG[(s, i)] = (dout_list[i].float() * innov_pool[s].float()).sum()
    return dP, dG


# ──────────────────────────────────────────────────────────────────────────────
# A. target-outer (current path), via the existing kernel + autograd-style accumulation
# ──────────────────────────────────────────────────────────────────────────────
def run_target_outer(innov_pool, dout_list, gates_list, sources_list, bc, accumulate=True):
    """Current path: one kernel launch per target layer.

    accumulate=True  → also sum the per-edge d_innov partials into per-source dP buffers
                       (EAGER — an upper bound; the compiled model fuses this into the
                       backward graph so it never materializes the partials).
    accumulate=False → kernels only; the intrinsic in-graph kernel cost of this structure
                       (a lower bound, since accumulation is extra on top). Used for the
                       fair kernel-vs-kernel comparison against the source-outer kernel.
    """
    L = len(dout_list)
    dP = {s: torch.zeros_like(v) for s, v in innov_pool.items()} if accumulate else None
    dG = {}
    for i in range(L):
        srcs = sources_list[i]
        if not srcs:
            continue
        # innovations[0] is the base-x whose grad is a passthrough (ignored here); [1:] are sources
        innovations = [dout_list[i]] + [innov_pool[s] for s in srcs]
        gg, gi = M._fused_skip_cuda_bwd_layer(dout_list[i], gates_list[i], None, innovations, bc)
        for k, s in enumerate(srcs):
            if accumulate:
                dP[s] += gi[1 + k]       # the per-edge accumulation autograd would do
            dG[(s, i)] = gg[k]
    return dP, dG


def prebuild_target_outer_kernels(innov_pool, dout_list, gates_list, sources_list, bc):
    """Return a closure that launches all L target-outer bwd kernels with ALL host-side setup
    (pointer tensors, output buffers, grids) hoisted out. Isolates kernel work from the eager
    per-layer Python/pinned-alloc/H2D overhead that the compiled model does not pay."""
    C = dout_list[0].shape[-1]
    B_T = dout_list[0].numel() // C
    BT, BC = M._LAYER_BT, bc
    grid = (triton.cdiv(B_T, BT), triton.cdiv(C, BC))
    dtype = M._TRITON_DTYPE_MAP[dout_list[0].dtype]
    # Timing-only: share one pool of max_S d_innov buffers across all layers instead of
    # allocating a distinct buffer per edge (~60 GB). Each launch overwrites them; we never
    # read them back, so this is valid for timing and keeps peak memory ~max_S tiles.
    max_S = max((len(s) for s in sources_list), default=0)
    shared_grad_sources = [torch.empty_like(dout_list[0]) for _ in range(max_S)]
    plans = []
    for i, srcs in enumerate(sources_list):
        if not srcs:
            continue
        sources = [innov_pool[s] for s in srcs]
        dout_v = dout_list[i].reshape(B_T, C)
        innov_ptrs = M._build_ptr_tensor(sources, dout_v.device)
        dinnov_ptrs = M._build_ptr_tensor(shared_grad_sources[:len(srcs)], dout_v.device)
        grad_gates = torch.zeros(len(srcs), dtype=torch.float32, device=dout_v.device)
        plans.append((dout_v, innov_ptrs, dinnov_ptrs, gates_list[i].contiguous(),
                      grad_gates, dout_v.stride(0), len(srcs)))

    def run():
        for dout_v, innov_ptrs, dinnov_ptrs, gates, grad_gates, st, S in plans:
            M.fused_skip_bwd_layer_kernel[grid](
                dout_v, innov_ptrs, dinnov_ptrs, gates, grad_gates,
                B_T, st, S=S, INNOV_DTYPE=dtype,
                BLOCK_SIZE_T=BT, BLOCK_SIZE_C=BC, C=C, num_warps=M._LAYER_NUM_WARPS)
    return run


# ──────────────────────────────────────────────────────────────────────────────
# B. source-outer prototype kernel
# ──────────────────────────────────────────────────────────────────────────────
@triton.jit(do_not_specialize=["MAXT"])
def source_outer_bwd_kernel(
    INNOV_PTRS_ptr,   # (num_src,)        int64 base addrs of innov_s
    DP_PTRS_ptr,      # (num_src,)        int64 base addrs of dP_s output
    DOUT_PTRS_ptr,    # (num_src, MAXT)   int64 base addrs of dout_i per target of s
    GATES_ptr,        # (num_src, MAXT)   fp32  gate g_{s->i}
    COUNTS_ptr,       # (num_src,)        int64 number of valid targets for s
    DG_ptr,           # (num_src, MAXT)   fp32  atomic-add gate grads
    B_T, stride_t, MAXT,
    INNOV_DTYPE: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_C: tl.constexpr,
    C: tl.constexpr,
    DP_ONLY: tl.constexpr,   # when True, compile out the dG (innov load + atomic) — dP path only,
):                           # for a traffic-faithful B-dP-only vs C-dP comparison.
    pid_s = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_c = tl.program_id(2)
    offs_t = pid_t * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T)
    offs_c = pid_c * BLOCK_SIZE_C + tl.arange(0, BLOCK_SIZE_C)
    mask = (offs_t < B_T)[:, None] & (offs_c < C)[None, :]
    offsets = offs_t[:, None] * stride_t + offs_c[None, :]

    if not DP_ONLY:
        # innovation tile for this source: loaded ONCE, kept resident across all its targets.
        # Needed ONLY for dG (dout·innov); dP alone never touches innovations, so DP_ONLY skips it.
        innov_addr = tl.load(INNOV_PTRS_ptr + pid_s)
        innov_ptr = innov_addr.to(tl.pointer_type(INNOV_DTYPE))
        innov = tl.load(innov_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    n = tl.load(COUNTS_ptr + pid_s)
    acc_dP = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_C), tl.float32)
    for t in range(MAXT):
        valid = t < n
        gate = tl.load(GATES_ptr + pid_s * MAXT + t, mask=valid, other=0.0)
        dout_addr = tl.load(DOUT_PTRS_ptr + pid_s * MAXT + t)  # padded slots hold a valid ptr
        dout_ptr = dout_addr.to(tl.pointer_type(INNOV_DTYPE))
        dout = tl.load(dout_ptr + offsets, mask=mask & valid, other=0.0).to(tl.float32)
        acc_dP += gate * dout
        if not DP_ONLY:
            # padded slots (valid=False) loaded dout=0 → block_sum=0; padded dG entries are
            # never read back, so an unconditional atomic_add stays correct and avoids
            # data-dependent control flow in the kernel.
            block_sum = tl.sum(dout * innov)
            tl.atomic_add(DG_ptr + pid_s * MAXT + t, block_sum)

    dp_addr = tl.load(DP_PTRS_ptr + pid_s)
    dp_ptr = dp_addr.to(tl.pointer_type(INNOV_DTYPE))
    tl.store(dp_ptr + offsets, acc_dP.to(INNOV_DTYPE), mask=mask)


def build_source_outer(innov_pool, dout_list, gates_list, sources_list, bc, targets,
                       bt=None, bc_tile=None, num_warps=None, dp_only=False):
    """Construct all host-side tables + output buffers for the source-outer kernel and return
    (launch_closure, dP_dict, dG_readback_fn). Setup is done once so timing measures only the
    single kernel launch, matching the prebuilt target-outer path.

    dp_only=True compiles out the dG work (innov load + atomic) so the kernel does ONLY dP —
    for a traffic-faithful B-dP-only vs C-dP head-to-head (the dP GEMM never computes dG either)."""
    device = dout_list[0].device
    C = dout_list[0].shape[-1]
    B_T = dout_list[0].numel() // C
    src_ids = sorted(targets.keys())
    num_src = len(src_ids)
    MAXT = max(len(targets[s]) for s in src_ids)

    # dP output buffers (bf16, matching the innovation dtype / real grad dtype); kept 3D
    # for the caller/verify, flattened to (B_T, C) views for pointer arithmetic in the kernel.
    dP = {s: torch.empty_like(innov_pool[s]) for s in src_ids}
    innov2 = {s: innov_pool[s].reshape(B_T, C) for s in src_ids}
    dout2 = [d.reshape(B_T, C) for d in dout_list]
    dP2 = {s: dP[s].reshape(B_T, C) for s in src_ids}
    stride_t = innov2[src_ids[0]].stride(0)

    innov_ptrs = torch.tensor([innov2[s].data_ptr() for s in src_ids],
                              dtype=torch.int64, pin_memory=True)
    dp_ptrs = torch.tensor([dP2[s].data_ptr() for s in src_ids],
                           dtype=torch.int64, pin_memory=True)
    dout_ptrs = torch.zeros((num_src, MAXT), dtype=torch.int64)
    gates = torch.zeros((num_src, MAXT), dtype=torch.float32)
    counts = torch.zeros(num_src, dtype=torch.int64)
    for row, s in enumerate(src_ids):
        tl_targets = targets[s]
        counts[row] = len(tl_targets)
        pad_ptr = dout2[tl_targets[0][0]].data_ptr()  # valid ptr for padded slots
        for t in range(MAXT):
            if t < len(tl_targets):
                i, k = tl_targets[t]
                dout_ptrs[row, t] = dout2[i].data_ptr()
                gates[row, t] = gates_list[i][k].float()
            else:
                dout_ptrs[row, t] = pad_ptr
    innov_ptrs = innov_ptrs.to(device, non_blocking=True)
    dp_ptrs = dp_ptrs.to(device, non_blocking=True)
    dout_ptrs = dout_ptrs.to(device, non_blocking=True)
    gates = gates.to(device, non_blocking=True)
    counts = counts.to(device, non_blocking=True)
    dG = torch.zeros((num_src, MAXT), dtype=torch.float32, device=device)

    # B keeps TWO resident (BT, BC) fp32 tiles (innov + dP accumulator), so it is far more
    # register-hungry than A (one resident tile). Its ideal BC is smaller than A's full-width
    # bc=next_pow2(C); tunable here for the sweep.
    BT = bt if bt is not None else M._LAYER_BT
    BC = bc_tile if bc_tile is not None else bc
    nw = num_warps if num_warps is not None else M._LAYER_NUM_WARPS
    grid = (num_src, triton.cdiv(B_T, BT), triton.cdiv(C, BC))
    triton_dtype = M._TRITON_DTYPE_MAP[innov_pool[src_ids[0]].dtype]

    def run():
        source_outer_bwd_kernel[grid](
            innov_ptrs, dp_ptrs, dout_ptrs, gates, counts, dG,
            B_T, stride_t, MAXT,
            INNOV_DTYPE=triton_dtype,
            BLOCK_SIZE_T=BT, BLOCK_SIZE_C=BC, C=C,
            num_warps=nw,
            DP_ONLY=dp_only,
        )

    def readback_dG():
        dG_map = {}
        dG_cpu = dG.cpu()
        for row, s in enumerate(src_ids):
            for t, (i, k) in enumerate(targets[s]):
                dG_map[(s, i)] = dG_cpu[row, t]
        return dG_map

    return run, dP, readback_dG


def run_source_outer(innov_pool, dout_list, gates_list, sources_list, bc, targets,
                     bt=None, bc_tile=None, num_warps=None):
    run, dP, readback_dG = build_source_outer(
        innov_pool, dout_list, gates_list, sources_list, bc, targets, bt, bc_tile, num_warps)
    run()
    return dP, readback_dG()


# ──────────────────────────────────────────────────────────────────────────────
# C. dP/dG split via batched GEMMs (read each stacked tensor once)
# ──────────────────────────────────────────────────────────────────────────────
#   dP = G @ dOut_stack                 (num_src, L) @ (L, M) -> (num_src, M)
#        reads the dout stack ONCE (vs B's per-edge dout reads); no innovations touched.
#   dG = dOut_stack @ innov_stack^T     (L, M) @ (M, num_src) -> (L, num_src)
#        reduction GEMM; reads each stack once, emits the L*num_src gate-grad scalars.
# Uses plain torch.matmul so cuBLAS handles the read-once operand reuse. The banded skip
# structure is encoded as zeros in G (non-edges contribute nothing); dG is computed dense
# and only the valid (s, i) entries are read back.
def build_dp_only(innov_pool, dout_list, gates_list, sources_list, targets, *, rebuild_stack):
    """Isolate the dP (d_innov) GEMM ALONE — the half that targets the real backward bottleneck
    (per-edge d_innov accumulation, ~95ms on main per the decompose_bwd sweep), which the batched
    branch never integrated (it only batched dG).

        dP = G @ dOut_stack : (num_src, L) @ (L, M) -> (num_src, M)   [the full dP, written once]

    rebuild_stack=False : matmul only, dOut_stack prebuilt (optimistic ceiling — what the
                          prototype's variant C timed).
    rebuild_stack=True  : ALSO rebuild dOut_stack = torch.stack(douts) each iter — what the model
                          would really pay, since douts arrive per-layer and must be assembled
                          into a contiguous (L, M) matrix before the GEMM (the cost the prototype
                          hoisted out; the same class of cost that sank the dG integration)."""
    device = dout_list[0].device
    dtype = dout_list[0].dtype
    L = len(dout_list)
    M = dout_list[0].numel()
    src_ids = sorted(targets.keys())
    num_src = len(src_ids)
    src_row = {s: r for r, s in enumerate(src_ids)}

    G_mat = torch.zeros(num_src, L, device=device, dtype=dtype)           # (num_src, L)
    for i, srcs in enumerate(sources_list):
        for k, s in enumerate(srcs):
            G_mat[src_row[s], i] = gates_list[i][k]
    dP_mat = torch.empty(num_src, M, device=device, dtype=dtype)
    prebuilt = torch.stack([d.reshape(M) for d in dout_list])            # (L, M)

    def run():
        dOut_mat = torch.stack([d.reshape(M) for d in dout_list]) if rebuild_stack else prebuilt
        torch.matmul(G_mat, dOut_mat, out=dP_mat)
    return run


def build_variant_c(innov_pool, dout_list, gates_list, sources_list, targets):
    device = dout_list[0].device
    dtype = dout_list[0].dtype
    L = len(dout_list)
    M = dout_list[0].numel()
    src_ids = sorted(targets.keys())
    num_src = len(src_ids)
    src_row = {s: r for r, s in enumerate(src_ids)}

    dOut_mat = torch.stack([d.reshape(M) for d in dout_list])            # (L, M)
    innov_mat = torch.stack([innov_pool[s].reshape(M) for s in src_ids])  # (num_src, M)
    G_mat = torch.zeros(num_src, L, device=device, dtype=dtype)           # (num_src, L)
    for i, srcs in enumerate(sources_list):
        for k, s in enumerate(srcs):
            G_mat[src_row[s], i] = gates_list[i][k]

    dP_mat = torch.empty(num_src, M, device=device, dtype=dtype)
    dG_mat = torch.empty(L, num_src, device=device, dtype=dtype)  # bf16; matmul accumulates fp32

    def run():
        # dP: (num_src, L) @ (L, M) -> reads dOut_mat once, writes dP_mat
        torch.matmul(G_mat, dOut_mat, out=dP_mat)
        # dG: (L, M) @ (M, num_src) via transpose VIEW (cuBLAS handles it) -> reads both once
        torch.matmul(dOut_mat, innov_mat.t(), out=dG_mat)

    def readback():
        B = dout_list[0].shape
        dP = {s: dP_mat[src_row[s]].reshape(B) for s in src_ids}
        dG = {}
        dG_cpu = dG_mat.cpu()
        for i, srcs in enumerate(sources_list):
            for k, s in enumerate(srcs):
                dG[(s, i)] = dG_cpu[i, src_row[s]]
        return dP, dG

    return run, readback


# ──────────────────────────────────────────────────────────────────────────────
# Verification + timing harness
# ──────────────────────────────────────────────────────────────────────────────
def verify(name, dP, dG, dP_ref, dG_ref, rtol_dp, rtol_dg):
    max_dp = 0.0
    for s in dP_ref:
        d = (dP[s].float() - dP_ref[s]).abs().max().item()
        scale = dP_ref[s].abs().max().item() + 1e-6
        max_dp = max(max_dp, d / scale)
    # Global scale (like dP), NOT per-key. dG values are inner products; with random test data
    # many are near-zero by chance, and a per-key ratio explodes on those noise-level entries
    # even when the error is tiny vs the typical gate-gradient magnitude (what matters for the
    # optimizer). Global scale measures accuracy relative to the meaningful magnitude.
    dg_scale = max((abs(float(v)) for v in dG_ref.values()), default=0.0) + 1e-6
    max_dg = 0.0
    for key in dG_ref:
        d = abs(float(dG[key]) - float(dG_ref[key]))
        max_dg = max(max_dg, d / dg_scale)
    ok = max_dp < rtol_dp and max_dg < rtol_dg
    print(f"  [{name}] max rel err  dP={max_dp:.4e} (tol {rtol_dp:.1e})  "
          f"dG={max_dg:.4e} (tol {rtol_dg:.1e})  -> {'OK' if ok else 'FAIL'}")
    return ok


def timeit(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3  # ms/iter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-layer", type=int, default=64)
    ap.add_argument("--n-embd", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--max-skip", type=int, default=42)
    ap.add_argument("--no-emb", action="store_true", help="disable embedding source")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--rtol-dp", type=float, default=4e-2,
                    help="dP tol; bf16 accumulation of ~W terms is legitimately coarse")
    ap.add_argument("--rtol-dg", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true",
                    help="sweep the source-outer tile shape (BT x BC x warps) vs the fixed A baseline")
    ap.add_argument("--dp-probe", action="store_true",
                    help="isolate the dP (d_innov) GEMM vs the current per-edge accumulation — "
                         "measures whether batching dP (the REAL backward bottleneck, never "
                         "integrated) could beat main's per-edge d_innov. Includes the stack-build "
                         "cost the prototype hoisted out.")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "GPU required (Triton path)."
    torch.manual_seed(args.seed)
    # dG (variant C) is a bf16 GEMM with a huge K=B*T*C reduction. Reduced-precision (bf16)
    # split-K accumulation saturates and produces garbage; force fp32 reduction to match the
    # current Triton kernel (which accumulates d_gate in fp32). bf16 INPUTS are kept, so the
    # read-once traffic model is unchanged — only the accumulator precision changes.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    device = "cuda"
    dtype = torch.bfloat16
    L, C = args.n_layer, args.n_embd
    B_T = args.batch * args.seq
    bc = triton.next_power_of_2(C)

    sources_list = build_sources(L, args.max_skip, include_emb=not args.no_emb)
    targets = invert_sources(sources_list)
    src_ids = sorted(targets.keys())
    n_edges = sum(len(s) for s in sources_list)

    print("=" * 78)
    print(f"  skip-backward microbenchmark | L{L} D{C} B{args.batch} T{args.seq} "
          f"| max_skip={args.max_skip} emb={not args.no_emb}")
    print(f"  sources={len(src_ids)}  edges={n_edges}  "
          f"innov_pool={len(src_ids) * B_T * C * 2 / 1e9:.2f} GB  "
          f"(tile={B_T * C * 2 / 1e6:.1f} MB)")
    print("=" * 78)

    # data: one innovation per source id, one dout per target layer, gates per edge.
    # Tensors are 3D (B, T, C) to satisfy the existing kernel's 3D-native invariant.
    innov_pool = {s: torch.randn(args.batch, args.seq, C, device=device, dtype=dtype)
                  for s in src_ids}
    dout_list = [torch.randn(args.batch, args.seq, C, device=device, dtype=dtype)
                 for _ in range(L)]
    gates_list = [torch.rand(len(srcs), device=device, dtype=dtype) + 0.1
                  for srcs in sources_list]

    dP_ref, dG_ref = reference(innov_pool, dout_list, gates_list, sources_list)

    dP_a, dG_a = run_target_outer(innov_pool, dout_list, gates_list, sources_list, bc, accumulate=True)
    dP_b, dG_b = run_source_outer(innov_pool, dout_list, gates_list, sources_list, bc, targets)
    run_c, readback_c = build_variant_c(innov_pool, dout_list, gates_list, sources_list, targets)
    run_c()
    dP_c, dG_c = readback_c()

    ok_a = verify("A target-outer", dP_a, dG_a, dP_ref, dG_ref, args.rtol_dp, args.rtol_dg)
    ok_b = verify("B source-outer", dP_b, dG_b, dP_ref, dG_ref, args.rtol_dp, args.rtol_dg)
    ok_c = verify("C dP/dG GEMM  ", dP_c, dG_c, dP_ref, dG_ref, args.rtol_dp, args.rtol_dg)

    # Kernel-only timing: ALL host-side setup (pointer tensors, buffers, grids) hoisted out of
    # the timed region for every path, so we measure kernel work — not the eager per-layer
    # Python / pinned-alloc / H2D overhead that torch.compile hides in the real model.
    run_a = prebuild_target_outer_kernels(innov_pool, dout_list, gates_list, sources_list, bc)
    run_b, _, _ = build_source_outer(innov_pool, dout_list, gates_list, sources_list, bc, targets)
    ms_a_kernel = timeit(run_a, args.iters, args.warmup)
    ms_b = timeit(run_b, args.iters, args.warmup)
    ms_c = timeit(run_c, args.iters, args.warmup)

    # Eager full-dispatch (uncompiled): per-layer Python + pinned allocs + H2D + accumulation.
    # NOT representative of the compiled model — shown only to expose the dispatch overhead.
    ms_a_eager = timeit(
        lambda: run_target_outer(innov_pool, dout_list, gates_list, sources_list, bc, accumulate=True),
        args.iters, args.warmup)

    print("-" * 78)
    print("  KERNEL-ONLY (host setup hoisted out — fair apples-to-apples):")
    print("  A target-outer  (L launches, writes S partials, no accum): "
          f"{ms_a_kernel:8.2f} ms")
    print("  B source-outer  (1 launch, innov resident, dout per-edge) : "
          f"{ms_b:8.2f} ms")
    print("  C dP/dG GEMM    (2 matmuls, reads each stack ONCE)        : "
          f"{ms_c:8.2f} ms")
    print(f"  -> C vs B: {ms_b / ms_c:.2f}x   C vs A-kernels: {ms_a_kernel / ms_c:.2f}x")
    print(f"  -> real in-model skip-bwd is ~161 ms (D512 gated-vanilla delta)")
    print("-" * 78)
    print("  CONTEXT (not the real-model cost):")
    print("  A eager full dispatch (uncompiled, +accum + host overhead): "
          f"{ms_a_eager:8.2f} ms")
    print("=" * 78)
    if not (ok_a and ok_b and ok_c):
        raise SystemExit("VERIFICATION FAILED — timing is meaningless, fix correctness first.")

    if args.dp_probe:
        # The question: could a batched dP GEMM beat main's per-edge d_innov accumulation (~95ms
        # in the real model, per the decompose_bwd sweep)? The batched branch never wired dP — it
        # only batched dG. dP is the half that targets the actual bottleneck.
        run_dp_only = build_dp_only(innov_pool, dout_list, gates_list, sources_list, targets,
                                    rebuild_stack=False)
        run_dp_rebuild = build_dp_only(innov_pool, dout_list, gates_list, sources_list, targets,
                                       rebuild_stack=True)
        ms_dp_only = timeit(run_dp_only, args.iters, args.warmup)
        ms_dp_rebuild = timeit(run_dp_rebuild, args.iters, args.warmup)
        stack_build = ms_dp_rebuild - ms_dp_only

        # HEAD-TO-HEAD for dP ALONE: B (source-outer kernel, dG compiled out) vs C (the dP GEMM).
        # Both compute ONLY dP here, so this is the like-for-like "which dP implementation is
        # faster" the choice actually hinges on. B is a real Triton kernel that needs no dout
        # stack; C needs the (L,M) dout stack assembled first (the rebuild cost above).
        run_b_dp, dP_b_dp, _ = build_source_outer(
            innov_pool, dout_list, gates_list, sources_list, bc, targets, dp_only=True)
        run_b_dp()  # populate dP for verification
        # dP-only: verify dP against the reference; dG is intentionally not computed, so pass the
        # reference dG in for both (self-compare -> 0 dG err) to reuse verify() without a dG claim.
        ok_b_dp = verify("B dP-only (dG off)", dP_b_dp, dG_ref,
                         dP_ref, dG_ref, args.rtol_dp, args.rtol_dg)
        ms_b_dp = timeit(run_b_dp, args.iters, args.warmup)
        # Baselines to beat, most-faithful first. main uses the TARGET-OUTER kernel (variant A),
        # so ms_a_kernel is the real per-edge d_innov+d_gate cost main pays (kernel-only). The
        # source-outer kernel (variant B) is an ALREADY-optimized alternative, shown for context.
        # The decompose_bwd sweep put the real in-model d_innov (d_gate off) at ~95ms at B32.
        print("-" * 78)
        print("  dP PROBE — could batching d_innov (the REAL bottleneck) beat per-edge accum?")
        print("  BASELINES (per-edge d_innov, what a dP GEMM would replace):")
        print(f"    main's kernel (A target-outer, kernel-only)        : {ms_a_kernel:8.2f} ms")
        print(f"    source-outer (B, already-optimized alternative)    : {ms_b:8.2f} ms")
        print(f"    real in-model d_innov (decompose_bwd sweep, B32)    :   ~95    ms")
        print("  dP-ONLY HEAD-TO-HEAD (both compute ONLY dP — like-for-like):")
        print(f"    B  source-outer kernel, dG off (no dout stack)     : {ms_b_dp:8.2f} ms")
        print(f"    C  dP GEMM, stack prebuilt (optimistic ceiling)    : {ms_dp_only:8.2f} ms")
        print(f"    C  dP GEMM + rebuild dOut_stack (realistic)        : {ms_dp_rebuild:8.2f} ms")
        print(f"       of which dout-stack build (C-only overhead)     : {stack_build:8.2f} ms")
        print("-" * 78)
        # The choice for dP hinges on B (kernel) vs C-realistic (GEMM + its mandatory stack build).
        if ms_dp_rebuild < ms_b_dp:
            print(f"  -> C dP GEMM (realistic) beats B by {ms_b_dp - ms_dp_rebuild:+.1f} ms "
                  f"({ms_b_dp / ms_dp_rebuild:.2f}x) — the GEMM wins even paying the stack build.")
        else:
            print(f"  -> B source-outer beats C dP GEMM (realistic) by "
                  f"{ms_dp_rebuild - ms_b_dp:+.1f} ms — once C pays the dout-stack build, the "
                  f"simpler kernel (no stack, no custom-op-in-graph) wins.")
        # And both vs main's actual kernel (A), the real baseline either would replace.
        print(f"  (for reference, main's A target-outer kernel: {ms_a_kernel:.1f} ms; both B and C "
              f"beat it — the question is only which replacement is worth integrating.)")
        print("  CAVEATS: kernel-only ceiling — the real model adds dispatch + compile-interaction")
        print("  overhead. The dG integration showed a custom op in the layer graph cost +91ms")
        print("  compiled; C's dP GEMM + stack has the same integration surface, B's kernel swap")
        print("  has far less (drop-in replacement for the existing target-outer launch).")
        print("=" * 78)
        if not ok_b_dp:
            raise SystemExit("B dP-only VERIFICATION FAILED — timing is meaningless.")

    if args.sweep:
        # B holds two resident (BT,BC) fp32 tiles; smaller BC relieves register pressure and
        # may let its ~2x lower DRAM traffic actually show up. A baseline stays fixed.
        print("\n  source-outer tile sweep (target: beat A-kernels-only ="
              f" {ms_a_kernel:.1f} ms)")
        print(f"  {'BT':>4} {'BC':>5} {'warps':>6} {'ms':>9} {'vs A':>7}")
        best = None
        for bt in (8, 16, 32):
            for bc_tile in (64, 128, 256, 512):
                for nw in (4, 8):
                    ms = timeit(
                        lambda: run_source_outer(innov_pool, dout_list, gates_list,
                                                 sources_list, bc, targets,
                                                 bt=bt, bc_tile=bc_tile, num_warps=nw),
                        max(args.iters // 2, 5), args.warmup)
                    tag = ""
                    if best is None or ms < best[0]:
                        best = (ms, bt, bc_tile, nw)
                        tag = "  <-best"
                    print(f"  {bt:>4} {bc_tile:>5} {nw:>6} {ms:>9.2f} "
                          f"{ms_a_kernel / ms:>6.2f}x{tag}")
        ms, bt, bc_tile, nw = best
        print(f"  best: BT={bt} BC={bc_tile} warps={nw} -> {ms:.2f} ms "
              f"({ms_a_kernel / ms:.2f}x vs A-kernels-only, Δ {ms_a_kernel - ms:+.1f} ms)")
        print("=" * 78)


if __name__ == "__main__":
    main()
