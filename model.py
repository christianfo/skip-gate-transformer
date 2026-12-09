from dataclasses import dataclass, asdict
from typing import Optional

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

try:
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
    HAS_LIGER = True
except ImportError:
    HAS_LIGER = False

# Imports for Dynamo
if hasattr(torch, 'compiler') and hasattr(torch.compiler, 'allow_in_graph'):
    allow_in_graph = torch.compiler.allow_in_graph
    disable_compile = torch.compiler.disable
elif hasattr(torch, '_dynamo') and hasattr(torch._dynamo, 'allow_in_graph'):
    allow_in_graph = torch._dynamo.allow_in_graph
    disable_compile = torch._dynamo.disable
else:
    allow_in_graph = lambda x: x
    disable_compile = lambda x: x

# ══════════════════════════════════════════════════════════════════════
# CUSTOM OPS REGISTRATION (PyTorch 2.5 Compatible)
# ══════════════════════════════════════════════════════════════════════
def register_custom_ops():
    # Only register if not already present in the global ops namespace to avoid double-registration errors
    if hasattr(torch.ops, "skiptriton") and hasattr(torch.ops.skiptriton, "fused_skip"):
        return

    try:
        # 1. Forward Op (Opaque to Dynamo)
        try:
            torch.library.define("skiptriton::fused_skip", "(Tensor gates, Tensor source_indices, int bc, Tensor[] innovations) -> Tensor")
        except Exception:
            pass # Already defined
        
        @torch.library.impl("skiptriton::fused_skip", "cuda")
        def fused_skip_cuda_impl(gates, source_indices, bc, innovations=None, inputs=None):
            pool = innovations if innovations is not None else inputs
            out, _, _ = _fused_skip_cuda_fwd(gates, pool, bc)
            return out

        @torch.library.impl("skiptriton::fused_skip", "meta")
        def fused_skip_meta(gates, source_indices, bc, innovations=None, inputs=None):
            pool = innovations if innovations is not None else inputs
            return torch.empty_like(pool[0])

        # 2. Backward Op (Opaque to Dynamo)
        @torch.library.custom_op("skiptriton::fused_skip_bwd", mutates_args=())
        def fused_skip_bwd(grad_output: torch.Tensor, gates: torch.Tensor, bc: int, innovations: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
            return _fused_skip_cuda_bwd(grad_output, gates, None, innovations, bc=bc)

        @fused_skip_bwd.register_fake
        def fused_skip_bwd_fake(grad_output, gates, bc, innovations):
            return torch.zeros_like(gates), [torch.zeros_like(t) for t in innovations]

        # 3. Autograd Linkage
        def fused_skip_backward(ctx, grad_output):
            gates, source_indices = ctx.saved_tensors[:2]
            innovations = list(ctx.saved_tensors[2:])
            gg, gi = torch.ops.skiptriton.fused_skip_bwd(grad_output, gates, ctx.bc, innovations)
            return (gg, None, None, gi)

        def fused_skip_setup_context(ctx, inputs, output):
            gates, source_indices, bc, innovations = inputs
            ctx.save_for_backward(gates, source_indices, *innovations)
            ctx.bc = bc
            return output

        torch.library.register_autograd("skiptriton::fused_skip", fused_skip_backward, setup_context=fused_skip_setup_context)
    except Exception as e:
        pass

# Execute registration immediately
register_custom_ops()

if HAS_TRITON:
    @triton.jit
    def fused_skip_fwd_step_kernel(
        OUT_ptr,        # Accumulator: (B*T, C)
        GATE_ptr,       # Single gate: scalar or (C,)
        INNOV_ptr,      # Single innovation: (B*T, C)
        B_T, C, 
        stride_ot, stride_oc,
        stride_gt, stride_gc,
        stride_it, stride_ic,
        IS_VECTOR: tl.constexpr,
        BLOCK_SIZE_T: tl.constexpr, BLOCK_SIZE_C: tl.constexpr
    ):
        offs_t = tl.program_id(0) * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T)
        offs_c = tl.program_id(1) * BLOCK_SIZE_C + tl.arange(0, BLOCK_SIZE_C)
        mask_t = (offs_t < B_T)[:, None]
        mask_c = (offs_c < C)[None, :]
        mask = mask_t & mask_c
        
        # Load innovation and accumulator
        inn = tl.load(INNOV_ptr + offs_t[:, None] * stride_it + offs_c[None, :] * stride_ic, mask=mask, other=0.0).to(tl.float32)
        acc = tl.load(OUT_ptr + offs_t[:, None] * stride_ot + offs_c[None, :] * stride_oc, mask=mask, other=0.0).to(tl.float32)
        
        # Load gate
        if IS_VECTOR:
            gate = tl.load(GATE_ptr + offs_c, mask=offs_c < C, other=0.0).to(tl.float32)
            gate = gate[None, :] # Broadcast to (1, BLOCK_SIZE_C)
        else:
            gate = tl.load(GATE_ptr).to(tl.float32)
            
        # Update accumulator
        tl.store(OUT_ptr + offs_t[:, None] * stride_ot + offs_c[None, :] * stride_oc, acc + gate * inn, mask=mask)

    @triton.jit
    def fused_skip_bwd_step_kernel(
        DOUT_ptr,       # Incoming grad: (B*T, C)
        GATE_ptr,       # Single gate: scalar or (C,)
        INNOV_ptr,      # Single innovation: (B*T, C)
        DGATE_ptr,      # Grad gate output (atomic_add)
        DINNOV_ptr,     # Grad innovation output
        B_T, C,
        stride_dt, stride_dc,
        stride_it, stride_ic,
        stride_dit, stride_dic,
        IS_VECTOR: tl.constexpr,
        BLOCK_SIZE_T: tl.constexpr, BLOCK_SIZE_C: tl.constexpr
    ):
        offs_t = tl.program_id(0) * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T)
        offs_c = tl.program_id(1) * BLOCK_SIZE_C + tl.arange(0, BLOCK_SIZE_C)
        mask_t = (offs_t < B_T)[:, None]
        mask_c = (offs_c < C)[None, :]
        mask = mask_t & mask_c

        # Load dout and innov
        dout = tl.load(DOUT_ptr + offs_t[:, None] * stride_dt + offs_c[None, :] * stride_dc, mask=mask, other=0.0).to(tl.float32)
        innov = tl.load(INNOV_ptr + offs_t[:, None] * stride_it + offs_c[None, :] * stride_ic, mask=mask, other=0.0).to(tl.float32)

        # 1. d_innovation = dout * gate
        if IS_VECTOR:
            gate = tl.load(GATE_ptr + offs_c, mask=offs_c < C, other=0.0).to(tl.float32)
            gate = gate[None, :]
        else:
            gate = tl.load(GATE_ptr).to(tl.float32)
        tl.store(DINNOV_ptr + offs_t[:, None] * stride_dit + offs_c[None, :] * stride_dic, dout * gate, mask=mask)

        # 2. d_gate = sum(dout * innov)
        dg = dout * innov
        if IS_VECTOR:
            row_sum = tl.sum(dg, axis=0)
            tl.atomic_add(DGATE_ptr + offs_c, row_sum, mask=offs_c < C)
        else:
            block_sum = tl.sum(dg)
            tl.atomic_add(DGATE_ptr, block_sum)


    # ══════════════════════════════════════════════════════════════════════
    # SHARED TRITON OPERATOR WRAPPERS
    # ══════════════════════════════════════════════════════════════════════

    def _fused_skip_cuda_fwd(gates, pool, bc):
        # Micro-Dispatch (Phase 5/6): Launch individual kernels per skip-source.
        # This keeps all tensors standard (no pointer-tensors) for CUDA Graph safety.
        gates = gates.contiguous()
        pool = [t.contiguous() for t in pool]
        
        B_T, C = pool[0].shape[0] * pool[0].shape[1], pool[0].shape[2]
        BT = 64
        BC = bc
        grid = (triton.cdiv(B_T, BT), triton.cdiv(C, BC))
        
        # Initialize output with base x (clone to ensure fresh tensor for in-place adds)
        out = pool[0].clone()
        is_vector = gates.dim() > 1
        
        # Sequential kernel launches (Recordable in CUDA Graph)
        out_v = out.view(B_T, C)
        for s in range(len(pool) - 1):
            gate_s = gates[s] if not is_vector else gates[s, :]
            innov_s = pool[s+1].view(B_T, C)
            fused_skip_fwd_step_kernel[grid](
                out_v, gate_s, innov_s, B_T, C,
                out_v.stride(0), out_v.stride(1),
                0, (gate_s.stride(0) if is_vector else 0),
                innov_s.stride(0), innov_s.stride(1),
                IS_VECTOR=is_vector, BLOCK_SIZE_T=BT, BLOCK_SIZE_C=BC, num_warps=4
            )
        return out, None, pool

    def _fused_skip_cuda_bwd(grad_output, gates, _, innovations, bc=64):
        # Micro-Dispatch (Phase 5/6): Standard tensors only. 
        # No di_ptrs or data_ptr() capture.
        grad_output = grad_output.contiguous()
        gates = gates.contiguous()
        innovations = [t.contiguous() for t in innovations]
        
        B_T, C = grad_output.shape[0] * grad_output.shape[1], grad_output.shape[2]
        BT = 64
        BC = bc
        grid = (triton.cdiv(B_T, BT), triton.cdiv(C, BC))

        dout = grad_output.view(B_T, C)
        grad_gates = torch.zeros_like(gates)
        grad_innovations = [torch.zeros_like(t) for t in innovations]

        # 1. Base gradient
        grad_innovations[0] = grad_output
        is_vector = gates.dim() > 1

        # 2. Sequential kernels for d_gate and d_innovation
        dout_v = dout.view(B_T, C)
        for s in range(len(innovations) - 1):
            gate_s = gates[s] if not is_vector else gates[s, :]
            innov_s = innovations[s+1].view(B_T, C)
            d_innov_s = grad_innovations[s+1].view(B_T, C)
            d_gate_s = grad_gates[s] if not is_vector else grad_gates[s, :]

            fused_skip_bwd_step_kernel[grid](
                dout_v, gate_s, innov_s, d_gate_s, d_innov_s,
                B_T, C,
                dout_v.stride(0), dout_v.stride(1),
                innov_s.stride(0), innov_s.stride(1),
                d_innov_s.stride(0), d_innov_s.stride(1),
                IS_VECTOR=is_vector, BLOCK_SIZE_T=BT, BLOCK_SIZE_C=BC, num_warps=4
            )

        # grad_innovations[0] aliases grad_output (a custom_op input) and must be cloned —
        # torch.library.custom_op prohibits outputs from aliasing inputs.
        # grad_innovations[1:] and grad_gates are fresh zeros_like allocations — no clone needed.
        return grad_gates, [grad_innovations[0].clone()] + grad_innovations[1:]

    # ══════════════════════════════════════════════════════════════════════
    # LAYER-FUSED KERNELS (single launch per layer; loops over all sources
    # internally via pointer-of-pointers). Cuts launch count by ~S× and keeps
    # the accumulator in registers across all S accumulations. Scalar gates only.
    # ══════════════════════════════════════════════════════════════════════
    @triton.jit(do_not_specialize=["S"])
    def fused_skip_fwd_layer_kernel(
        OUT_ptr,            # *OUT_DTYPE  — accumulator (B*T, C)
        INNOV_PTRS_ptr,     # *int64      — (S,) base addrs of source innovation tensors
        GATES_ptr,          # *fp/bf16    — (S,) gate values (post-softplus)
        B_T,
        stride_t,           # row stride shared by OUT and all innov tensors
        S,                  # runtime int: number of sources for this layer
        INNOV_DTYPE: tl.constexpr,
        BLOCK_SIZE_T: tl.constexpr,
        BLOCK_SIZE_C: tl.constexpr,
        C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_t = pid_t * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T)
        offs_c = pid_c * BLOCK_SIZE_C + tl.arange(0, BLOCK_SIZE_C)
        mask = (offs_t < B_T)[:, None] & (offs_c < C)[None, :]
        offsets = offs_t[:, None] * stride_t + offs_c[None, :]

        acc = tl.load(OUT_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        # Runtime loop (S non-constexpr) so one specialization handles every layer's
        # per-layer source count. tl.static_range would fully unroll and JIT-compile
        # a separate kernel per S value (up to ~64 specializations at L96 contiguous).
        for s in range(S):
            gate = tl.load(GATES_ptr + s).to(tl.float32)
            src_addr = tl.load(INNOV_PTRS_ptr + s)
            src_ptr = src_addr.to(tl.pointer_type(INNOV_DTYPE))
            innov = tl.load(src_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            acc += gate * innov

        tl.store(OUT_ptr + offsets, acc, mask=mask)

    @triton.jit(do_not_specialize=["S"])
    def fused_skip_bwd_layer_kernel(
        DOUT_ptr,           # *INNOV_DTYPE — incoming grad to layer output (B*T, C)
        INNOV_PTRS_ptr,     # *int64       — (S,) base addrs of source innovation tensors
        DINNOV_PTRS_ptr,    # *int64       — (S,) base addrs of source d_innov tensors (output)
        GATES_ptr,          # (S,) gate values
        DGATES_ptr,         # (S,) atomic-add d_gate output (fp32)
        B_T,
        stride_t,
        S,                  # runtime int (see fwd kernel comment)
        INNOV_DTYPE: tl.constexpr,
        BLOCK_SIZE_T: tl.constexpr,
        BLOCK_SIZE_C: tl.constexpr,
        C: tl.constexpr,
        SKIP_DGATE: tl.constexpr,   # when True, skip d_gate (+ the innov READ it needs); dP only.
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_t = pid_t * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T)
        offs_c = pid_c * BLOCK_SIZE_C + tl.arange(0, BLOCK_SIZE_C)
        mask = (offs_t < B_T)[:, None] & (offs_c < C)[None, :]
        offsets = offs_t[:, None] * stride_t + offs_c[None, :]

        # dout loaded once, reused across all S sources (the bandwidth win)
        dout = tl.load(DOUT_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        for s in range(S):
            gate = tl.load(GATES_ptr + s).to(tl.float32)

            dinnov_addr = tl.load(DINNOV_PTRS_ptr + s)
            dinnov_ptr = dinnov_addr.to(tl.pointer_type(INNOV_DTYPE))

            # d_innov = dout * gate  (always — this is dP, the source gradient)
            tl.store(dinnov_ptr + offsets, dout * gate, mask=mask)

            # d_gate += sum_over_tile(dout * innov) — needs the innovation READ (the ~60GB re-read).
            # Skipping d_gate skips both the read and the atomic, isolating dP-only cost for the
            # backward decomposition (see train.py --profile-decomp; kernels compute the same dP).
            if not SKIP_DGATE:
                innov_addr = tl.load(INNOV_PTRS_ptr + s)
                innov_ptr = innov_addr.to(tl.pointer_type(INNOV_DTYPE))
                innov = tl.load(innov_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                block_sum = tl.sum(dout * innov)
                tl.atomic_add(DGATES_ptr + s, block_sum)

    _TRITON_DTYPE_MAP = {
        torch.bfloat16: tl.bfloat16,
        torch.float16:  tl.float16,
        torch.float32:  tl.float32,
    }
    # fp8 (e4m3) for inference-only skip-source storage (SKIP_FP8_INNOV=1). The skip forward is
    # bandwidth-bound (measured ~100% of memcpy), so halving the innovation bytes ~halves the skip
    # overhead. Guarded: reference the Triton fp8 attr only if this build exposes it, so a version
    # without it can't break import.
    if hasattr(torch, "float8_e4m3fn") and hasattr(tl, "float8e4nv"):
        _TRITON_DTYPE_MAP[torch.float8_e4m3fn] = tl.float8e4nv

    # Layer-kernel tile + warp count are env-tunable to support quick sweeps without
    # recompiling Python. Defaults reflect the BT=16 sweet spot found empirically
    # (BT=64 spilled registers; BT=32→16 added program-level parallelism on bwd;
    # num_warps=8 was neutral. See sweep in PR.)
    _LAYER_BT       = int(os.environ.get("SKIP_LAYER_BT",       "16"))
    _LAYER_NUM_WARPS = int(os.environ.get("SKIP_LAYER_NUM_WARPS", "4"))

    def _build_ptr_tensor(tensors, device):
        """Build a (len(tensors),) int64 device tensor of base addresses.

        Uses pinned CPU staging + non_blocking transfer instead of
        `torch.tensor(..., device='cuda')` (which does a synchronous copy that
        blocks the host on the default stream — at 192 calls/step that's
        meaningful overhead).
        """
        ptrs_cpu = torch.tensor(
            [int(t.data_ptr()) for t in tensors],
            dtype=torch.int64,
            pin_memory=True,
        )
        return ptrs_cpu.to(device, non_blocking=True)

    def _fused_skip_cuda_fwd_layer(gates, pool, bc):
        """Single-launch-per-layer forward. pool[0] is x (accumulator base); pool[1:] are sources."""
        assert gates.dim() == 1, "Layer kernel currently supports scalar gates only (gate_type='scalar')"
        gates = gates.contiguous()
        pool = [t.contiguous() for t in pool]

        x = pool[0]
        sources = pool[1:]
        S = len(sources)

        out = x.clone()
        if S == 0:
            return out, None, pool

        B_T, C = out.shape[0] * out.shape[1], out.shape[2]
        # BT tunable via SKIP_LAYER_BT env var (default 32). The layer kernel holds
        # `acc` in registers across all S iterations, so per-program tile size drives
        # register pressure. BT=64 caused spills; BT=32 is the empirical sweet spot.
        BT = _LAYER_BT
        BC = bc  # next_power_of_2(n_embd); covers C in one block when n_embd is a pow2
        grid = (triton.cdiv(B_T, BT), triton.cdiv(C, BC))

        # Pointer-of-pointers: (S,) int64 of source base addresses, async-transferred
        innov_ptrs = _build_ptr_tensor(sources, out.device)

        out_v = out.view(B_T, C)
        innov_dtype = sources[0].dtype
        triton_dtype = _TRITON_DTYPE_MAP[innov_dtype]

        fused_skip_fwd_layer_kernel[grid](
            out_v, innov_ptrs, gates,
            B_T,
            out_v.stride(0),
            S=S,
            INNOV_DTYPE=triton_dtype,
            BLOCK_SIZE_T=BT, BLOCK_SIZE_C=BC, C=C,
            num_warps=_LAYER_NUM_WARPS,
        )
        return out, None, pool

    def _fused_skip_cuda_bwd_layer(grad_output, gates, _, innovations, bc=64, skip_dgate=False):
        """Single-launch-per-layer backward. innovations[0] is x; innovations[1:] are sources.

        skip_dgate: when True, skip computing d_gate (and the ~60GB innovation re-read it needs).
        dP (d_innov) is still computed. Used when gates need no gradient — e.g. the training-loop
        backward decomposition (train.py --profile-decomp freezes gates → gates.requires_grad False
        → this fires), which isolates dP-only backward cost. grad_gates is then all zeros (autograd
        discards it for a frozen param)."""
        assert gates.dim() == 1, "Layer kernel currently supports scalar gates only (gate_type='scalar')"
        grad_output = grad_output.contiguous()
        gates = gates.contiguous()
        innovations = [t.contiguous() for t in innovations]
        sources = innovations[1:]
        S = len(sources)

        grad_gates = torch.zeros_like(gates, dtype=torch.float32)  # fp32 accumulator for atomic adds
        if S == 0:
            # Only base gradient flows through; gate grads are empty
            return grad_gates.to(gates.dtype), [grad_output.clone()]

        B_T, C = grad_output.shape[0] * grad_output.shape[1], grad_output.shape[2]
        BT = _LAYER_BT  # see fwd: tunable via SKIP_LAYER_BT (default 32)
        BC = bc
        grid = (triton.cdiv(B_T, BT), triton.cdiv(C, BC))

        # Pre-allocate per-source d_innov buffers (uninitialised — every element is written)
        grad_sources = [torch.empty_like(t) for t in sources]

        innov_ptrs = _build_ptr_tensor(sources, grad_output.device)
        dinnov_ptrs = _build_ptr_tensor(grad_sources, grad_output.device)

        dout_v = grad_output.view(B_T, C)
        innov_dtype = sources[0].dtype
        triton_dtype = _TRITON_DTYPE_MAP[innov_dtype]

        fused_skip_bwd_layer_kernel[grid](
            dout_v, innov_ptrs, dinnov_ptrs, gates, grad_gates,
            B_T,
            dout_v.stride(0),
            S=S,
            INNOV_DTYPE=triton_dtype,
            BLOCK_SIZE_T=BT, BLOCK_SIZE_C=BC, C=C,
            SKIP_DGATE=skip_dgate,
            num_warps=_LAYER_NUM_WARPS,
        )

        # d_x is grad_output (passes through); clone per custom_op aliasing rules
        return grad_gates.to(gates.dtype), [grad_output.clone()] + grad_sources

    # ══════════════════════════════════════════════════════════════════════
    # LEGACY ENTRY POINT (for Unit Tests & Isolation)
    # ══════════════════════════════════════════════════════════════════════
    class FusedSkipFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gates, source_indices, bc, *innovations):
            out, innov_ptrs, pool = _fused_skip_cuda_fwd(gates, innovations, bc)
            ctx.save_for_backward(gates, source_indices, innov_ptrs, torch.tensor(bc), *pool)
            return out

        @staticmethod
        def backward(ctx, grad_output):
            gates, source_indices, innov_ptrs, bc_tensor = ctx.saved_tensors[:4]
            innovations = ctx.saved_tensors[4:]
            gg, gi = _fused_skip_cuda_bwd(grad_output, gates, innov_ptrs, innovations, bc=bc_tensor.item())
            return (gg, None, None, *gi)

    # ══════════════════════════════════════════════════════════════════════
    # OFFICIAL OPAQUE CUSTOM_OP TRIAD (PyTorch 2.5 Compatible)
    try:
        # 1. Define Schema
        try:
            torch.library.define("skiptriton::fused_skip", "(Tensor gates, Tensor source_indices, int bc, Tensor[] innovations) -> Tensor")
            torch.library.define("skiptriton::fused_skip_bwd", "(Tensor grad_output, Tensor gates, int bc, Tensor[] innovations) -> (Tensor, Tensor[])")
        except: pass # already defined

        # 2. Implementation (Direct Triton Operator - NO nested autograd)
        @torch.library.impl("skiptriton::fused_skip", "cuda")
        def fused_skip_cuda_impl(gates, source_indices, bc, innovations=None, inputs=None):
            # We use the same hardened logic as the legacy class
            pool = innovations if innovations is not None else inputs
            out, _, _ = _fused_skip_cuda_fwd(gates, pool, bc)
            return out

        # 3. Custom Op Backward Implementation
        @torch.library.impl("skiptriton::fused_skip_bwd", "cuda")
        def _fused_skip_bwd_cuda_impl(grad_output, gates, bc, innovations):
            return _fused_skip_cuda_bwd(grad_output, gates, None, innovations, bc=bc)

        @torch.library.impl("skiptriton::fused_skip_bwd", "meta")
        def _fused_skip_bwd_meta_impl(grad_output, gates, bc, innovations):
            return torch.empty_like(gates), [torch.empty_like(t) for t in innovations]

        # 4. Autograd official linkage
        @torch.library.impl("skiptriton::fused_skip", "meta")
        def fused_skip_meta(gates, source_indices, bc, innovations=None, inputs=None):
            pool = innovations if innovations is not None else inputs
            return torch.empty_like(pool[0])

        def fused_skip_backward(ctx, grad_output):
            gates, source_indices, bc_tensor = ctx.saved_tensors[:3]
            bc = bc_tensor.item()
            innovations = ctx.saved_tensors[3:]
            # Use the registered custom op for backward to ensure it's opaque to Dynamo/AOT
            gg, gi = torch.ops.skiptriton.fused_skip_bwd(grad_output, gates, bc, innovations)
            return (gg, None, None, gi)

        def fused_skip_autograd_setup(ctx, inputs, output):
            # No innov_ptrs to save anymore! (Micro-Dispatch Architecture)
            gates, source_indices, bc, pool = inputs
            bc_tensor = torch.tensor(bc, dtype=torch.int32)
            ctx.save_for_backward(gates, source_indices, bc_tensor, *pool)
            return output

        torch.library.register_autograd("skiptriton::fused_skip", fused_skip_backward, setup_context=fused_skip_autograd_setup)
    except Exception as e:
        pass

    # ══════════════════════════════════════════════════════════════════════
    # LAYER-FUSED CUSTOM OP (parallel to fused_skip, single launch per layer)
    # ══════════════════════════════════════════════════════════════════════
    try:
        try:
            torch.library.define("skiptriton::fused_skip_layer", "(Tensor gates, int bc, Tensor[] innovations) -> Tensor")
            torch.library.define("skiptriton::fused_skip_layer_bwd", "(Tensor grad_output, Tensor gates, int bc, Tensor[] innovations, bool skip_dgate) -> (Tensor, Tensor[])")
        except: pass

        @torch.library.impl("skiptriton::fused_skip_layer", "cuda")
        def _fused_skip_layer_cuda_impl(gates, bc, innovations):
            out, _, _ = _fused_skip_cuda_fwd_layer(gates, innovations, bc)
            return out

        @torch.library.impl("skiptriton::fused_skip_layer", "meta")
        def _fused_skip_layer_meta_impl(gates, bc, innovations):
            return torch.empty_like(innovations[0])

        @torch.library.impl("skiptriton::fused_skip_layer_bwd", "cuda")
        def _fused_skip_layer_bwd_cuda_impl(grad_output, gates, bc, innovations, skip_dgate):
            return _fused_skip_cuda_bwd_layer(grad_output, gates, None, innovations, bc=bc, skip_dgate=skip_dgate)

        @torch.library.impl("skiptriton::fused_skip_layer_bwd", "meta")
        def _fused_skip_layer_bwd_meta_impl(grad_output, gates, bc, innovations, skip_dgate):
            return torch.empty_like(gates), [torch.empty_like(t) for t in innovations]

        def _fused_skip_layer_backward(ctx, grad_output):
            gates, bc_tensor = ctx.saved_tensors[:2]
            bc = bc_tensor.item()
            innovations = ctx.saved_tensors[2:]
            # Skip d_gate (+ its ~60GB innov re-read) when the gates need no gradient — e.g. the
            # --profile-decomp backward decomposition freezes them. Universally correct: a frozen
            # gate's grad is discarded anyway. dP (d_innov) is unaffected.
            skip_dgate = not gates.requires_grad
            gg, gi = torch.ops.skiptriton.fused_skip_layer_bwd(grad_output, gates, bc, innovations, skip_dgate)
            return (gg, None, gi)

        def _fused_skip_layer_setup_context(ctx, inputs, output):
            gates, bc, pool = inputs
            bc_tensor = torch.tensor(bc, dtype=torch.int32)
            ctx.save_for_backward(gates, bc_tensor, *pool)
            return output

        torch.library.register_autograd("skiptriton::fused_skip_layer", _fused_skip_layer_backward, setup_context=_fused_skip_layer_setup_context)
    except Exception:
        pass

@dataclass
class TransformerConfig:
    vocab_size: int
    n_context: int = 256  # context window length in tokens (a.k.a. sequence length; was bc)
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.1
    max_router_skip: int = 0  # If > 0, add learned skip gates for direct skip connections
    gate_type: str = "scalar"  # "scalar" (one number per edge, the paper's default), "vector" (per-dimension), or "cross_attn"
    learnable_residual: bool = False  # If True, scale residual stream with a learnable per-layer scalar
    no_residual: bool = False  # Pure gated DAG: drop the residual carry entirely so x = Σ_s gate_{s→i}·innov_s. Each layer's stream is purely the gated sum of source innovations (no ungated x carry, no direct +innovation term); innovations propagate only through gates. The embedding is the only ungated input, exposed as gated source -1. Requires max_router_skip > 0.
    reach_limited_embedding: bool = False  # If True, the embedding source is limited to the skip pattern's reach like any other source (included only at distance i+1 <= max_router_skip). Off by default: every run to date exposed the embedding to every layer regardless of reach, and their gate tensors are shaped for it. Recommended for future work: at L64 it improves pre-training loss by 0.033 nats with no consistent fine-tuned effect across SQuAD, TriviaQA and HotpotQA (docs/eval_results.md 2026-09-29).
    no_embedding_source: bool = False  # If True, the embedding is not a skip-gate source at all: no embedding skip gates, no skip_emb_ln; the residual stream is the only route for token identity. Ablation control for the embedding source (docs/eval_results.md); off in every canonical run.
    shock_init: float = 0.0  # Force skip gates open at step 0 (e.g. 1.0). 0.0 = baseline match.
    init_residual_scale: float = 0.5 # Initial value for learnable residual scalar (throttles sequential carry at init so gated paths engage from the start; canonical paper value)
    skip_pattern: str = "contiguous"  # "contiguous" = all layers in window, "log" = power-of-2 distances, "hybrid" = dense short + log long
    cross_attn_dim: int = 32  # Dimension for cross-layer attention Q/K/V projections
    fused_layer_kernel: bool = True   # If True, use one Triton launch per layer (loops over all S sources internally via pointer-of-pointers) instead of S launches per layer. Scalar gates only.


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.qkv_proj = nn.Linear(n_embd, 3 * n_embd)
        self.out_proj = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv_proj(x)  # (B,T,3*C)
        q, k, v = qkv.split(C, dim=2)

        # (B, T, n_head, head_dim) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Use PyTorch 2 scaled_dot_product_attention with causal masking
        # Output: (B, n_head, T, head_dim)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.attn_drop.p if self.training else 0.0, is_causal=True
        )

        # Recombine heads
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_drop(self.out_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, 4 * n_embd)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x







class GPT(nn.Module):
    def __init__(self, config: TransformerConfig, use_fused_ce: bool = False):
        super().__init__()
        self.config = config

        # fp8 skip-source storage. Cached innovations used as skip sources are stored in fp8
        # (e4m3) instead of bf16, halving the bandwidth-bound skip-read cost — a +15-18% batched
        # inference forward at L64/D512. Only the skip-source COPY is quantized; the residual
        # stream and each innovation's own residual use stay full precision, so quality is
        # unaffected (innovations are layernormed; verified at n=1000, EM/F1 within noise).
        #
        # fp8 has no backward (Triton LLIR cannot build the fp8 backward kernel), so it is applied
        # ONLY under no-grad on CUDA -- i.e. GPU inference -- via _use_fp8_innov(); under autograd
        # (training) or on CPU it is off automatically, keeping training safe. This is the DEFAULT.
        # SKIP_FP8_INNOV=0 force-disables it (e.g. an exact-bf16 A/B); the legacy =1 opt-in is now
        # simply the default.
        self._fp8_innov_disabled = os.environ.get("SKIP_FP8_INNOV") == "0"
        self._fp8_innov_ok = hasattr(torch, "float8_e4m3fn")

        # no_residual is the pure gated DAG (x = Σ gate·innov): without the residual
        # carry, the embedding only reaches the layers as the gated source -1, and there
        # must be gates for anything to flow at all. Reject configs where the stream
        # would be starved (no emb source) or contradictory (two residual modes at once).
        if config.no_residual:
            if config.learnable_residual:
                raise ValueError("no_residual and learnable_residual are mutually exclusive residual modes")
            if config.max_router_skip <= 0:
                raise ValueError("no_residual (pure gated DAG) requires max_router_skip > 0: with no gates nothing can flow between layers")
            if config.no_embedding_source:
                raise ValueError("no_residual (pure gated DAG) requires the embedding source: it is the only ungated input, and without the residual carry nothing else brings the tokens in")

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.n_context, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        
        # Standard Transformer blocks
        self.blocks = nn.ModuleList(
            [Block(config.n_embd, config.n_head, config.dropout) for _ in range(config.n_layer)]
        )
        
        if config.max_router_skip > 0:
            # Direct Skip Architecture: learned skip gates
            # Three modes:
            # 1. gate_type in ("scalar", "vector"): one contiguous gate tensor per layer
            # 2. gate_type == "cross_attn": shared cross-layer attention (content-dependent routing)
            
            if config.gate_type == "cross_attn":
                # Cross-layer attention: shared Q/K/V/O projections for content-dependent routing.
                # Instead of fixed per-connection scalar/vector gates, each token independently
                # queries source layers and selectively pulls relevant information.
                # Only 4 weight matrices (~33K params), shared across all layers.
                D = config.cross_attn_dim
                self.skip_query = nn.Linear(config.n_embd, D, bias=False)
                self.skip_key   = nn.Linear(config.n_embd, D, bias=False)
                self.skip_value = nn.Linear(config.n_embd, D, bias=False)
                self.skip_out   = nn.Linear(D, config.n_embd, bias=False)
                self.skip_ln    = nn.LayerNorm(config.n_embd)
                # Initialize output projection to near-zero so skip starts small
                nn.init.normal_(self.skip_out.weight, std=0.01)
            # Scalar and vector gates live exclusively in layer_gate_weights below.
            
            # PERFORMANCE RATIONALE: 
            # To avoid severe CPU dispatch bottlenecks from looping over hundreds of small
            # parameter objects (unbind+addcmul overhead), we pre-allocate a single
            # contiguous tensor per layer for standard scalar/vector gates.
            # 
            # BEYOND PERFORMANCE:
            # 1. This contiguous layout allows the Triton kernel to load all innovation
            #    pointers and gate values in a single launch loop.
            # 2. train.py is updated to boost the "layer_gate_weights" prefix with 
            #    the routing learning rate (20x-50x multiplier).
            if config.gate_type != "cross_attn":
                # List of parameters, one contiguous tensor per layer.
                # Shape depends on gate type:
                # - scalar: (max_router_skip,)
                # - vector: (max_router_skip, n_embd)
                self.layer_gate_weights = nn.ParameterList()
                for i in range(self._n_gate_targets):
                    sources = self._get_skip_sources(i)
                    S = len(sources)
                    
                    if S == 0:
                        # Empty tensor just to keep indices aligned
                        self.layer_gate_weights.append(nn.Parameter(torch.empty(0)))
                        continue
                        
                    if config.shock_init > 0:
                        init_val = math.log(math.exp(config.shock_init) - 1.0)
                    else:
                        init_val = -5.0
                        
                    if config.gate_type == "scalar":
                        tensor_shape = (S,)
                    else:
                        tensor_shape = (S, config.n_embd)
                        
                    p = nn.Parameter(torch.full(tensor_shape, init_val))
                    self.layer_gate_weights.append(p)
            
            if HAS_TRITON:
                self.BLOCK_SIZE = triton.next_power_of_2(config.n_embd)

            # Pre-cache per-layer source indices and register as buffers for Triton
            self._layer_skip_sources = []
            for i in range(self._n_gate_targets):
                sources = self._get_skip_sources(i)
                self._layer_skip_sources.append(sources)
                if len(sources) > 0:
                    # Triton: Use relative indices (0..S-1) for the local innovation pool
                    buf_name = f'_layer_sources_idx_{i}'
                    self.register_buffer(buf_name, torch.arange(len(sources), dtype=torch.int32), persistent=False)
            
            # Embedding skip: raw embeddings are exposed as a virtual innovations[-1]
            # source routed through the same gate machinery as innovations from prior
            # layers. We normalize base_emb once per forward through skip_emb_ln so
            # its scale is commensurate with block-output innovations (which see
            # LayerNormed inputs internally); without this the gate values would
            # have to absorb a ~30x magnitude mismatch from the bare embedding init.
            # Under no_embedding_source there is no such source and no LayerNorm.
            if not config.no_embedding_source:
                self.skip_emb_ln = nn.LayerNorm(config.n_embd)


        # Guard for first-step initialization status
        self._triton_kernel_initialized = False
        
        # Learnable residual scale: per-layer scalar initialized to 1.0
        # When enabled, the residual connection becomes x = residual_scale[i] * x + innovation
        # This allows the network to throttle the residual stream, forcing reliance on skip gates.
        if config.learnable_residual:
            if config.init_residual_scale > 0:
                init_res = math.log(math.exp(config.init_residual_scale) - 1.0)
            else:
                init_res = -5.0
            self.residual_scale = nn.ParameterList(
                [nn.Parameter(torch.full((1,), init_res)) for _ in range(config.n_layer)]
            )

        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

        # Cache fused linear+CE for the common label_smoothing=0.0 path.
        # Avoids materializing [B*T, V] logits + fp32 log_softmax during training.
        if use_fused_ce and HAS_LIGER:
            self._fused_ce = LigerFusedLinearCrossEntropyLoss(
                ignore_index=-1,
                label_smoothing=0.0,
                reduction="mean",
            )
            print("[model] Liger fused linear+CE: ENABLED (label_smoothing=0.0 path)")
        elif use_fused_ce and not HAS_LIGER:
            self._fused_ce = None
            print("[model] Liger fused linear+CE: REQUESTED but liger-kernel not installed; falling back")
        else:
            self._fused_ce = None

        self.apply(self._init_weights)

    @property
    def _n_gate_targets(self) -> int:
        """How many targets own a gate vector.

        Layers 0..n_layer-1 always do. Under no_residual the output head is one
        more target, index n_layer: every innovation reaches its consumers only
        through a gate, and the head is the last block's only consumer. With a
        residual the last block writes its innovation into the stream the head
        reads, so the head owns no gates.
        """
        return self.config.n_layer + (1 if self.config.no_residual else 0)

    def _get_skip_sources(self, i: int) -> list:
        """Return the list of source layer indices that can skip-connect to layer i.

        Three layer-source patterns:
          - "contiguous": all layers in [max(0, i-max_skip), i)  — includes the immediate
                          predecessor (distance 1). Previously stopped at i-1 (distance 2
                          minimum), which left layer i-1 uncovered except by the residual
                          connection. Now that the embedding source and no-residual mode
                          are viable, every predecessor needs a gate path.
          - "log": power-of-2 distances: i-1, i-2, i-4, i-8, i-16, i-32, ...
          - "hybrid": dense short-range (distances 1-8) + log-spaced long-range (12, 16, 24, ...)

        The virtual source index -1 (raw embeddings,
        post-LN via skip_emb_ln) is prepended, exposing base_emb to every layer through
        the same gate mechanism as innovations from prior layers.
        """
        cfg = self.config
        # dist-1 (immediate predecessor) is only valid in the pure gated DAG (no_residual),
        # where there is no residual carry and every inter-layer edge must be explicitly gated.
        # With an active residual, dist-1 double-counts innovation_{n-1} (once via residual,
        # once via gate), so the minimum remains dist-2 for all residual variants.
        min_d = 1 if cfg.no_residual else 2
        if cfg.skip_pattern == "log":
            sources = []
            d = min_d
            while d <= cfg.max_router_skip and i - d >= 0:
                sources.append(i - d)
                d *= 2
            layer_sources = sorted(sources)
        elif cfg.skip_pattern == "hybrid":
            # Dense short-range: distances min_d-8, log long-range: 12, 16, 24, ...
            distances = set(range(min_d, min(9, cfg.max_router_skip + 1)))
            d = 12
            while d <= cfg.max_router_skip:
                distances.add(d)
                d = int(d * 1.5)  # 12, 18, 27, 40, 60 — fills in the mid-range better than pure 2x
            layer_sources = sorted([i - d for d in sorted(distances) if i - d >= 0])
        elif cfg.skip_pattern.startswith("custom:"):
            # Custom discrete distances: e.g., "custom:2,4,8,16"
            # User pass a comma separated list of exact backward distances.
            parts = cfg.skip_pattern.split(":")[1].split(",")
            distances = set(int(p.strip()) for p in parts if p.strip() and int(p.strip()) <= cfg.max_router_skip)
            layer_sources = sorted([i - d for d in sorted(distances) if i - d >= 0])
        else:  # "contiguous" (default)
            end = i if cfg.no_residual else i - 1
            layer_sources = list(range(max(0, i - cfg.max_router_skip), end))

        # Treat embedding as a virtual source at position -1 (unless
        # no_embedding_source, the ablation control with no such source), at distance
        # i - (-1) = i + 1. The minimum distance applies as for every other
        # source: with a residual (min_d = 2) that excludes layer 0, where the
        # residual stream x IS the raw embedding and a gate would feed it twice;
        # under no_residual (min_d = 1) nothing else carries the embedding into
        # layer 0, so layer 0 keeps it.
        #
        # The maximum distance (the pattern's reach) applies only under
        # reach_limited_embedding. Every run to date was trained without it — the
        # embedding reached every layer regardless of reach — and those checkpoints
        # depend on it: their gate tensors are shaped for it, and the trained models
        # open the embedding gates beyond the reach hardest at about two-thirds depth
        # (targets 42–49 at L64). Limiting the reach improves pre-training loss by
        # 0.033 nats and moves fine-tuned F1 within noise on three tasks
        # (docs/eval_results.md, 2026-09-29); the paper recommends it for future work.
        if cfg.no_embedding_source:
            return layer_sources
        emb_distance = i + 1
        within_reach = (not cfg.reach_limited_embedding) or emb_distance <= cfg.max_router_skip
        if emb_distance >= min_d and within_reach:
            return [-1] + layer_sources
        return layer_sources

    @staticmethod
    def _gate_name(j: int, i: int) -> str:
        """Canonical ParameterDict / stats key for the gate from source j to layer i.
        j == -1 denotes the raw-embedding virtual source.
        """
        return f'emb_to_{i}' if j == -1 else f'{j}_to_{i}'

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @disable_compile
    def _fused_ce_eager(self, x_flat: torch.Tensor, targets_flat: torch.Tensor) -> torch.Tensor:
        # Run Liger's fused linear+CE outside of Dynamo. Liger internally calls
        # `target_mask.sum().item()` which forces a graph break; treating the call as
        # an opaque eager op keeps the JIT logs clean and has no perf cost (the break
        # was happening anyway).
        return self._fused_ce(self.lm_head.weight, x_flat, targets_flat)

    def _use_fp8_innov(self, is_cuda: bool) -> bool:
        """Whether to store skip-source innovations in fp8 for this forward.

        On only for GPU inference: fp8 has no backward, so it must be off whenever a gradient is
        tracked (training), and it is a GPU-only (Triton) optimization, so it is off on CPU.
        `SKIP_FP8_INNOV=0` force-disables. This gating makes fp8 the safe default at inference while
        leaving training and the CPU fallback on bf16."""
        if self._fp8_innov_disabled or not self._fp8_innov_ok:
            return False
        return is_cuda and not torch.is_grad_enabled()

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None, label_smoothing: float = 0.1):
        B, T = idx.shape
        if T > self.config.n_context:
            raise ValueError(f"Sequence length ({T}) > n_context ({self.config.n_context})")

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        tok = self.tok_emb(idx)
        pos_emb = self.pos_emb(pos)[None, :, :]
        base_emb = self.drop(tok + pos_emb)

        # Upcast residual stream to float32 for numerical stability in deep (L64+) skip-gate stacks.
        x = base_emb.to(torch.float32)

        # fp8 innovation storage: on for GPU inference, off under autograd / on CPU (see __init__).
        use_fp8 = self._use_fp8_innov(idx.is_cuda)

        # Normalized raw-embedding source for the virtual innovations[-1] slot.
        # Cast to match the autocast dtype so it shares INNOV_DTYPE with block-produced
        # innovations in the fused Triton kernel (which requires uniform source dtype
        # across all entries of the source pool passed to the kernel).
        if self.config.max_router_skip > 0 and not self.config.no_embedding_source:
            base_emb_norm = self.skip_emb_ln(base_emb)
            if torch.is_autocast_enabled():
                base_emb_norm = base_emb_norm.to(torch.get_autocast_gpu_dtype())
            if use_fp8:
                # The kernel requires a uniform source dtype across the pool, so the embedding
                # source (innov_pool[-1]) must also be fp8 when block innovations are.
                base_emb_norm = base_emb_norm.to(torch.float8_e4m3fn)
        else:
            base_emb_norm = None

        if self.config.max_router_skip > 0:
            # Source pool keyed by gate-source index. Block-produced innovations are
            # registered under their layer index (0..L-1) as they are computed; the
            # special key -1 holds the LayerNormed raw embedding. Every gate path reads sources as
            # `innov_pool[j]` so the -1 special-case is centralized here, not at the
            # call sites.
            innov_pool = {-1: base_emb_norm} if base_emb_norm is not None else {}

            for i in range(self._n_gate_targets):
                # ══════════════════════════════════════════════════════════════════════
                # 2. GLOBAL SKIP HIGHWAYS (Receiver-controlled)
                # ══════════════════════════════════════════════════════════════════════
                # `sources` includes j == -1 (raw embeddings) — see `_get_skip_sources`.
                sources = self._layer_skip_sources[i]

                if self.config.gate_type == "cross_attn" and sources:
                    # Cross-layer attention: memory-efficient zero-allocation implementation
                    D = self.config.cross_attn_dim
                    Q = self.skip_query(self.skip_ln(x))    # (B, T, D)

                    scores_list = []
                    V_list = []
                    scale = D ** -0.5

                    # Compute keys and per-source scores without stacking massive tensors.
                    # V8.1: Use innov_pool directly to avoid version-check errors on the stack.
                    for j in sources:
                        inn_j = innov_pool[j]
                        K_j = self.skip_key(inn_j)                             # (B, T, D)
                        score_j = torch.einsum('btd,btd->bt', Q, K_j) * scale  # (B, T)
                        scores_list.append(score_j)
                        V_list.append(self.skip_value(inn_j))                  # (B, T, D)

                    # Softmax over the source dimension S
                    scores = torch.stack(scores_list, dim=-1)                  # (B, T, S)
                    weights = F.softmax(scores, dim=-1)                        # (B, T, S)
                    weight_list = torch.unbind(weights, dim=-1)                # list of (B, T)

                    # Accumulate weighted values directly into output buffer
                    output = torch.zeros_like(Q)
                    for w_j, V_j in zip(weight_list, V_list):
                        output = torch.addcmul(output, w_j.unsqueeze(-1), V_j)

                    x = x + self.skip_out(output)

                elif sources:
                    # Combined Skip Engine (Triton / Balanced Fallback)

                    # Pure gated DAG (no_residual): seed the stream from zero so this
                    # layer becomes x = Σ_s gate_{s→i}·innov_s with no ungated carry of
                    # the previous layer's stream. Every sub-path below accumulates onto
                    # this base (Triton via pool[0], fallback/projection via x += ...),
                    # so zeroing here uniformly breaks the carry. Stays float32 (x is
                    # float32 from line ~901 / prior kernel output), preserving the
                    # residual-stream dtype invariant for the Triton kernel.
                    if self.config.no_residual:
                        x = torch.zeros_like(x)

                    if True:
                        # Retrieve gate values from contiguous ParameterList (The source of truth)
                        gate_vals = F.softplus(self.layer_gate_weights[i]) # (S,) or (S, n_embd)

                        if HAS_TRITON and x.is_cuda and hasattr(torch.ops, "skiptriton"):
                            # Combined base-x and innovation reduction

                            # Zero-Source / CPU Bailout: skip engine if no skips are valid
                            s_idx_buf = getattr(self, f'_layer_sources_idx_{i}', None)
                            if s_idx_buf is None or s_idx_buf.numel() == 0:
                                pass # x remains unchanged
                            else:
                                # base_emb_norm was dtype-matched to the autocast dtype above,
                                # so the pool entries share INNOV_DTYPE for the Triton kernel.
                                source_tensors = [x] + [innov_pool[j] for j in sources]

                                if self.config.fused_layer_kernel and self.config.gate_type == "scalar":
                                    x = torch.ops.skiptriton.fused_skip_layer(gate_vals, self.BLOCK_SIZE, source_tensors)
                                else:
                                    x = torch.ops.skiptriton.fused_skip(gate_vals, s_idx_buf, self.BLOCK_SIZE, source_tensors)
                        else:
                            # Reliable Fallback using the same gate_vals
                            gate_list = torch.unbind(gate_vals, dim=0)
                            for s_idx, source_idx in enumerate(sources):
                                gate = gate_list[s_idx]
                                inn_j = innov_pool[source_idx]

                                if gate.dim() == 1:
                                    x = torch.addcmul(x, gate, inn_j)
                                else:
                                    x = x + gate * inn_j

                
                if i == self.config.n_layer:
                    # Under no_residual the head is gate target n_layer. Its stream
                    # is now built from the final window through its own gates, so
                    # the last block's innovation reaches the output the same way
                    # every other innovation reaches its consumers. No block to run.
                    break
                block = self.blocks[i]

                # Standard block: compute innovation and add residual
                attn_upd = block.attn(block.ln1(x))
                mlp_upd = block.mlp(block.ln2(x + attn_upd))
                innovation = attn_upd + mlp_upd
                
                # Mathematically correct gradients returned to standard Autograd sequence natively

                # Register this layer's innovation in the source pool under key i so
                # downstream layers can route it via `_get_skip_sources` returning i.
                # fp8 mode: store only the SKIP-SOURCE copy in fp8; the residual below still uses
                # the full-precision `innovation`, so the main stream is unquantized.
                innov_pool[i] = innovation.to(torch.float8_e4m3fn) if use_fp8 else innovation

                if self.config.learnable_residual:
                    x = F.softplus(self.residual_scale[i]) * x + innovation
                elif self.config.no_residual:
                    # Pure gated DAG: x already holds Σ_s gate_{s→i}·innov_s from the
                    # skip engine above (seeded from a zero base). The innovation enters
                    # the stream only as a gated source for downstream layers — via
                    # innov_pool[i] registered above — never added to x directly. So
                    # there is no residual update here; the dist-1 source is just one
                    # gated edge among the rest, with no double count to correct.
                    pass
                else:
                    x = x + innovation
    
        else:
            # Standard mode: sequential block execution
            if self.config.learnable_residual:
                for i, block in enumerate(self.blocks):
                    attn_upd = block.attn(block.ln1(x))
                    mlp_upd = block.mlp(block.ln2(x + attn_upd))
                    innovation = attn_upd + mlp_upd
                    x = F.softplus(self.residual_scale[i]) * x + innovation
            elif self.config.no_residual:
                for block in self.blocks:
                    attn_upd = block.attn(block.ln1(x))
                    mlp_upd = block.mlp(block.ln2(x + attn_upd))
                    innovation = attn_upd + mlp_upd
                    x = innovation
            else:
                for block in self.blocks:
                    x = block(x)
        
        x = self.ln_f(x)

        loss = None
        # Fused linear+CE only handles the cached label_smoothing value (default 0.0).
        # Skips materializing [B*T, V] logits and fp32 log_softmax (~9 GB at L64 D768 B64 T512).
        if targets is not None and self._fused_ce is not None and x.is_cuda and label_smoothing == 0.0:
            loss = self._fused_ce_eager(x.reshape(-1, x.size(-1)), targets.view(-1))
            logits = None
        else:
            logits = self.lm_head(x)
            if targets is not None:
                # Use 'sum' reduction and manual division to avoid NaN if all targets are -1
                loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, label_smoothing=label_smoothing, reduction='sum')
                n_active = (targets != -1).sum()
                loss = loss_sum / n_active.clamp(min=1)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,
    ) -> torch.Tensor:
        if idx.shape[1] == 0:
            return idx
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.n_context :]
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :] / max(1e-6, temperature)

            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx

    def config_dict(self):
        return asdict(self.config)

    def get_skip_gate_stats(self):
        """Get mean effective magnitude per skip gate.

        Keys use 1-based layer indices with L0 reserved for the raw-embedding
        source: 'L0_to_L6' (embedding→layer 6), 'L4_to_L11' (layer 3→layer 10),
        'L1' (residual scale for layer 0). These are TB display labels — internal
        checkpoint keys (_gate_name / layer_gate_weights indices) are unchanged.

        For vector gates (rank=0): mean softplus value.
        For projection gates (rank>0): the scalar volume control value.
        """
        def _label(j, i):
            return f"L0_to_L{i+1}" if j == -1 else f"L{j+1}_to_L{i+1}"

        stats = {}
        if hasattr(self, 'layer_gate_weights'):
            for i in range(self._n_gate_targets):  # includes the head under no_residual
                sources = self._layer_skip_sources[i]
                if not sources:
                    continue
                gates = self.layer_gate_weights[i]
                for idx, j in enumerate(sources):
                    stats[_label(j, i)] = F.softplus(gates[idx]).mean().item()
        if hasattr(self, 'residual_scale'):
            for i, scale in enumerate(self.residual_scale):
                stats[f'L{i+1}'] = F.softplus(scale).item()
        return stats
