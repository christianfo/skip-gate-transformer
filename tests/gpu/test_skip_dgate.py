"""GPU correctness for the skip_dgate backward path (train.py --profile-decomp).

skip_dgate lets the fused-skip backward skip computing d_gate (and the ~60GB innovation re-read it
needs), for the training-loop backward decomposition. It MUST leave dP (d_innov) — and therefore
every non-gate gradient — bit-identical to a normal backward; only the gate weights lose their
gradient (they're frozen). If skip_dgate perturbed dP, the decomposition would be measuring the
wrong thing, so this invariant is load-bearing.

skip_dgate fires when gates.requires_grad is False. We compare a frozen-gate model against a
normal model (same weights) and assert every non-gate parameter gradient matches.

Run on Colab:  python -m pytest tests/gpu/test_skip_dgate.py -v -s
"""
import pytest
import torch

from model import TransformerConfig, GPT

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA + Triton")


def _cfg():
    return TransformerConfig(
        vocab_size=64, n_context=32, n_layer=6, n_head=4, n_embd=64,
        dropout=0.0, max_router_skip=4, gate_type="scalar",
        learnable_residual=True, init_residual_scale=0.5, shock_init=0.5,
        skip_pattern="contiguous",
    )


def _grads(model, idx, tgt):
    _, loss = model(idx, tgt)
    model.zero_grad()
    loss.backward()
    return {n: (p.grad.detach().clone() if p.grad is not None else None)
            for n, p in model.named_parameters()}


def test_skip_dgate_leaves_dP_and_all_other_grads_identical():
    torch.manual_seed(0)
    dev = "cuda"
    m_normal = GPT(_cfg()).to(dev).eval()
    m_frozen = GPT(_cfg()).to(dev).eval()
    m_frozen.load_state_dict(m_normal.state_dict())
    # freeze gates → gates.requires_grad False → skip_dgate fires in the fused-skip backward
    for name, p in m_frozen.named_parameters():
        if "layer_gate_weights" in name:
            p.requires_grad_(False)

    idx = torch.randint(0, 64, (4, 32), device=dev)
    tgt = torch.randint(0, 64, (4, 32), device=dev)
    g_normal = _grads(m_normal, idx, tgt)
    g_frozen = _grads(m_frozen, idx, tgt)

    worst = 0.0
    for n, gn in g_normal.items():
        if "layer_gate_weights" in n:
            # the only difference allowed: frozen gates get no grad
            assert g_frozen[n] is None, f"{n}: frozen gate unexpectedly got a grad"
            continue
        gf = g_frozen[n]
        assert gf is not None, f"{n}: grad present in normal run, missing under skip_dgate"
        # dP and everything downstream must be bit-identical (same kernel dP path, d_gate just
        # not computed). Tolerances tight — any real difference means skip_dgate corrupted dP.
        assert torch.allclose(gn, gf, atol=1e-5, rtol=1e-5), (
            f"{n}: grad differs under skip_dgate (max {(gn - gf).abs().max().item():.3e}) — "
            f"skip_dgate must NOT change dP")
        worst = max(worst, (gn - gf).abs().max().item())
    print(f"  [skip_dgate] OK — worst non-gate grad diff {worst:.3e} (frozen gates correctly None)")
