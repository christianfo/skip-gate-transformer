import unittest
import torch
from model import GPT, TransformerConfig
from params import calculate_model_params

class TestGraph(unittest.TestCase):
    def test_gate_type_scalar(self):
        self._check_gate_type("scalar", shock_init=0.5)

    def test_gate_type_cross_attn(self):
        self._check_gate_type("cross_attn", cross_attn_dim=32)

    def test_gate_type_cross_attn_large(self):
        self._check_gate_type("cross_attn", cross_attn_dim=64)

    def _check_gate_type(self, gate_type, **extra_cfg):
        cfg = TransformerConfig(
            vocab_size=100, n_context=16, n_layer=8, n_head=2, n_embd=32,
            max_router_skip=7, gate_type=gate_type,
            **extra_cfg,
        )
        model = GPT(cfg)

        # Forward + backward
        x = torch.randint(0, 100, (2, 16))
        logits, loss = model(x)
        logits.sum().backward()

        # Verify gradients flow through skip mechanism
        if gate_type == "cross_attn":
            grad_params = ["skip_query", "skip_key", "skip_value", "skip_out"]
            for name in grad_params:
                param = getattr(model, name)
                has_grad = param.weight.grad is not None and param.weight.grad.abs().sum() > 0
                self.assertTrue(has_grad, f"{name} has no gradient!")
        else:
            # Check both old-style dict and new-style ParameterList
            grad_count = 0
            if hasattr(model, 'layer_gate_weights'):
                grad_count += sum(1 for p in model.layer_gate_weights if p.grad is not None and p.grad.abs().sum() > 0)
            
            self.assertGreater(grad_count, 0, f"No gradients found for {gate_type} gates")


class TestPureGatedDAG(unittest.TestCase):
    """no_residual = pure gated DAG: x = Σ_s gate_{s→i}·innov_s, no ungated carry.

    Exercises the real CPU fallback forward/backward (no mocking of the gate math).
    """

    def _make_config(self, **overrides):
        cfg = dict(
            vocab_size=100, n_context=16, n_layer=6, n_head=2, n_embd=32,
            max_router_skip=5, gate_type="scalar",
            no_residual=True, shock_init=0.5,
        )
        cfg.update(overrides)
        return TransformerConfig(**cfg)

    def test_rejects_learnable_residual(self):
        with self.assertRaises(ValueError):
            GPT(self._make_config(learnable_residual=True))

    def test_requires_skips(self):
        with self.assertRaises(ValueError):
            GPT(self._make_config(max_router_skip=0))

    def test_last_block_trains(self):
        """Regression: the output head is gate target n_layer under no_residual.

        Before this, the head read the stream built for the last block, so the
        last block's innovation was computed, pooled and never consumed: zero
        gradient reached it and scrambling its weights left the logits unchanged.
        """
        model = GPT(self._make_config())
        self.assertEqual(len(model.layer_gate_weights), model.config.n_layer + 1)

        x = torch.randint(0, 100, (2, 16))
        y = torch.randint(0, 100, (2, 16))
        _, loss = model(x, y)
        loss.backward()
        last = sum(p.grad.abs().sum().item()
                   for p in model.blocks[-1].parameters() if p.grad is not None)
        self.assertGreater(last, 0.0, "last block receives no gradient under no_residual")

        model.eval()
        with torch.no_grad():
            before, _ = model(x)
            for p in model.blocks[-1].parameters():
                p.add_(torch.randn_like(p))
            after, _ = model(x)
        self.assertGreater((before - after).abs().max().item(), 0.0,
                           "logits ignore the last block under no_residual")

    def test_gradients_flow_through_gates(self):
        model = GPT(self._make_config())
        x = torch.randint(0, 100, (2, 16))
        logits, _ = model(x)
        logits.sum().backward()

        grad_count = sum(
            1 for p in model.layer_gate_weights
            if p.grad is not None and p.grad.abs().sum() > 0
        )
        self.assertGreater(grad_count, 0, "No gradient reached the skip gates in pure-DAG mode")

    def test_closed_gates_sever_input(self):
        # With every gate ≈ 0 and no ungated carry, nothing flows from the embeddings:
        # the output must be (near) identical for two different inputs. This is the
        # property that the old `x = x + innovation` residual would have violated.
        model = GPT(self._make_config())
        model.eval()
        with torch.no_grad():
            for p in model.layer_gate_weights:
                p.fill_(-30.0)  # softplus(-30) ≈ 1e-13 → gates effectively closed

        a = torch.randint(0, 100, (1, 16))
        b = torch.randint(0, 100, (1, 16))
        with torch.no_grad():
            logits_a, _ = model(a)
            logits_b, _ = model(b)
        self.assertTrue(
            torch.allclose(logits_a, logits_b, atol=1e-4),
            "Closed gates should sever the input — a residual carry is leaking embeddings through",
        )

    def test_open_gates_carry_input(self):
        # Positive control: with gates open (shock_init=0.5), the gated path must
        # actually transmit token information, so different inputs differ in output.
        model = GPT(self._make_config())
        model.eval()
        a = torch.zeros(1, 16, dtype=torch.long)
        b = torch.full((1, 16), 7, dtype=torch.long)
        with torch.no_grad():
            logits_a, _ = model(a)
            logits_b, _ = model(b)
        self.assertFalse(
            torch.allclose(logits_a, logits_b, atol=1e-4),
            "Open gates should transmit input through the DAG, but outputs are identical",
        )


if __name__ == '__main__':
    unittest.main()


class TestEmbeddingSourceMinimumDistance(unittest.TestCase):
    """The embedding sits at virtual index -1, i.e. distance i+1 from layer i, and
    obeys the same minimum distance as any other source."""

    def _cfg(self, **overrides):
        cfg = dict(vocab_size=100, n_context=16, n_layer=4, n_head=2, n_embd=32,
                   max_router_skip=3, gate_type="scalar", shock_init=0.5)
        cfg.update(overrides)
        return TransformerConfig(**cfg)

    def test_residual_model_skips_layer_zero(self):
        """min_d = 2, so layer 0 gets no embedding gate: its residual stream is the
        raw embedding already, and a gate would feed it twice."""
        m = GPT(self._cfg(learnable_residual=True))
        self.assertNotIn(-1, m._get_skip_sources(0))
        self.assertIn(-1, m._get_skip_sources(1))
        self.assertEqual(m.layer_gate_weights[0].numel(), 0)

    def test_no_residual_model_keeps_layer_zero(self):
        """Regression: min_d = 1 under no_residual, so distance 1 is legal and layer
        0 keeps its embedding gate — nothing else carries the embedding into it.
        Hard-coding i >= 1 made checkpoints trained this way unloadable
        (size mismatch for layer_gate_weights.0, shape [1] against [0])."""
        m = GPT(self._cfg(no_residual=True))
        self.assertIn(-1, m._get_skip_sources(0))
        self.assertEqual(m.layer_gate_weights[0].numel(), 1)

    def test_reach_limited_embedding_stops_at_the_reach(self):
        """Under reach_limited_embedding the embedding is a source only at
        distance i+1 <= max_router_skip, like any other source. Off (the default)
        it reaches every layer past the minimum distance, which is what every
        trained checkpoint was built with."""
        off = GPT(self._cfg(learnable_residual=True, n_layer=8, max_router_skip=4))
        on = GPT(self._cfg(learnable_residual=True, n_layer=8, max_router_skip=4,
                           reach_limited_embedding=True))
        fed = lambda m: [i for i in range(m.config.n_layer) if -1 in m._get_skip_sources(i)]
        self.assertEqual(fed(off), [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(fed(on), [1, 2, 3])          # i + 1 <= 4
        for m in (off, on):
            self.assertEqual(sum(p.numel() for p in m.parameters()),
                             calculate_model_params(m.config))

    def test_no_embedding_source_has_no_embedding_gates(self):
        """Under no_embedding_source the embedding is never a source: no target
        lists -1, there is no skip_emb_ln, the parameter count agrees, and the
        forward pass runs. The layer-to-layer gates are untouched."""
        on = GPT(self._cfg(learnable_residual=True, n_layer=8, max_router_skip=4,
                           no_embedding_source=True))
        off = GPT(self._cfg(learnable_residual=True, n_layer=8, max_router_skip=4))
        for i in range(8):
            self.assertNotIn(-1, on._get_skip_sources(i))
            self.assertEqual(on._get_skip_sources(i),
                             [j for j in off._get_skip_sources(i) if j != -1])
        self.assertFalse(hasattr(on, "skip_emb_ln"))
        self.assertEqual(sum(p.numel() for p in on.parameters()),
                         calculate_model_params(on.config))
        out = on(torch.randint(0, 100, (2, 16)))
        logits = out[0] if isinstance(out, tuple) else out
        self.assertEqual(tuple(logits.shape), (2, 16, 100))

    def test_no_residual_needs_the_embedding_source(self):
        with self.assertRaises(ValueError):
            GPT(self._cfg(no_residual=True, no_embedding_source=True))

    def test_param_count_matches_the_model_either_way(self):
        for kw in ({"learnable_residual": True}, {"no_residual": True}):
            cfg = self._cfg(**kw)
            with self.subTest(**kw):
                self.assertEqual(sum(p.numel() for p in GPT(cfg).parameters()),
                                 calculate_model_params(cfg))
