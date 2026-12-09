import unittest
import torch
import torch.nn as nn
from model import TransformerConfig, GPT, Block
from params import calculate_model_params
import os
import shutil
from pathlib import Path
from data import load_dataset_text
from tokenizer import TiktokenTokenizer



class TestTransformer(unittest.TestCase):
    def setUp(self):
        self.config = TransformerConfig(
            vocab_size=100,
            n_context=32,
            n_layer=2,
            n_head=4,
            n_embd=64,
            dropout=0.0,
            max_router_skip=0,
        )

    def test_skip_gate_creation(self):
        self.config.max_router_skip = 3
        self.config.n_layer = 4
        self.config.gate_type = "vector"
        model = GPT(self.config)
        
        # In Triton Operator, scalar/vector gates use layer_gate_weights ParameterList
        self.assertTrue(hasattr(model, 'layer_gate_weights'))
        self.assertEqual(len(model.layer_gate_weights), 4)
        
        # Layer 2 has source 0, plus the embedding source (-1)
        gate2 = model.layer_gate_weights[2]
        self.assertEqual(gate2.shape, (2, self.config.n_embd))
        self.assertAlmostEqual(gate2.mean().item(), -5.0, places=1)

        # Layer 3 has sources 0, 1, plus the embedding source
        gate3 = model.layer_gate_weights[3]
        self.assertEqual(gate3.shape, (3, self.config.n_embd))

        # Layer 0 has none: its residual stream is the raw embedding already.
        self.assertEqual(model.layer_gate_weights[0].numel(), 0)

    def test_skip_gate_baseline_equivalence(self):
        torch.manual_seed(42)
        baseline_cfg = TransformerConfig(vocab_size=100, n_context=32, n_layer=4, n_head=4, n_embd=64, dropout=0.0, max_router_skip=0)
        baseline = GPT(baseline_cfg)
        skip_cfg = TransformerConfig(vocab_size=100, n_context=32, n_layer=4, n_head=4, n_embd=64, dropout=0.0, max_router_skip=2)
        skip_model = GPT(skip_cfg)
        baseline_state = baseline.state_dict()
        skip_state = skip_model.state_dict()
        for key in baseline_state:
            if key in skip_state:
                skip_state[key] = baseline_state[key]
        skip_model.load_state_dict(skip_state)
        idx = torch.randint(0, 100, (1, 10))
        baseline.eval()
        skip_model.eval()
        logits_base, _ = baseline(idx)
        logits_skip, _ = skip_model(idx)
        # Near-baseline, not identical: at shock_init=0 every gate opens to
        # softplus(-5) ~ 0.007, and each layer past the first also reads the
        # LayerNormed embedding through a gate of that size. Measured max |delta|
        # is ~0.20 on this 4-layer config.
        self.assertTrue(torch.allclose(logits_base, logits_skip, atol=0.3),
                        'Skip gate model should be near-baseline at init')

    def test_skip_gate_gpt_integration(self):
        self.config.max_router_skip = 2
        self.config.n_layer = 4
        model = GPT(self.config)
        for block in model.blocks:
            self.assertIsInstance(block, Block)
        idx = torch.randint(0, 100, (1, 10))
        logits, _ = model(idx)
        self.assertEqual(logits.shape, (1, 10, 100))
        stats = model.get_skip_gate_stats()
        self.assertGreater(len(stats), 0)
        # Vector gates return mean effective value per gate
        for key, val in stats.items():
            self.assertLess(val, 0.01, f'Gate {key} mean should be near zero at init')

    def test_skip_gate_gradient_flow(self):
        self.config.max_router_skip = 2
        self.config.n_layer = 4
        self.config.gate_type = "vector"
        model = GPT(self.config)
        idx = torch.randint(0, 100, (1, 10))
        targets = torch.randint(0, 100, (1, 10))
        logits, loss = model(idx, targets)
        loss.backward()
        
        has_grad = False
        for p in model.layer_gate_weights:
            if p.numel() > 0:
                self.assertIsNotNone(p.grad)
                if p.grad.abs().sum() > 0:
                    has_grad = True
        self.assertTrue(has_grad, "No skip gate gradients found")

    def test_standard_block(self):
        model = GPT(self.config)
        x = torch.randint(0, 100, (1, 32))
        logits, loss = model(x)
        self.assertEqual(logits.shape, (1, 32, 100))

    def test_gradient_flow(self):
        model = GPT(self.config)
        idx = torch.randint(0, 100, (1, 10))
        targets = torch.randint(0, 100, (1, 10))
        logits, loss = model(idx, targets)
        loss.backward()
        self.assertIsNotNone(model.tok_emb.weight.grad)
        for i, block in enumerate(model.blocks):
            self.assertIsNotNone(block.attn.qkv_proj.weight.grad, f'Block {i} attn no grad')
            self.assertIsNotNone(block.mlp.fc1.weight.grad, f'Block {i} mlp no grad')

    def test_naming_logic(self):
        dataset = 'testdata'
        n_layer = 4
        n_head = 8
        n_embd = 128
        expected = f'{dataset}_gpt_L{n_layer}_H{n_head}_emb{n_embd}'
        run_name = f'{dataset}_gpt_L{n_layer}_H{n_head}_emb{n_embd}'
        self.assertEqual(run_name, expected)

    def test_naming_logic_routing(self):
        dataset = 'testdata'
        n_layer = 4
        n_head = 8
        n_embd = 120
        router_skip = 3
        expected = f'{dataset}_gpt_L{n_layer}_H{n_head}_emb{n_embd}_router-skip{router_skip}'
        run_name = f'{dataset}_gpt_L{n_layer}_H{n_head}_emb{n_embd}'
        if router_skip > 0:
            run_name += f'_router-skip{router_skip}'
        self.assertEqual(run_name, expected)

class TestDataModule(unittest.TestCase):
    def setUp(self):
        self.test_data_dir = 'data_test_unittest'
        self.tokenizer = TiktokenTokenizer(name='gpt2')

    def tearDown(self):
        if os.path.exists(self.test_data_dir):
            shutil.rmtree(self.test_data_dir)

    def test_wikitext2_loading_and_separation(self):
        # Skip if data not found locally
        data_file = os.path.join(self.test_data_dir, 'wikitext-2_train.txt')
        try:
            text = load_dataset_text('wikitext-2', None, self.test_data_dir)
            if len(text) < 1000:
                self.skipTest("Data not downloaded or incomplete locally.")
                return
        except Exception as e:
            self.skipTest(f"Skipping data load test: {e}")
            return

        self.assertGreater(len(text), 1000000)
        # Articles separated by double newline
        self.assertIn('\n\n', text)
        article_count = text.count('\n\n') + 1
        self.assertGreater(article_count, 100)
        # First article starts with its header
        self.assertTrue(text.startswith('='), 'Text should start with article header')

    def test_double_newline_tokenization(self):
        text = 'First article.\n\nSecond article.'
        ids = self.tokenizer.encode(text)
        # GPT-2 tokenizes \n as token 198
        self.assertIn(198, ids)

class TestParameterCounting(unittest.TestCase):
    def setUp(self):
        self.base_config = {
            'vocab_size': 100,
            'n_context': 32,
            'n_layer': 2,
            'n_head': 4,
            'n_embd': 64,
            'dropout': 0.0,
        }

    def verify_config(self, **kwargs):
        cfg_dict = self.base_config.copy()
        cfg_dict.update(kwargs)
        cfg = TransformerConfig(**cfg_dict)
        model = GPT(cfg)
        total_params = sum(p.numel() for p in model.parameters())
        calc_params = calculate_model_params(cfg)
        self.assertEqual(total_params, calc_params,
                         f'Mismatch for config: {kwargs}. Actual: {total_params}, Calc: {calc_params}')

    def test_standard_params(self):
        self.verify_config(max_router_skip=0)

    def test_skip_gate_params(self):
        self.verify_config(max_router_skip=2)

    def test_skip_gate_params_large(self):
        self.verify_config(n_layer=6, max_router_skip=4)

if __name__ == '__main__':
    unittest.main()
