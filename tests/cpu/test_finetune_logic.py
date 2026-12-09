import unittest
import torch
import os
import shutil
from train import get_args, load_config_from_checkpoint

class TestFinetuneLogic(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = 'tmp_test_finetune'
        os.makedirs(self.tmp_dir, exist_ok=True)
        self.ckpt_path = os.path.join(self.tmp_dir, 'mock_ckpt.pt')

    def tearDown(self):
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

    def _make_args(self, **overrides):
        """Args stub with defaults matching get_args(); override specific fields per test."""
        class Args:
            checkpoint = self.ckpt_path
            finetune_from = None
            n_layer = 12
            n_head = 12
            n_embd = 768
            n_context = 256
            max_router_skip = 0
            gate_type = 'mlp'
            skip_pattern = 'contiguous'
            shock_init = 0.0
            router_lr_multiplier = 1.0
            learnable_residual = False
            init_residual_scale = 1.0
            reach_limited_embedding = False
            no_embedding_source = False
            out_dir = 'checkpoints'
        a = Args()
        for k, v in overrides.items():
            setattr(a, k, v)
        return a

    def test_config_inheritance(self):
        print("  [Local] Testing Fine-tune logic: Config Inheritance...")
        # 1. Save mock checkpoint
        mock_ckpt = {
            'config': {
                'n_layer': 12,
                'n_embd': 512,
                'gate_type': 'vector',
                'reach_limited_embedding': True,   # structural: sets gate-vector shapes
                'shock_init': 0.1
            },
            'dataset': 'wikitext-103'
        }
        torch.save(mock_ckpt, self.ckpt_path)

        # 2. Test loading — caller passes contradicting structural values + default recipe
        args = self._make_args(
            n_layer=4,        # contradicts checkpoint -> should be overridden to 12
            n_embd=128,       # contradicts -> 512
            gate_type='scalar',  # contradicts -> 'vector'
            reach_limited_embedding=False,  # contradicts -> True (a reach-limited trunk has 41 emb rows, not 63)
            shock_init=0.0,   # default -> should inherit 0.1
        )
        load_config_from_checkpoint(args)

        # Verify structural override
        self.assertEqual(args.n_layer, 12)
        self.assertEqual(args.n_embd, 512)
        self.assertEqual(args.gate_type, 'vector')
        self.assertEqual(args.reach_limited_embedding, True)

        # Verify recipe inheritance
        self.assertEqual(args.shock_init, 0.1)

    def test_router_lr_multiplier_NOT_inherited_from_saved_config(self):
        """Regression test for the intentional non-inheritance of router_lr_multiplier
        (decided 2026-05-30 based on empirical data: at every tested fine-tune LR
        — 1e-5, 5e-5, 1e-4 — the gate boost had no measurable F1 effect on either
        SQuAD or TriviaQA). The default fine-tune behaviour is therefore frozen
        routing (mult=1); enabling the boost is an opt-in via explicit CLI flag.

        The field IS still persisted in saved configs (for forensics — see
        train.py save sites), but it is intentionally NOT in the recipe-inheritance
        list, so a fine-tune that omits --gates-lr-multiplier gets the safe default
        regardless of what the pretrain used."""
        print("  [Local] Testing Fine-tune logic: router_lr_multiplier NOT inherited...")
        torch.save({'config': {'router_lr_multiplier': 50.0}}, self.ckpt_path)

        args = self._make_args(router_lr_multiplier=1.0)  # CLI default
        load_config_from_checkpoint(args)
        self.assertEqual(args.router_lr_multiplier, 1.0,
                         "router_lr_multiplier must NOT be inherited from the saved config. "
                         "Pretrain saved mult=50 but fine-tune defaulted to 1.0 — args must stay at 1.0.")

    def test_router_lr_multiplier_explicit_cli_value_preserved(self):
        """If the user explicitly passes --gates-lr-multiplier on the fine-tune
        command, the CLI value is the only source of truth. (With inheritance
        disabled this is now trivially true — the saved-config value is never
        consulted — but the test documents the contract.)"""
        torch.save({'config': {'router_lr_multiplier': 50.0}}, self.ckpt_path)

        args = self._make_args(router_lr_multiplier=25.0)  # explicit CLI override
        load_config_from_checkpoint(args)
        self.assertEqual(args.router_lr_multiplier, 25.0,
                         "Explicit CLI value must win — must not be clobbered by anything else.")

    def test_router_lr_multiplier_default_when_absent_in_config(self):
        """Sanity check: when the checkpoint config lacks the field entirely
        (legacy / pre-persistence checkpoints), args stays at the CLI default 1.0.
        Same effective behaviour as the non-inheritance case above — just exercises
        the missing-field path explicitly."""
        torch.save({'config': {'shock_init': 0.5}}, self.ckpt_path)  # no rlr field

        args = self._make_args(router_lr_multiplier=1.0)
        load_config_from_checkpoint(args)
        self.assertEqual(args.router_lr_multiplier, 1.0,
                         "When checkpoint config lacks the field, args stays at the CLI default.")

if __name__ == '__main__':
    unittest.main()
