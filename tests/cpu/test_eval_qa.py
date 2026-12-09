import unittest
from contextlib import nullcontext

import torch

from model import TransformerConfig, GPT
from tokenizer import TiktokenTokenizer
from eval_qa import generate_and_score


class TestSharedQAScorer(unittest.TestCase):
    """Exercises the real generate->decode->score path of the shared QA scorer on CPU.

    generate_and_score() is the single source of truth used by BOTH evaluate.py
    and train.py's in-training metric — these tests guard the contract that keeps the
    two from drifting apart (the bug the unification was built to fix)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = TiktokenTokenizer(name="gpt2")
        # vocab_size must match the real tokenizer's id range — generate_and_score feeds
        # genuine BPE token ids (up to ~50256) through the model's embedding table.
        cfg = TransformerConfig(
            vocab_size=cls.tok.enc.n_vocab,
            n_context=64, n_layer=2, n_head=2, n_embd=32,
            dropout=0.0, max_router_skip=0,
        )
        torch.manual_seed(0)
        cls.model = GPT(cfg)
        cls.model.eval()

    def _score(self, answers):
        return generate_and_score(
            self.model, self.tok,
            ctx="Paris is the capital of France.",
            q="What is the capital of France?",
            answers=answers,
            n_context=64, device="cpu", autocast_ctx=nullcontext(),
            max_new_tokens=4,
        )

    def test_return_contract(self):
        res = self._score(["Paris", "paris"])
        for key in ("em", "f1", "pred"):
            self.assertIn(key, res)
        self.assertIsInstance(res["pred"], str)
        # EM is a 0/1 indicator; F1 is a fraction. Both must be in [0, 1].
        self.assertIn(res["em"], (0.0, 1.0))
        self.assertGreaterEqual(res["f1"], 0.0)
        self.assertLessEqual(res["f1"], 1.0)

    def test_greedy_is_deterministic(self):
        # top_k=1 + eval mode (no dropout) => identical predictions across calls.
        a = self._score(["Paris"])
        b = self._score(["Paris"])
        self.assertEqual(a["pred"], b["pred"])
        self.assertEqual(a["em"], b["em"])
        self.assertEqual(a["f1"], b["f1"])

    def test_empty_answers_does_not_crash(self):
        # train.py / evaluate.py can pass [""] for unanswerable rows; must score, not raise.
        res = self._score([""])
        self.assertIn(res["em"], (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
