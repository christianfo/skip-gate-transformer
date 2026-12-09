"""Tests for `utils.format_squad_sample` — the QA prompt builder used by all
QA datasets (SQuAD, TriviaQA, HotpotQA).

These tests lock down the tail-preservation invariant that the QA data adapters
rely on. The 2026-05-31 investigation discovered that several adapters had an
upstream 800-char cap on the context, leaving roughly half the model's context
budget unused. That cap was removed once we verified `format_squad_sample`
correctly tail-truncates the tokenized context to fit n_context — i.e. the
end of a long context (where the answer typically lives in extractive QA) is
always preserved, regardless of how long the upstream string is.

If a future change breaks the tail-preservation invariant, the QA adapters
will silently start losing the parts of the context the model needs most.
These tests are the regression guard."""

import unittest

from utils import format_squad_sample
from tokenizer import TiktokenTokenizer


class TestFormatSquadSample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = TiktokenTokenizer(name="gpt2")

    def _decoded(self, tokens):
        # Strip the leading/trailing EOT framing so decoded text reads naturally
        eot = self.tok.enc.eot_token
        body = [t for t in tokens if t != eot]
        return self.tok.enc.decode(body)

    def test_short_context_unchanged(self):
        """A context that comfortably fits in n_context should appear in the
        output verbatim. Catches accidental truncation of inputs that don't
        need to be truncated."""
        ctx = "Paris is the capital of France."
        q = "What is the capital of France?"
        a = "Paris"
        tokens = format_squad_sample(ctx, q, a, self.tok, n_context=128, include_eot=False)
        out = self._decoded(tokens)
        self.assertIn(ctx, out, "Short context must appear verbatim in the formatted prompt.")
        self.assertIn(q, out)
        self.assertIn(a, out)

    def test_long_context_tail_preserved(self):
        """A context much longer than n_context must keep the TAIL — the end of
        the context, where extractive-QA answers typically live. This is the
        invariant the QA adapters rely on after removing the upstream 800-char
        caps."""
        # Build a long context: lots of filler followed by a marker phrase at the very end.
        filler = ("The quick brown fox jumps over the lazy dog. " * 200).strip()  # ~9000 chars
        marker = "The answer to the riddle is forty-two."
        ctx = filler + " " + marker

        q = "What is the answer to the riddle?"
        a = "forty-two"
        tokens = format_squad_sample(ctx, q, a, self.tok, n_context=128, include_eot=False)
        out = self._decoded(tokens)

        # The tail (containing the marker) must be present
        self.assertIn(marker, out,
                      "Tail of long context must be preserved — format_squad_sample "
                      "must keep the END of the tokenized context, not the beginning.")
        # The question and answer must also be present
        self.assertIn(q, out)
        self.assertIn(a, out)
        # The head of the context (filler from the very start) need not be present and
        # likely isn't — but verify the prompt is actually shorter than the input,
        # i.e. truncation happened.
        self.assertLess(len(self._decoded(tokens)), len(ctx),
                        "A 9000-char context should not fit at n_context=128 without truncation.")

    def test_output_fits_n_context_inference_mode(self):
        """In inference mode (a=None), output must fit in exactly n_context tokens —
        this is what evaluate.py passes to model.generate as the prompt budget."""
        ctx = "filler. " * 5000  # ~40K chars, vastly exceeds any reasonable n_context
        q = "What?"
        for n in (64, 128, 256, 512):
            tokens = format_squad_sample(ctx, q, a=None, tokenizer=self.tok,
                                         n_context=n, include_eot=False)
            self.assertLessEqual(
                len(tokens), n,
                f"Inference-mode (a=None) produced {len(tokens)} tokens at n_context={n} — "
                f"must be ≤ n_context."
            )

    def test_output_fits_training_budget(self):
        """In training mode (a is set), output is sized for the dataloader's
        (input, target) split — at most n_context + 1 tokens so that
        x = tokens[:n_context] and y = tokens[1:n_context+1] are both well-defined
        (see data.py:97-102 for the consuming logic)."""
        ctx = "filler. " * 5000
        q = "What?"
        a = "Answer"
        for n in (64, 128, 256, 512):
            tokens = format_squad_sample(ctx, q, a, self.tok, n_context=n, include_eot=False)
            self.assertLessEqual(
                len(tokens), n + 1,
                f"Training-mode produced {len(tokens)} tokens at n_context={n} — "
                f"must be ≤ n_context + 1 (the dataloader x/y budget)."
            )

    def test_suffix_intact_under_truncation(self):
        """The 'Question: ... Answer:' suffix must NEVER be truncated, even when
        the context is too long. The suffix is what tells the model what to do —
        losing it would silently break supervision/generation."""
        ctx = "filler. " * 5000
        q = "What is the meaning of life?"
        a = "42"
        tokens = format_squad_sample(ctx, q, a, self.tok, n_context=64, include_eot=False)
        out = self._decoded(tokens)
        self.assertIn(q, out, "Question text must be intact regardless of context length.")
        self.assertIn(a, out, "Answer text must be intact regardless of context length.")
        self.assertIn("Answer:", out, "'Answer:' marker must always be present.")

    def test_no_answer_eval_mode(self):
        """When a is None (eval mode — model generates the answer), the output
        ends after 'Answer:' with no answer body or EOT."""
        ctx = "Paris is the capital of France."
        q = "What is the capital of France?"
        tokens = format_squad_sample(ctx, q, None, self.tok, n_context=64, include_eot=False)
        out = self._decoded(tokens)
        self.assertIn("Answer:", out)
        # Should not have an EOT appended in eval mode
        self.assertNotEqual(tokens[-1], self.tok.enc.eot_token,
                            "Eval mode (a=None) must not append EOT after the prompt.")


if __name__ == "__main__":
    unittest.main()
