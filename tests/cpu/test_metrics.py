
import unittest
import sys
import os
from pathlib import Path

# Add project root to path
root = Path(__file__).parent.parent.parent
sys.path.append(str(root))

from utils import normalize_answer, compute_f1

class TestMetrics(unittest.TestCase):
    def test_normalization(self):
        # Basic lowercase
        self.assertEqual(normalize_answer("France"), "france")
        # Article stripping
        self.assertEqual(normalize_answer("The France"), "france")
        self.assertEqual(normalize_answer("A 380 years"), "380 years")
        # Punctuation stripping
        self.assertEqual(normalize_answer("France."), "france")
        self.assertEqual(normalize_answer("France!"), "france")
        # Whitespace
        self.assertEqual(normalize_answer("  france   "), "france")

    def test_f1_basic(self):
        # Perfect match
        self.assertEqual(compute_f1("france", "france"), 1.0)
        # No overlap
        self.assertEqual(compute_f1("london", "france"), 0.0)
        # Partial overlap
        self.assertAlmostEqual(compute_f1("380 years", "about 380 years"), 0.8)

    def test_chatter_penalty(self):
        score = compute_f1("france. they were descended from norse", "france")
        self.assertAlmostEqual(score, 0.2857, places=4)

if __name__ == '__main__':
    unittest.main()
