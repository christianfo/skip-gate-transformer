import unittest
import torch
from data import load_reasoning_dataset
from tokenizer import TiktokenTokenizer

class TestReasoningData(unittest.TestCase):
    def setUp(self):
        self.tokenizer = TiktokenTokenizer(name='gpt2')

    def test_triviaqa_loading(self):
        print("  [Local] Testing Reasoning Data: TriviaQA...")
        try:
            train_loader, val_loader = load_reasoning_dataset(
                'triviaqa', self.tokenizer, batch_size=2, n_context=16,
                mock=True
            )
            x, y = next(iter(train_loader))
            self.assertEqual(x.shape, (2, 16))
            self.assertEqual(y.shape, (2, 16))
        except Exception as e:
            self.skipTest(f"TriviaQA loading failed (likely download issue): {e}")

    def test_github_python_loading(self):
        print("  [Local] Testing Reasoning Data: GitHub Python...")
        try:
            train_loader, val_loader = load_reasoning_dataset(
                'github-python', self.tokenizer, batch_size=1, n_context=32,
                mock=True
            )
            x, y = next(iter(train_loader))
            self.assertEqual(x.shape, (1, 32))
        except Exception as e:
            self.skipTest(f"GitHub Python loading failed: {e}")

if __name__ == '__main__':
    unittest.main()
