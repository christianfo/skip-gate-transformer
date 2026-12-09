import unittest
import torch
from model import TransformerConfig, GPT

class TestSkipGateGrads(unittest.TestCase):
    def test_gradients(self):
        print("  [GPU] Testing gradients for Skip Gate weights...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        cfg = TransformerConfig(
            vocab_size=100,
            n_context=16,
            n_layer=4,
            n_head=4,
            n_embd=64,
            max_router_skip=2,
        )
        
        model = GPT(cfg).to(device)
        
        # Test with and without compile if possible
        input_ids = torch.randint(0, 100, (2, 16), device=device)
        targets = torch.randint(0, 100, (2, 16), device=device)
        
        logits, loss = model(input_ids, targets)
        loss.backward()
        
        # Check gradients
        has_grad = False
        for i in range(cfg.n_layer):
            if hasattr(model, 'layer_gate_weights') and i < len(model.layer_gate_weights):
                grad = model.layer_gate_weights[i].grad
                if grad is not None and grad.norm().item() > 0:
                    has_grad = True
        
        self.assertTrue(has_grad, "No non-zero gradients found for skip gate weights")

if __name__ == "__main__":
    unittest.main()
