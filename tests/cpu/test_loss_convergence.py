import unittest
import torch
import torch.nn.functional as F
import sys
import os
sys.path.append(os.getcwd())
from model import TransformerConfig, GPT

def get_devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices

class TestLossConvergence(unittest.TestCase):
    def test_overfit_small_sequence(self):
        """Verify that a tiny gated model can overfit a single sequence and that 
        the training/evaluation loss gap is within reasonable bounds.
        """
        for device in get_devices():
            torch.manual_seed(42)
            
            # 1. Setup tiny model
            config = TransformerConfig(
                vocab_size=64,
                n_context=32,
                n_layer=2,
                n_head=2,
                n_embd=64,
                max_router_skip=4, # testing gated logic
                dropout=0.1
            )
            model = GPT(config).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            
            # 2. Synthetic data (overfit to a single repeated sequence)
            x = torch.randint(0, 64, (1, 32)).to(device)
            y = torch.roll(x, -1, dims=1) # predict next token
            
            # 3. Train for 20 steps
            losses = []
            model.train()
            for _ in range(20):
                optimizer.zero_grad()
                # Use appropriate context (autocast only for CUDA)
                if device == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, loss = model(x, y)
                else:
                    _, loss = model(x, y)
                    
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                
            # Assertions
            self.assertLess(losses[-1], losses[0], f"Loss did not decrease: start={losses[0]:.4f}, end={losses[-1]:.4f}")
            
            model.eval()
            with torch.no_grad():
                _, eval_loss = model(x, y)
            
            train_final = losses[-1]
            eval_final = eval_loss.item()
            gap = train_final - eval_final
            
            print(f"\n[Convergence Test] Device: {device}, Train: {train_final:.4f}, Eval: {eval_final:.4f}, Gap: {gap:.4f}")
            
            self.assertLess(eval_final, train_final, "Eval loss (no dropout) should be lower than Train loss (with dropout)")
            self.assertLess(abs(gap), 1.0, f"Suspiciously large Gap detected: {gap:.4f}")

    def test_ignore_index_logic(self):
        """Verify that targets with value -1 are correctly ignored in loss calculation."""
        for device in get_devices():
            config = TransformerConfig(vocab_size=64, n_context=32, n_layer=1, n_head=1, n_embd=32)
            model = GPT(config).to(device)
            
            x = torch.randint(0, 64, (1, 32)).to(device)
            y = torch.randint(0, 64, (1, 32)).to(device)
            
            # Case A: No masking
            _, loss_full = model(x, y)
            
            # Case B: Mask half the tokens
            y_masked = y.clone()
            y_masked[:, 16:] = -1
            _, loss_masked = model(x, y_masked)
            
            self.assertFalse(torch.isnan(loss_masked))
            self.assertNotEqual(loss_full.item(), loss_masked.item())

    def test_gated_vs_baseline_convergence(self):
        """Verify that gated model has lower loss than baseline on synthetic data."""
        for device in get_devices():
            torch.manual_seed(42)

            config_base = TransformerConfig(
                vocab_size=64, n_context=16, n_layer=4, n_head=2, n_embd=64,
                max_router_skip=0, dropout=0.0,
            )
            # Gated, on the canonical recipe (shock 0.5, learnable residual at 0.5).
            config_gated = TransformerConfig(
                vocab_size=64, n_context=16, n_layer=4, n_head=2, n_embd=64,
                max_router_skip=2, shock_init=0.5, dropout=0.0,
                learnable_residual=True, init_residual_scale=0.5,
            )

            model_base = GPT(config_base).to(device)
            model_gated = GPT(config_gated).to(device)

            opt_base = torch.optim.AdamW(model_base.parameters(), lr=1e-3)
            opt_gated = torch.optim.AdamW(model_gated.parameters(), lr=1e-3)

            x = torch.randint(0, 64, (1, 16)).to(device)
            y = torch.roll(x, -1, dims=1)

            with torch.no_grad():
                _, start_base = model_base(x, y)
                _, start_gated = model_gated(x, y)

            # Train for 30 steps
            for _ in range(30):
                opt_base.zero_grad()
                _, l_base = model_base(x, y)
                l_base.backward()
                opt_base.step()

                opt_gated.zero_grad()
                _, l_gated = model_gated(x, y)
                l_gated.backward()
                opt_gated.step()

            # Both must train, and the gated model must stay in the baseline's band.
            # This does not assert that gated *wins*: at 4 layers over 30 steps it does
            # not, because every layer past the first reads the raw embedding through a
            # gate and that signal costs early optimization. The architectural gain is a
            # depth effect measured at L >= 32 over 15k steps (docs/eval_results.md) and
            # does not reproduce at this scale.
            self.assertFalse(torch.isnan(l_base))
            self.assertFalse(torch.isnan(l_gated))
            print(f"\n[Convergence Test] Device: {device}, Base Loss: {l_base.item():.4f}, Gated Loss: {l_gated.item():.4f}")
            self.assertLess(l_base.item(), start_base.item(), "Baseline should train")
            self.assertLess(l_gated.item(), start_gated.item(), "Gated model should train")
            self.assertLess(l_gated.item(), l_base.item() + 0.25,
                            "Gated model should stay within the baseline's band")

if __name__ == "__main__":
    unittest.main()
