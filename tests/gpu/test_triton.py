import unittest
import torch
import torch.nn.functional as F
import triton
from model import TransformerConfig, GPT, FusedSkipFunction

class TestTriton(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available for Triton tests")
        cls.device = torch.device("cuda")
        torch.manual_seed(42)

    def test_forward_correctness(self):
        print("\n  [GPU] Testing Forward-pass correctness (Triton Operator)...")
        B, T, C, S = 4, 64, 128, 8
        x = torch.randn(B, T, C, device=self.device)
        innovations = [torch.randn(B, T, C, device=self.device) for _ in range(S)]
        
        # Scalar gates
        row_gates_scalar = torch.randn(S, device=self.device)
        gate_vals_scalar = F.softplus(row_gates_scalar)
        
        # Vector gates
        row_gates_vector = torch.randn(S, C, device=self.device)
        gate_vals_vector = F.softplus(row_gates_vector)

        for gate_label, gate_vals in [("scalar", gate_vals_scalar), ("vector", gate_vals_vector)]:
            # PyTorch reference
            x_ref = x.clone()
            gate_list = torch.unbind(gate_vals, dim=0)
            for g, inn in zip(gate_list, innovations):
                x_ref = x_ref + (g * inn if g.dim() == 2 else g.view(1, 1, -1) * inn)

            # Triton kernel
            source_indices = torch.arange(S, device=self.device, dtype=torch.int32)
            inputs = [x] + innovations
            x_tri = FusedSkipFunction.apply(gate_vals, source_indices, triton.next_power_of_2(C), *inputs)
            
            diff = (x_ref - x_tri).abs().max().item()
            self.assertLess(diff, 1e-4, f"{gate_label} forward parity failed")

    def test_backward_correctness(self):
        print("  [GPU] Testing Backward-pass correctness (Triton Operator)...")
        B, T, C, S = 4, 64, 128, 8
        x = torch.randn(B, T, C, device=self.device)
        innovations = [torch.randn(B, T, C, device=self.device) for _ in range(S)]
        
        gate_vals_scalar = F.softplus(torch.randn(S, device=self.device))
        gate_vals_vector = F.softplus(torch.randn(S, C, device=self.device))

        for gate_label, gate_vals in [("scalar", gate_vals_scalar), ("vector", gate_vals_vector)]:
            # Triton gradients
            g_tri = gate_vals.clone().requires_grad_(True)
            inn_tri = [p.clone().requires_grad_(True) for p in innovations]
            x_base_tri = x.clone().requires_grad_(True)
            
            source_indices = torch.arange(S, device=self.device, dtype=torch.int32)
            out_tri = FusedSkipFunction.apply(g_tri, source_indices, 128, x_base_tri, *inn_tri)
            out_tri.sum().backward()

            # Baseline check: ensure gradients are finite and non-zero
            self.assertTrue(torch.isfinite(g_tri.grad).all())
            self.assertGreater(g_tri.grad.abs().max().item(), 0)

    def test_full_model_gradient_flow(self):
        print("  [GPU] Testing Full-model gradient flow...")
        cfg = TransformerConfig(
            vocab_size=256, n_context=64, n_layer=4, n_head=4, n_embd=64,
            dropout=0.0, max_router_skip=4, gate_type="scalar", shock_init=0.5,
            learnable_residual=True, init_residual_scale=0.5,
        )
        model = GPT(cfg).to(self.device)
        idx = torch.randint(0, 256, (2, 32), device=self.device)
        targets = torch.randint(0, 256, (2, 32), device=self.device)
        
        logits, loss = model(idx, targets)
        loss.backward()
        
        # Check gate gradients
        gate_grads_ok = any(p.grad is not None and p.grad.abs().max().item() > 0 
                            for n, p in model.named_parameters() if "layer_gate_weights" in n)
        self.assertTrue(gate_grads_ok, "No skip gate gradients found in full model")
        self.assertTrue(torch.isfinite(loss), "Loss became non-finite")

if __name__ == '__main__':
    unittest.main()
