import unittest
import torch
import torch.nn.functional as F
from model import TransformerConfig, GPT, FusedSkipFunction

class TestTracingParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"

    def test_tracing_parity(self):
        print("  [GPU] Testing parity between standard and Skip-Gate Engine backward paths...")
        B, T, C = 2, 4, 8
        S = 3
        
        # Inputs
        gates = torch.randn(S, device=self.device).sigmoid().requires_grad_(True)
        x = torch.randn(B, T, C, device=self.device).requires_grad_(True)
        innovations = [torch.randn(B, T, C, device=self.device).requires_grad_(True) for _ in range(S)]
        grad_out = torch.randn(B, T, C, device=self.device)
        source_indices = torch.arange(S, device=self.device, dtype=torch.int32)

        # 1. Triton Operator / Fallback path
        inputs = [x] + innovations
        out_std = FusedSkipFunction.apply(gates, source_indices, 8, *inputs)
        out_std.backward(grad_out, retain_graph=True)
        
        grad_gates_std = gates.grad.clone()
        grad_inns_std = [inn.grad.clone() for inn in innovations]
        
        # Reset grads
        gates.grad.zero_()
        for inn in innovations:
            inn.grad.zero_()

        # 2. Comparison path
        out_trace = FusedSkipFunction.apply(gates, source_indices, 128, *inputs)
        out_trace.backward(grad_out)
        
        grad_gates_trace = gates.grad.clone()
        grad_inns_trace = [inn.grad.clone() for inn in innovations]

        # Check Parity
        self.assertTrue(torch.allclose(grad_gates_std, grad_gates_trace, atol=1e-5), "Gate gradients mismatch")
        for s, t in zip(grad_inns_std, grad_inns_trace):
            self.assertTrue(torch.allclose(s, t, atol=1e-5), "Innovation gradients mismatch")

if __name__ == "__main__":
    unittest.main()
