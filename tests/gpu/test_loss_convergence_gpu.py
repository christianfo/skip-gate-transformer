import unittest
import sys
import os
sys.path.append(os.getcwd())
from tests.cpu.test_loss_convergence import TestLossConvergence

class TestLossConvergenceGPU(TestLossConvergence):
    """Inherits the loss convergence tests to execute during the GPU/Triton test phase."""
    pass

if __name__ == "__main__":
    unittest.main()
