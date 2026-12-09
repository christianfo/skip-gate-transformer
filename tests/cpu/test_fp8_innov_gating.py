"""fp8 skip-source storage is inference-only (fp8 has no backward) and GPU-only (Triton).

These tests pin the `_use_fp8_innov` gate that makes fp8 the safe *default* at inference:
on for GPU inference, off for training (grad tracked) and off on CPU, with `SKIP_FP8_INNOV=0`
as a force-off. The decision takes `is_cuda` as an argument, so the full matrix is testable on
CPU without a GPU; the final test also drives a real CPU forward+backward to confirm the default
never engages fp8 on the CPU/training path (which would break the backward)."""
import os
import unittest

import torch

from model import TransformerConfig, GPT


def _gated_cfg():
    return TransformerConfig(
        vocab_size=100, n_context=32, n_layer=4, n_head=4, n_embd=64, dropout=0.0,
        max_router_skip=2, gate_type="scalar", learnable_residual=True,
        init_residual_scale=0.5, shock_init=0.5,
        skip_pattern="contiguous", fused_layer_kernel=True,
    )


class TestFp8InnovGating(unittest.TestCase):
    def setUp(self):
        self._saved_env = os.environ.get("SKIP_FP8_INNOV")

    def tearDown(self):
        if self._saved_env is None:
            os.environ.pop("SKIP_FP8_INNOV", None)
        else:
            os.environ["SKIP_FP8_INNOV"] = self._saved_env

    def _model(self, env=None):
        # _fp8_innov_disabled is read from the env at construction, so set it first.
        if env is None:
            os.environ.pop("SKIP_FP8_INNOV", None)
        else:
            os.environ["SKIP_FP8_INNOV"] = env
        return GPT(_gated_cfg())

    def test_default_on_for_gpu_inference(self):
        m = self._model()
        if not m._fp8_innov_ok:
            self.skipTest("this torch build has no float8_e4m3fn")
        with torch.no_grad():
            self.assertTrue(m._use_fp8_innov(is_cuda=True))   # GPU + no-grad -> fp8

    def test_off_under_grad_training(self):
        m = self._model()
        with torch.enable_grad():                              # training: grad tracked
            self.assertFalse(m._use_fp8_innov(is_cuda=True))   # -> bf16, even on GPU (no fp8 backward)

    def test_off_on_cpu(self):
        m = self._model()
        with torch.no_grad():
            self.assertFalse(m._use_fp8_innov(is_cuda=False))  # CPU fallback -> bf16

    def test_force_disabled_env(self):
        m = self._model(env="0")
        with torch.no_grad():
            self.assertFalse(m._use_fp8_innov(is_cuda=True))   # SKIP_FP8_INNOV=0 -> off

    def test_legacy_opt_in_is_the_default(self):
        # The old opt-in value =1 must still enable fp8 (it is now just the default).
        m = self._model(env="1")
        if not m._fp8_innov_ok:
            self.skipTest("this torch build has no float8_e4m3fn")
        with torch.no_grad():
            self.assertTrue(m._use_fp8_innov(is_cuda=True))

    def test_cpu_train_forward_backward_unaffected(self):
        """The default must not touch the CPU/training path: a grad-enabled CPU forward+backward
        runs (fp8 never engages here), exercising the real skip-gate math end to end."""
        m = self._model()
        idx = torch.randint(0, 100, (2, 16))
        tgt = torch.randint(0, 100, (2, 16))
        _, loss = m(idx, tgt)
        loss.backward()                                        # must not raise
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
