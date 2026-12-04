"""SM90: SGLANG_USE_QUACK_W4A16 runs AWQ int4 linears through QuACK gemm_w4a16 at/above the token gate, Marlin below."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.arch import current_arch
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
_GROUP = 128


def _awq_pack(q: torch.Tensor) -> torch.Tensor:
    q = q.to(torch.int32).view(q.shape[0], -1, 8)
    out = torch.zeros(q.shape[0], q.shape[1], dtype=torch.int32, device=q.device)
    for i, j in enumerate(_ORDER):
        out |= q[:, :, j] << (4 * i)
    return out


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestAwqQuackW4A16Sm90(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not current_arch().is_sm(9, 0):
            raise unittest.SkipTest("NVIDIA SM90 required")

    def _layer(self, n, k, gen, enabled=True):
        from sglang.srt.hardware_backend.gpu.quantization.awq_kernels import (
            AWQMarlinLinearKernel,
        )
        from sglang.srt.layers.quantization.awq.awq import AWQMarlinConfig

        cfg = AWQMarlinConfig(
            weight_bits=4,
            group_size=_GROUP,
            zero_point=True,
            lm_head_quantized=False,
            modules_to_not_convert=None,
            full_config={},
        )
        q = torch.randint(0, 16, (k, n), device="cuda", generator=gen)
        z = torch.randint(0, 16, (k // _GROUP, n), device="cuda", generator=gen)
        s = (torch.rand(k // _GROUP, n, device="cuda", generator=gen) * 0.02 + 0.005).bfloat16()
        layer = torch.nn.Module()
        layer.qweight = torch.nn.Parameter(_awq_pack(q), requires_grad=False)
        layer.qzeros = torch.nn.Parameter(_awq_pack(z), requires_grad=False)
        layer.scales = torch.nn.Parameter(s, requires_grad=False)
        layer.input_size_per_partition, layer.output_size_per_partition = k, n
        layer.num_groups = k // _GROUP
        kernel = AWQMarlinLinearKernel(cfg)
        with (
            envs.SGLANG_USE_QUACK_W4A16.override(enabled),
            envs.SGLANG_QUACK_W4A16_MIN_TOKENS.override(64),
        ):
            kernel.process_weights_after_loading(layer)
        w = (q - z.repeat_interleave(_GROUP, 0)).float() * s.float().repeat_interleave(_GROUP, 0)
        return kernel, layer, w

    def test_gate_and_parity(self):
        gen = torch.Generator(device="cuda").manual_seed(0)
        for n, k in ((6144, 4096), (4096, 12288)):
            kernel, layer, w = self._layer(n, k, gen)
            self.assertIsNotNone(layer.quack_w4)
            for m in (1, 63, 64, 300, 2048):
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5
                ref = x.float() @ w
                with patch(
                    "quack.gemm_w4.gemm_w4a16",
                    side_effect=AssertionError("QuACK used below the gate"),
                ) if m < 64 else torch.no_grad():
                    out = kernel.apply(layer, x)
                self.assertEqual(out.shape, (m, n))
                err = ((out.float() - ref).abs().max() / ref.abs().max()).item()
                self.assertLess(err, 1e-2, f"N={n} K={k} M={m}")

    def test_off_by_default(self):
        gen = torch.Generator(device="cuda").manual_seed(1)
        _, layer, _ = self._layer(4096, 4096, gen, enabled=False)
        self.assertIsNone(layer.quack_w4)


if __name__ == "__main__":
    unittest.main()
