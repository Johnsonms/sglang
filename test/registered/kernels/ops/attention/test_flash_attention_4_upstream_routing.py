import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention import flash_attention_v4_upstream as routing
from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _has_upstream_package() -> bool:
    try:
        import flash_attn.cute  # noqa: F401
    except ImportError:
        return False
    return True


class _ImplOverride:
    def __init__(self, impl):
        self._override = envs.SGLANG_FA4_IMPL.override(impl)

    def __enter__(self):
        self._override.__enter__()
        routing._requested_impl.cache_clear()
        routing.reset_route_counts()

    def __exit__(self, *exc):
        self._override.__exit__(*exc)
        routing._requested_impl.cache_clear()


def _features(q, k=None, **overrides):
    features = dict(
        q=q,
        k=q if k is None else k,
        qv=None,
        descale_given=False,
        sf_given=False,
        rel_bias_given=False,
    )
    features.update(overrides)
    return features


class TestFa4RoutingDecision(CustomTestCase):
    def setUp(self):
        self.q = torch.empty(4, 2, 128, dtype=torch.bfloat16, device="cuda")

    def test_default_is_vendored(self):
        with _ImplOverride("vendored"):
            self.assertEqual(
                routing.select_impl(**_features(self.q)), ("vendored", "default")
            )

    def test_invalid_value_raises(self):
        with _ImplOverride("other"):
            with self.assertRaises(ValueError):
                routing.select_impl(**_features(self.q))

    def test_missing_package_falls_back(self):
        with (
            _ImplOverride("upstream"),
            mock.patch.object(routing, "_upstream_module", return_value=None),
        ):
            self.assertEqual(
                routing.select_impl(**_features(self.q)),
                ("vendored", "package_missing"),
            )

    @unittest.skipUnless(_has_upstream_package(), "flash-attn-4 not installed")
    def test_fallback_reasons(self):
        fp8 = torch.empty(4, 2, 128, dtype=torch.float8_e4m3fn, device="cuda")
        cases = {
            "rel_bias": _features(self.q, rel_bias_given=True),
            "mxfp8_block_scales": _features(self.q, sf_given=True),
            "fp8_kv_mixed_q": _features(self.q, k=fp8, descale_given=True),
        }
        with (
            _ImplOverride("upstream"),
            mock.patch.object(routing, "_device_arch", return_value=100),
        ):
            for reason, features in cases.items():
                with self.subTest(reason=reason):
                    self.assertEqual(
                        routing.select_impl(**features), ("vendored", reason)
                    )
            self.assertEqual(
                routing.select_impl(**_features(self.q)), ("upstream", "ok")
            )
        with (
            _ImplOverride("upstream"),
            mock.patch.object(routing, "_device_arch", return_value=120),
        ):
            self.assertEqual(
                routing.select_impl(**_features(self.q)), ("vendored", "arch")
            )
        with (
            _ImplOverride("upstream"),
            mock.patch.object(routing, "_device_arch", return_value=90),
        ):
            self.assertEqual(
                routing.select_impl(**_features(fp8, descale_given=True)),
                ("vendored", "fp8_non_sm100"),
            )
            hd512 = torch.empty(4, 2, 512, dtype=torch.bfloat16, device="cuda")
            self.assertEqual(
                routing.select_impl(**_features(hd512)), ("vendored", "hd512_sm90")
            )


@unittest.skipUnless(_has_upstream_package(), "flash-attn-4 not installed")
@unittest.skipIf(
    torch.cuda.get_device_capability() < (10, 0), "upstream route is checked on SM100"
)
class TestFa4RoutingRuns(CustomTestCase):
    def _varlen(self, **kwargs):
        torch.manual_seed(0)
        seqlens = [37, 128, 300]
        cu = torch.tensor([0, 37, 165, 465], dtype=torch.int32, device="cuda")
        total = sum(seqlens)
        q = torch.randn(total, 8, 128, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(total, 2, 128, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(total, 2, 128, dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(q)
        result = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=max(seqlens),
            max_seqlen_k=max(seqlens),
            causal=True,
            out=out,
            **kwargs,
        )
        return result, out

    def test_upstream_matches_vendored_and_writes_out(self):
        with _ImplOverride("vendored"):
            ref, _ = self._varlen()
        with _ImplOverride("upstream"):
            res, out = self._varlen()
            self.assertEqual(routing.get_route_counts(), {("upstream", "ok"): 1})
        self.assertEqual(res.data_ptr(), out.data_ptr())
        torch.testing.assert_close(res, ref, atol=2e-2, rtol=0)

    def test_rel_bias_call_counts_a_fallback(self):
        with (
            _ImplOverride("upstream"),
            mock.patch(
                "sglang.kernels.ops.attention.flash_attention_v4._flash_attn_varlen_func",
                side_effect=lambda **kw: (kw["out"], None),
            ) as vendored,
        ):
            self._varlen(rel_bias=torch.zeros(1, device="cuda"))
            vendored.assert_called_once()
            self.assertEqual(routing.get_route_counts(), {("vendored", "rel_bias"): 1})


if __name__ == "__main__":
    unittest.main()
