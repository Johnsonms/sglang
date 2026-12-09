import os
import sys
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention import flash_attention_v4_upstream as routing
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
        cases = [
            ("rel_bias", _features(self.q, rel_bias_given=True)),
            ("mxfp8_block_scales", _features(self.q, sf_given=True)),
            ("fp8_kv_mixed_q", _features(self.q, k=fp8, descale_given=True)),
            # bf16 Q over an fp8 KV cache without descales: the dtypes alone
            # decide, so the call never reaches flash-attn-4's dtype assert.
            ("mixed_dtype", _features(self.q, k=fp8)),
            ("mixed_dtype", _features(self.q, k=self.q, v=fp8)),
        ]
        with (
            _ImplOverride("upstream"),
            mock.patch.object(routing, "_device_arch", return_value=100),
        ):
            for reason, features in cases:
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
    def test_sm90_split_kv_stays_vendored(self):
        with (
            _ImplOverride("upstream"),
            mock.patch.object(routing, "_device_arch", return_value=90),
        ):
            # An explicit split count > 1, and auto when the vendored kernel
            # would split, need SM90 split-KV, which flash-attn-4 lacks.
            self.assertEqual(
                routing.select_impl(**_features(self.q, num_splits=3)),
                ("vendored", "num_splits_sm90"),
            )
            self.assertEqual(
                routing.select_impl(
                    **_features(self.q, num_splits=0, sm90_num_splits=lambda: 4)
                ),
                ("vendored", "num_splits_sm90"),
            )
            for num_splits, auto in ((0, 1), (1, 4)):
                with self.subTest(num_splits=num_splits, auto=auto):
                    self.assertEqual(
                        routing.select_impl(
                            **_features(
                                self.q,
                                num_splits=num_splits,
                                sm90_num_splits=lambda: auto,
                            )
                        ),
                        ("upstream", "ok"),
                    )
        with (
            _ImplOverride("upstream"),
            mock.patch.object(routing, "_device_arch", return_value=100),
        ):
            # SM100 has split-KV upstream; the SM90 estimate is never consulted.
            never = mock.Mock(side_effect=AssertionError("evaluated on SM100"))
            self.assertEqual(
                routing.select_impl(
                    **_features(self.q, num_splits=0, sm90_num_splits=never)
                ),
                ("upstream", "ok"),
            )
            self.assertEqual(
                routing.select_impl(**_features(self.q, num_splits=3)),
                ("upstream", "ok"),
            )


class TestVendoredSm90NumSplits(CustomTestCase):
    """The router's estimate of the vendored SM90 auto split count."""

    def _estimate(self, *, batch, q_len, pool_pages, page_size=128):
        # Llama-3.1-8B shapes on H100: 32 q heads, 8 KV heads, hd128, 132 SMs.
        q = torch.empty(batch * q_len, 32, 128, dtype=torch.bfloat16, device="cuda")
        v = torch.empty(
            pool_pages, page_size, 8, 128, dtype=torch.bfloat16, device="cuda"
        )
        page_table = torch.zeros(batch, pool_pages, dtype=torch.int32, device="cuda")
        cu = torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device="cuda")
        with mock.patch(
            "sglang.kernels.ops.attention.flash_attn.cute.interface._get_device_num_sms",
            return_value=132,
        ):
            return routing.vendored_sm90_num_splits(
                q=q,
                v=v,
                cu_seqlens_q=cu,
                max_seqlen_q=q_len,
                max_seqlen_k=None,
                page_table=page_table,
                causal=True,
                window_size=(-1, -1),
                mask_mod=None,
                num_splits=0,
            )

    def _decode(self, batch, pool_pages):
        return self._estimate(batch=batch, q_len=1, pool_pages=pool_pages)

    def _route_sm90(self, splits):
        q = torch.empty(4, 2, 128, dtype=torch.bfloat16, device="cuda")
        with (
            _ImplOverride("upstream"),
            mock.patch.object(routing, "_device_arch", return_value=90),
        ):
            return routing.select_impl(
                **_features(q, num_splits=0, sm90_num_splits=lambda: splits)
            )

    def test_explicit_count_is_returned(self):
        q = torch.empty(4, 2, 128, dtype=torch.bfloat16, device="cuda")
        self.assertEqual(
            routing.vendored_sm90_num_splits(
                q=q,
                v=q,
                cu_seqlens_q=None,
                max_seqlen_q=None,
                max_seqlen_k=None,
                page_table=None,
                causal=True,
                window_size=(-1, -1),
                mask_mod=None,
                num_splits=3,
            ),
            3,
        )

    def test_batch1_long_context_decode_splits(self):
        # 64 pages x 128 = 8192 KV tokens, 8 KV heads: 8 m-blocks on 132 SMs
        # (SM90 decode heuristic) -> 16 splits -> vendored.
        splits = self._decode(batch=1, pool_pages=64)
        self.assertEqual(splits, 16)
        self.assertEqual(self._route_sm90(splits), ("vendored", "num_splits_sm90"))

    def test_full_batch_decode_does_not_split(self):
        # 32 requests x 8 KV heads fill the SMs: one split -> upstream.
        splits = self._decode(batch=32, pool_pages=64)
        self.assertEqual(splits, 1)
        self.assertEqual(self._route_sm90(splits), ("upstream", "ok"))

    def test_short_extend_over_long_prefix_splits(self):
        # 16 new tokens over an 8K cached prefix take the generic heuristic
        # (max_seqlen_q > 1), which also splits -> vendored.
        splits = self._estimate(batch=1, q_len=16, pool_pages=64)
        self.assertGreater(splits, 1)
        self.assertEqual(self._route_sm90(splits), ("vendored", "num_splits_sm90"))

    def test_long_prefill_does_not_split(self):
        # The generic heuristic returns 0 here; anything <= 1 means unsplit.
        splits = self._estimate(batch=1, q_len=8192, pool_pages=64)
        self.assertLessEqual(splits, 1)
        self.assertEqual(self._route_sm90(splits), ("upstream", "ok"))

    def test_short_kv_decode_does_not_split(self):
        # At most 4 KV tiles never split.
        self.assertEqual(self._decode(batch=1, pool_pages=4), 1)


class TestFa4UpstreamJitCache(CustomTestCase):
    def _enable(self, env, imported=False):
        modules = {"flash_attn.cute": mock.Mock()} if imported else {}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.dict(sys.modules, modules),
        ):
            if not imported:
                sys.modules.pop("flash_attn.cute", None)
            routing._enable_upstream_jit_cache()
            return {
                k: os.environ.get(k)
                for k in (
                    routing.UPSTREAM_JIT_CACHE_ENV,
                    routing.UPSTREAM_JIT_CACHE_DIR_ENV,
                )
            }

    def test_enabled_by_default_under_sglang_cache_dir(self):
        env = self._enable({"SGLANG_CACHE_DIR": "/sglang-cache"})
        self.assertEqual(env[routing.UPSTREAM_JIT_CACHE_ENV], "1")
        self.assertEqual(
            env[routing.UPSTREAM_JIT_CACHE_DIR_ENV],
            os.path.join("/sglang-cache", "flash_attn_cute"),
        )

    def test_user_choices_are_kept(self):
        env = self._enable({routing.UPSTREAM_JIT_CACHE_DIR_ENV: "/mine"})
        self.assertEqual(env[routing.UPSTREAM_JIT_CACHE_ENV], "1")
        self.assertEqual(env[routing.UPSTREAM_JIT_CACHE_DIR_ENV], "/mine")
        env = self._enable({routing.UPSTREAM_JIT_CACHE_ENV: "0"})
        self.assertEqual(env[routing.UPSTREAM_JIT_CACHE_ENV], "0")
        self.assertIsNone(env[routing.UPSTREAM_JIT_CACHE_DIR_ENV])

    def test_too_late_after_import(self):
        env = self._enable({}, imported=True)
        self.assertIsNone(env[routing.UPSTREAM_JIT_CACHE_ENV])


class TestFa4UpstreamPrefillWarmup(CustomTestCase):
    def _names(self, impl, warmups=None, attention="fa4", prefill=None):
        from sglang.srt.entrypoints import warmup

        kernel = mock.Mock(
            attention_backend=attention, prefill_attention_backend=prefill
        )
        exec_ = mock.Mock(kernel=kernel)
        with (
            envs.SGLANG_FA4_IMPL.override(impl),
            mock.patch.object(warmup, "get_exec", return_value=exec_),
        ):
            return warmup.server_warmup_names(warmups)

    def test_added_for_upstream_fa4(self):
        self.assertEqual(self._names("upstream"), ["fa4_upstream_prefill"])
        self.assertEqual(
            self._names("upstream", attention="flashinfer", prefill="fa4"),
            ["fa4_upstream_prefill"],
        )
        self.assertEqual(
            self._names("upstream", warmups="voice_chat"),
            ["voice_chat", "fa4_upstream_prefill"],
        )
        self.assertEqual(
            self._names("upstream", warmups="fa4_upstream_prefill"),
            ["fa4_upstream_prefill"],
        )

    def test_not_added_otherwise(self):
        self.assertEqual(self._names("vendored"), [])
        self.assertEqual(self._names("upstream", attention="trtllm_mha"), [])
        self.assertEqual(self._names("vendored", warmups="a,b"), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
