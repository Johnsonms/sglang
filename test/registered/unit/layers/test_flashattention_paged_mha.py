import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

for _module in ("sgl_kernel", "sgl_kernel.quantization", "sgl_kernel.scalar_type"):
    sys.modules.setdefault(_module, MagicMock())

from sglang.srt.layers.attention import flashattention_backend  # noqa: E402
from sglang.srt.layers.attention.flashattention_backend import (  # noqa: E402
    FlashAttentionBackend,
    _forward_splitkv_policy,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _backend():
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.page_size = 1
    backend.kv_cache_dtype = torch.float16
    backend.kv_cache_dtype_str = "float8_e4m3fn"
    backend.kv_cache_is_mxfp8 = False
    backend.fa4_casts_fp8_kv = False
    backend.use_mla = False
    backend.fa_impl_ver = 3
    backend.num_splits = 4
    return backend


def _pool_reading(k_buffer, v_buffer):
    """A pool whose every layer reads the given K and V through its router."""
    kv = SimpleNamespace(kv=Mock(return_value=(k_buffer, v_buffer)))
    return SimpleNamespace(layer_router=SimpleNamespace(read=Mock(return_value=kv)))


def _layer():
    return SimpleNamespace(
        layer_id=0,
        tp_k_head_num=2,
        tp_v_head_num=2,
        head_dim=16,
        v_head_dim=16,
    )


class TestFlashAttentionPagedMHA(unittest.TestCase):
    def test_target_verify_uses_decode_splitkv_policy_only_when_eligible(self):
        common = {
            "prefill_num_splits": 4,
            "decode_num_splits": 0,
        }
        self.assertEqual(
            _forward_splitkv_policy(
                forward_mode=ForwardMode.EXTEND,
                target_verify_uses_decode_policy=True,
                max_seqlen_k=1024,
                **common,
            ),
            (4, None),
        )
        self.assertEqual(
            _forward_splitkv_policy(
                forward_mode=ForwardMode.TARGET_VERIFY,
                target_verify_uses_decode_policy=True,
                max_seqlen_k=1024,
                **common,
            ),
            (0, 1024),
        )
        self.assertEqual(
            _forward_splitkv_policy(
                forward_mode=ForwardMode.TARGET_VERIFY,
                target_verify_uses_decode_policy=False,
                max_seqlen_k=1024,
                **common,
            ),
            (4, None),
        )
        self.assertEqual(
            _forward_splitkv_policy(
                forward_mode=ForwardMode.TARGET_VERIFY,
                prefill_num_splits=4,
                decode_num_splits=1,
                target_verify_uses_decode_policy=True,
                max_seqlen_k=1024,
            ),
            (1, 1024),
        )

    def test_get_paged_mha_kv_cache_refuses_head_groups_on_a_strided_pool(self):
        # A unified pool's slots are a whole ENTRY apart, and no view of the
        # head dim can regroup pages over that stride: refuse it loudly.
        layer = _layer()
        H, D, slots = layer.tp_k_head_num, layer.head_dim, 8
        entry = 64 * H * D  # every layer's K and V share the slot
        backing = torch.zeros(slots * entry)
        strided = backing.as_strided((slots, H, D), (entry, D, 1))
        self.assertFalse(strided.is_contiguous())

        backend = _backend()
        backend.token_to_kv_pool = _pool_reading(strided, strided)

        with self.assertRaises(AssertionError) as caught:
            backend.get_paged_mha_kv_cache(layer, head_group_num=2)
        self.assertIn("contiguous paged KV", str(caught.exception))

        key_cache, _ = backend.get_paged_mha_kv_cache(layer)
        self.assertEqual(key_cache.shape, (slots, 1, H, D))

    def test_an_auto_draft_over_an_fp8_target_passes_no_descales(self):
        """BUG REGRESSION. A draft whose own `auto` KV cache dtype resolves to
        its compute dtype under an FP8 target holds a BF16 cache, and its layers
        may still carry KV scales (FP8 weight quantization installs them). It
        was labelled with the target's FP8 flag, so the backend passed descales
        for BF16 inputs, which FA4 rejects."""
        backend = _backend()
        backend.kv_cache_dtype = torch.bfloat16
        backend.kv_cache_dtype_str = "auto"
        layer = SimpleNamespace(
            head_dim=128, k_scale=torch.tensor(1.0), v_scale=torch.tensor(1.0)
        )
        q = torch.ones(2, 128, dtype=torch.bfloat16)
        q_out, _, _, k_descale, v_descale = backend.prepare_paged_mha_query(
            q,
            None,
            None,
            layer,
            logical_batch_size=2,
            kv_head_num=1,
            is_prefill=False,
            ver=3,
        )
        self.assertIs(q_out, q)
        self.assertIsNone(k_descale)
        self.assertIsNone(v_descale)

    def test_fa4_prefill_quantizes_q_for_an_fp8_cache_on_sm100(self):
        """BUG REGRESSION. `--attention-backend fa4 --kv-cache-dtype fp8_e4m3`
        must start on SM100: FA4 prefill over the FP8 cache takes Q in the cache
        dtype. Q stays BF16 where the prefill attends BF16 k/v from the batch
        (skip-KV-cache, MLA MHA prefill) and on FA4 outside SM100."""
        mha = SimpleNamespace(
            head_dim=128, k_scale=torch.tensor(0.5), v_scale=torch.tensor(0.25)
        )
        mla_mha = SimpleNamespace(head_dim=192, k_scale=None, v_scale=None)
        cases = (
            ("SM100", mha, (10, 0), False, False, torch.float8_e4m3fn),
            ("SM103", mha, (10, 3), False, False, torch.float8_e4m3fn),
            ("SM100 skip-KV-cache prefill", mha, (10, 0), True, False, torch.bfloat16),
            ("SM100 MLA prefill", mla_mha, (10, 0), False, True, torch.bfloat16),
            ("SM120", mha, (12, 0), False, False, torch.bfloat16),
        )
        for label, layer, capability, skip_kv_cache, use_mla, q_dtype in cases:
            with self.subTest(label):
                backend = _backend()
                backend.kv_cache_dtype = torch.float8_e4m3fn
                backend.fa_impl_ver = 4
                backend.device_capability = capability
                backend.fa_skip_kv_cache = skip_kv_cache
                backend.use_mla = use_mla
                q = torch.ones(2, layer.head_dim, dtype=torch.bfloat16)
                q_out, _, _, k_descale, v_descale = backend.prepare_paged_mha_query(
                    q,
                    None,
                    None,
                    layer,
                    logical_batch_size=2,
                    kv_head_num=1,
                    is_prefill=True,
                    ver=4,
                )
                self.assertEqual(q_out.dtype, q_dtype)
                quantized = q_dtype == torch.float8_e4m3fn
                has_scale = layer.k_scale is not None
                self.assertEqual(k_descale is not None, quantized and has_scale)
                self.assertEqual(v_descale is not None, quantized and has_scale)

    def test_fa4_fp8_kvcache_call_passes_a_unit_q_descale(self):
        """BUG REGRESSION. The vendored SM100 FA4 kernel fills its descale slots
        in order from the descales present, so k/v descales without a q_descale
        scaled QK by k_scale and dropped v_scale. FP8 FA4 calls with k/v
        descales must also pass q_descale (ones); other calls are unchanged."""
        backend = _backend()
        backend.fa_impl_ver = 4
        backend._fa4_unit_descale = torch.ones(())
        kernel = Mock(return_value="out")
        backend._fa_kernels = {4: (Mock(), kernel)}
        cu_seqlens_q = torch.tensor([0, 3, 5], dtype=torch.int32)
        descale = torch.tensor(0.5).expand(2, 1)
        fp8_q = torch.zeros(5, 2, 16, dtype=torch.float8_e4m3fn)
        bf16_q = torch.zeros(5, 2, 16, dtype=torch.bfloat16)
        cases = (
            ("FP8 Q with descales", fp8_q, descale, True),
            ("FP8 Q without descales", fp8_q, None, False),
            ("BF16 Q (SM90 in-kernel cast)", bf16_q, descale, False),
        )
        for label, q, k_descale, adds_q_descale in cases:
            with self.subTest(label):
                kernel.reset_mock()
                backend.flash_attn_with_kvcache(
                    q=q,
                    cu_seqlens_q=cu_seqlens_q,
                    k_descale=k_descale,
                    v_descale=k_descale,
                    ver=4,
                )
                q_descale = kernel.call_args.kwargs.get("q_descale")
                if adds_q_descale:
                    self.assertEqual(q_descale.shape, (2, 1))
                    self.assertEqual(q_descale.dtype, torch.float32)
                    self.assertTrue(torch.equal(q_descale, torch.ones(2, 1)))
                else:
                    self.assertIsNone(q_descale)

    def test_minicpm_sparse_prefill_selects_top_k_with_the_model_dtype_query(self):
        """BUG REGRESSION. MiniCPM-SALA sparse prefill scores Q against compressed
        keys in the model dtype; the FP8 Q that FA4 prefill takes on SM100 must
        reach only the attention call, not the top-k selector."""
        from sglang.srt.layers.attention.minicpm.backend import MiniCPMSparseBackend

        fa_backend = _backend()
        fa_backend.kv_cache_dtype = torch.float8_e4m3fn
        fa_backend.fa_impl_ver = 4
        fa_backend.device_capability = (10, 0)
        fa_backend.fa_skip_kv_cache = False
        backend = MiniCPMSparseBackend.__new__(MiniCPMSparseBackend)
        backend.flash_attn_backend = fa_backend
        backend.forward_metadata = SimpleNamespace(
            base=SimpleNamespace(page_table=torch.zeros(1, 1, dtype=torch.int32)),
            sparse_bs_list=[0],
        )
        layer = SimpleNamespace(
            is_cross_attention=False,
            sliding_window_size=None,
            tp_q_head_num=16,
            tp_k_head_num=1,
            head_dim=128,
            k_scale=None,
            v_scale=None,
        )
        forward_batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, batch_size=1)
        q = torch.ones(2, 16 * 128, dtype=torch.bfloat16)
        selector = Mock(side_effect=RuntimeError("top-k called"))
        with patch.object(backend, "get_topk_for_sparse", selector):
            with self.assertRaisesRegex(RuntimeError, "top-k called"):
                backend.forward_extend(
                    q, None, None, layer, forward_batch, save_kv_cache=False
                )
        self.assertEqual(
            selector.call_args.kwargs["query_states"].dtype, torch.bfloat16
        )


def _load_fa4_kernels(*, deterministic):
    batch_invariance = MagicMock()
    modules = {
        "sglang.kernels.ops.attention.flash_attention_v4": MagicMock(),
        "sglang.kernels.ops.attention.flash_attn": MagicMock(),
        "sglang.kernels.ops.attention.flash_attn.cute": MagicMock(),
        "sglang.kernels.ops.attention.flash_attn.cute.batch_invariance": (
            batch_invariance
        ),
    }
    exec_config = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic)
    )
    with (
        patch.dict(sys.modules, modules),
        patch.object(flashattention_backend, "get_exec", return_value=exec_config),
    ):
        flashattention_backend._load_fa4_kernels((9, 0))
    return batch_invariance.set_batch_invariant


if __name__ == "__main__":
    unittest.main()
