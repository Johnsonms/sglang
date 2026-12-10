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


_MINICPM_LAYER = SimpleNamespace(
    is_cross_attention=False,
    sliding_window_size=None,
    tp_q_head_num=16,
    tp_k_head_num=1,
    head_dim=128,
    k_scale=None,
    v_scale=None,
)
_MINICPM_Q = torch.ones(2, 16 * 128, dtype=torch.bfloat16)
_EXTEND_BATCH = SimpleNamespace(forward_mode=ForwardMode.EXTEND, batch_size=1)


def _minicpm_backend(attention_adapter):
    """A MiniCPM sparse backend over FA4 and an fp8_e4m3 KV cache on SM100."""
    from sglang.srt.layers.attention.minicpm.backend import MiniCPMSparseBackend

    fa_backend = _backend()
    fa_backend.kv_cache_dtype = torch.float8_e4m3fn
    fa_backend.fa_impl_ver = 4
    fa_backend.device_capability = (10, 0)
    fa_backend.fa_skip_kv_cache = False
    backend = MiniCPMSparseBackend.__new__(MiniCPMSparseBackend)
    backend.flash_attn_backend = fa_backend
    backend.attention_adapter = attention_adapter
    backend.heads_per_group = 16
    backend.head_group_num = 1
    backend.k1_kernel_size = backend.k1_kernel_stride = 1
    backend.k2_kernel_size = backend.k2_kernel_stride = 1
    backend.max_kv_len = 1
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

    def test_fp8_query_and_descales_follow_the_pool_dtype_not_its_label(self):
        """BUG REGRESSION. `--kv-cache-dtype bf16` with an FP8-KV checkpoint (its
        layers carry k_scale/v_scale) holds a BF16 pool; FA4 prefill passed FP8
        descales for BF16 inputs and failed in prefill graph capture. Q casting
        and descales follow the pool's dtype, in prefill and in decode."""
        layer = SimpleNamespace(
            head_dim=128, k_scale=torch.tensor(0.5), v_scale=torch.tensor(2.0)
        )
        cases = (
            ("bf16", torch.bfloat16, torch.bfloat16),
            ("bfloat16", torch.bfloat16, torch.bfloat16),
            ("auto -> bf16", torch.bfloat16, torch.bfloat16),
            ("auto -> fp8", torch.float8_e4m3fn, torch.float8_e4m3fn),
            ("fp8_e4m3", torch.float8_e4m3fn, torch.float8_e4m3fn),
            ("fp8_e5m2", torch.float8_e5m2, torch.float8_e5m2),
        )
        for label, pool_dtype, q_dtype in cases:
            for is_prefill in (True, False):
                with self.subTest(label, is_prefill=is_prefill):
                    backend = _backend()
                    backend.kv_cache_dtype_str = label.split(" ")[0]
                    backend.kv_cache_dtype = pool_dtype
                    backend.fa_impl_ver = 4
                    backend.device_capability = (10, 0)
                    backend.fa_skip_kv_cache = False
                    q = torch.ones(2, 128, dtype=torch.bfloat16)
                    q_out, _, _, k_descale, v_descale = backend.prepare_paged_mha_query(
                        q,
                        None,
                        None,
                        layer,
                        logical_batch_size=2,
                        kv_head_num=1,
                        is_prefill=is_prefill,
                        ver=4,
                    )
                    self.assertEqual(q_out.dtype, q_dtype)
                    quantized = q_dtype != torch.bfloat16
                    self.assertEqual(k_descale is not None, quantized)
                    self.assertEqual(v_descale is not None, quantized)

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

    def test_minicpm_sparse_prefill_selects_top_k_with_the_model_dtype_query(self):
        """BUG REGRESSION. MiniCPM-SALA sparse prefill scores Q against compressed
        keys in the model dtype; the FP8 Q that FA4 prefill takes on SM100 must
        reach only the attention call, not the top-k selector."""
        from sglang.srt.layers.attention.minicpm.attention_adapter import (
            MiniCPMFlashAttentionAdapter,
        )

        backend = _minicpm_backend(
            MiniCPMFlashAttentionAdapter.__new__(MiniCPMFlashAttentionAdapter)
        )
        backend.forward_metadata = SimpleNamespace(
            base=SimpleNamespace(page_table=torch.zeros(1, 1, dtype=torch.int32)),
            sparse_bs_list=[0],
        )
        selector = Mock(side_effect=RuntimeError("top-k called"))
        with patch.object(backend, "get_topk_for_sparse", selector):
            with self.assertRaisesRegex(RuntimeError, "top-k called"):
                backend.forward_extend(
                    _MINICPM_Q,
                    None,
                    None,
                    _MINICPM_LAYER,
                    _EXTEND_BATCH,
                    save_kv_cache=False,
                )
        self.assertEqual(
            selector.call_args.kwargs["query_states"].dtype, torch.bfloat16
        )

    def test_minicpm_adapters_get_the_query_dtype_they_plan_for(self):
        """BUG REGRESSION. Over an FP8 KV cache on SM100, the MiniCPM FA4 adapter
        takes Q in the cache dtype, while the FlashInfer adapter plans with the
        model dtype and applies k_scale/v_scale itself, so it must get the
        model-dtype Q and no descales, in prefill and in decode."""
        from sglang.srt.layers.attention.minicpm import backend as minicpm_backend
        from sglang.srt.layers.attention.minicpm.attention_adapter import (
            MiniCPMFlashAttentionAdapter,
            MiniCPMFlashInferAdapter,
        )

        layer = SimpleNamespace(
            **{
                **vars(_MINICPM_LAYER),
                "k_scale": torch.tensor(0.5),
                "v_scale": torch.tensor(2.0),
            }
        )
        cases = (
            ("FA4", MiniCPMFlashAttentionAdapter, torch.float8_e4m3fn),
            ("FlashInfer", MiniCPMFlashInferAdapter, torch.bfloat16),
        )
        for label, adapter_cls, q_dtype in cases:
            quantized = q_dtype == torch.float8_e4m3fn
            with self.subTest(label, phase="decode"):
                backend = _minicpm_backend(adapter_cls.__new__(adapter_cls))
                q, _, _, k_descale, v_descale = backend._prepare_attention_query(
                    _MINICPM_Q,
                    None,
                    None,
                    layer,
                    logical_batch_size=1,
                    is_prefill=False,
                )
                self.assertEqual(q.dtype, q_dtype)
                self.assertEqual(k_descale is not None, quantized)
                self.assertEqual(v_descale is not None, quantized)
            with self.subTest(label, phase="prefill"):
                adapter = adapter_cls.__new__(adapter_cls)
                adapter.forward = Mock(side_effect=RuntimeError("attention called"))
                backend = _minicpm_backend(adapter)
                backend.forward_metadata = SimpleNamespace(
                    base=SimpleNamespace(
                        page_table=torch.zeros(1, 1, dtype=torch.int32)
                    ),
                    sparse_bs_list=[],
                    k1=SimpleNamespace(cu_seqlens_cpu=torch.zeros(2)),
                    k2=SimpleNamespace(cu_seqlens_cpu=torch.zeros(2)),
                    dense_layout=[],
                )
                backend.flash_attn_backend.get_paged_mha_kv_cache = Mock(
                    return_value=(None, None)
                )
                kv = torch.zeros(2, 1, 128, dtype=torch.bfloat16)
                with (
                    patch.object(minicpm_backend, "allocate_and_compress_keys"),
                    patch.object(minicpm_backend, "_transpose_head_group_layout"),
                    self.assertRaisesRegex(RuntimeError, "attention called"),
                ):
                    backend.forward_extend(
                        _MINICPM_Q, kv, kv, layer, _EXTEND_BATCH, save_kv_cache=False
                    )
                (q, *_), kwargs = adapter.forward.call_args
                self.assertEqual(q.dtype, q_dtype)
                self.assertEqual(kwargs["k_descale"] is not None, quantized)
                self.assertEqual(kwargs["v_descale"] is not None, quantized)

    def test_minicpm_decode_top_k_selector_query_dtype_follows_the_adapter(self):
        """MiniCPM decode scores Q for top-k against compressed keys. With the
        FlashInfer adapter the selector now gets the model-dtype Q (it had the
        FP8 Q before); with the FA4 adapter it keeps the cache-dtype Q."""
        from sglang.srt.layers.attention.minicpm.attention_adapter import (
            MiniCPMFlashAttentionAdapter,
            MiniCPMFlashInferAdapter,
        )

        cases = (
            ("FA4", MiniCPMFlashAttentionAdapter, torch.float8_e4m3fn),
            ("FlashInfer", MiniCPMFlashInferAdapter, torch.bfloat16),
        )
        for label, adapter_cls, q_dtype in cases:
            with self.subTest(label):
                backend = _minicpm_backend(adapter_cls.__new__(adapter_cls))
                backend.forward_metadata = SimpleNamespace(
                    base=SimpleNamespace(
                        page_table=torch.zeros(1, 1, dtype=torch.int32),
                        cache_seqlens_int32=torch.ones(1, dtype=torch.int32),
                    )
                )
                backend.flash_attn_backend.get_paged_mha_kv_cache = Mock(
                    return_value=(None, None)
                )
                selector = Mock(side_effect=RuntimeError("top-k called"))
                decode_batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE, batch_size=1
                )
                with (
                    patch.object(backend, "get_topk_for_sparse", selector),
                    self.assertRaisesRegex(RuntimeError, "top-k called"),
                ):
                    backend.forward_decode(
                        _MINICPM_Q[:1],
                        None,
                        None,
                        _MINICPM_LAYER,
                        decode_batch,
                        save_kv_cache=False,
                    )
                self.assertEqual(
                    selector.call_args.kwargs["query_states"].dtype, q_dtype
                )

    def test_minicpm_fa4_adapter_descales_take_the_sparse_call_batch(self):
        """BUG REGRESSION. The MiniCPM sparse FA4 call runs one row per query
        token and head group, so its k/v descales must have that batch (and the
        cache's KV heads), not the request batch the shared helper uses."""
        from sglang.srt.layers.attention.minicpm import attention_adapter

        adapter = attention_adapter.MiniCPMFlashAttentionAdapter(
            SimpleNamespace(num_splits=0, fa_impl_ver=4)
        )
        metadata = SimpleNamespace(
            sparse_page_table=None,
            sparse_cache_seqlens_int32=None,
            sparse_cu_seqlens_q=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32),
            sparse_cu_seqlens_k=None,
            sparse_max_seq_len_q=1,
        )
        layer = SimpleNamespace(scaling=1.0, logit_cap=0.0)
        value_cache = torch.zeros(8, 1, 1, 128, dtype=torch.float8_e4m3fn)
        request_descale = torch.tensor(0.5).expand(2, 1)
        with patch.object(attention_adapter, "flash_attn_with_kvcache") as kernel:
            adapter.forward(
                torch.zeros(4, 16, 128, dtype=torch.float8_e4m3fn),
                value_cache,
                value_cache,
                metadata,
                layer,
                is_prefill=True,
                k_descale=request_descale,
                v_descale=request_descale * 4,
            )
        kwargs = kernel.call_args.kwargs
        self.assertEqual(kwargs["k_descale"].shape, (4, 1))
        self.assertEqual(kwargs["v_descale"].shape, (4, 1))
        self.assertTrue(torch.equal(kwargs["k_descale"], torch.full((4, 1), 0.5)))
        self.assertTrue(torch.equal(kwargs["v_descale"], torch.full((4, 1), 2.0)))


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
