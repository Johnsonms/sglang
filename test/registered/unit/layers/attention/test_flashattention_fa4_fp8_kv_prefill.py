import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention import flashattention_backend as fa_backend_module
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

_CACHE_DTYPE = torch.float8_e4m3fn
_TOKENS, _HEADS, _KV_HEADS, _HEAD_DIM = 320, 8, 2, 128


def _make_backend(
    model_dtype=torch.bfloat16, attention_chunk_size=None, **backend_kwargs
):
    size = _TOKENS + 1
    pool = MHATokenToKVPool(
        size=size,
        page_size=1,
        dtype=_CACHE_DTYPE,
        head_num=_KV_HEADS,
        head_dim=_HEAD_DIM,
        layer_num=1,
        device="cuda",
        enable_memory_saver=False,
    )
    req_pool = SimpleNamespace(
        row_width=size,
        req_to_token=torch.arange(1, size + 1, device="cuda", dtype=torch.int32).view(
            1, -1
        ),
    )
    runner = SimpleNamespace(
        sliding_window_size=None,
        model_config=SimpleNamespace(
            is_encoder_decoder=False,
            context_len=size,
            attention_arch=AttentionArch.MHA,
            is_local_attention_model=attention_chunk_size is not None,
            head_dim=_HEAD_DIM,
            hf_text_config=SimpleNamespace(num_attention_heads=_HEADS),
            get_num_kv_heads=lambda _: _KV_HEADS,
        ),
        device="cuda",
        dtype=model_dtype,
        req_to_token_pool=req_pool,
        token_to_kv_pool=pool,
        kv_cache_dtype=_CACHE_DTYPE,
        kv_cache_dtype_str="fp8_e4m3",
        page_size=1,
        attention_chunk_size=attention_chunk_size,
        is_draft_worker=False,
        runner_ids=RunnerIds(
            req_to_token=req_pool.req_to_token,
            token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
            token_to_kv_pool=pool,
            page_size=1,
            device="cuda",
        ),
    )
    return FlashAttentionBackend(runner, fa_impl_ver=4, **backend_kwargs), pool


def _extend_batch(prefix_len, extend_len):
    seq_len = prefix_len + extend_len
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.zeros(extend_len, device="cuda", dtype=torch.int64),
        req_pool_indices=torch.zeros(1, device="cuda", dtype=torch.int64),
        seq_lens=torch.tensor([seq_len], device="cuda"),
        seq_lens_cpu=torch.tensor([seq_len]),
        seq_lens_sum=seq_len,
        out_cache_loc=torch.arange(prefix_len + 1, seq_len + 1, device="cuda"),
        extend_num_tokens=extend_len,
        extend_prefix_lens_cpu=[prefix_len],
        extend_seq_lens_cpu=[extend_len],
        extend_seq_lens=torch.tensor([extend_len], device="cuda"),
        extend_prefix_lens=torch.tensor([prefix_len], device="cuda"),
        extend_start_loc=torch.zeros(1, device="cuda", dtype=torch.int64),
    )


def _reference(q, k_cache, v_cache, prefix_len, scaling, chunk_size=None):
    """Causal attention of the FP8-rounded Q over the dequantized cache; with
    chunk_size, each query sees only keys in its own attention chunk."""
    group = _HEADS // _KV_HEADS
    qf = q.to(_CACHE_DTYPE).float()
    kf = k_cache.float().repeat_interleave(group, 1)
    vf = v_cache.float().repeat_interleave(group, 1)
    scores = torch.einsum("qhd,khd->hqk", qf, kf) * scaling
    rows = prefix_len + torch.arange(q.shape[0], device="cuda")
    cols = torch.arange(k_cache.shape[0], device="cuda")
    mask = cols[None, :] > rows[:, None]
    if chunk_size is not None:
        mask |= (cols[None, :] // chunk_size) != (rows[:, None] // chunk_size)
    scores.masked_fill_(mask[None], -torch.inf)
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), vf)


@unittest.skipIf(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    "FA4 prefill reads an FP8 KV cache with an FP8 Q on SM100 only.",
)
class TestFA4FP8KVPrefill(CustomTestCase):
    """BUG REGRESSION. FA4 prefill over an fp8_e4m3 KV cache on SM100 must run
    (it rejected the BF16 Q) and honor the per-layer k/v scales."""

    def _extend_error(self, kv_scales, logit_scale=1.0, chunk_size=None):
        """Relative L2 error of a two-chunk extend over the FP8 cache against the
        fp32 reference; logit_scale shrinks the softmax scale."""
        prefix_len, extend_len = 200, _TOKENS - 200
        with get_context().override_server_args():
            torch.manual_seed(0)
            backend, pool = _make_backend(attention_chunk_size=chunk_size)
            layer = RadixAttention(
                _HEADS,
                _HEAD_DIM,
                logit_scale * _HEAD_DIM**-0.5,
                num_kv_heads=_KV_HEADS,
                layer_id=0,
                use_irope=chunk_size is not None,
            )
            if kv_scales is not None:
                layer.k_scale = torch.tensor(kv_scales[0], device="cuda")
                layer.v_scale = torch.tensor(kv_scales[1], device="cuda")
                layer.k_scale_float, layer.v_scale_float = kv_scales
            q = torch.randn(
                _TOKENS, _HEADS, _HEAD_DIM, device="cuda", dtype=torch.bfloat16
            )
            k = torch.randn(
                _TOKENS, _KV_HEADS, _HEAD_DIM, device="cuda", dtype=torch.bfloat16
            )
            v = torch.randn_like(k)

            # A first chunk fills the prefix; the second reads it from the cache.
            for start, length in ((0, prefix_len), (prefix_len, extend_len)):
                batch = _extend_batch(start, length)
                backend.init_forward_metadata(batch)
                rows = slice(start, start + length)
                out = backend.forward_extend(q[rows], k[rows], v[rows], layer, batch)
            self.assertEqual(out.dtype, torch.bfloat16)

            k_scale, v_scale = kv_scales or (1.0, 1.0)
            k_cache = pool.get_key_buffer(0)[1 : _TOKENS + 1].float() * k_scale
            v_cache = pool.get_value_buffer(0)[1 : _TOKENS + 1].float() * v_scale
            ref = _reference(
                q[prefix_len:], k_cache, v_cache, prefix_len, layer.scaling, chunk_size
            )
            return ((out.view_as(ref).float() - ref).norm() / ref.norm()).item()

    def test_extend_over_an_fp8_cache_matches_the_dequantized_reference(self):
        """Small logits keep P below e4m3's range, so this pins the FP8 Q path and
        the k/v descales independently of the kernel's P saturation."""
        for kv_scales in (None, (0.5, 2.0)):
            with self.subTest(kv_scales=kv_scales):
                err = self._extend_error(kv_scales, logit_scale=0.1)
                # Measured: 0.023 either way; 0.50 at k/v scales 0.5 / 2.0 with
                # misplaced descales (no q_descale filled in).
                self.assertLess(err, 0.05)

    def test_local_attention_extend_spans_several_chunks(self):
        """Chunked local attention (use_irope) splits each request into virtual
        batches, one per attention chunk; the per-layer k/v descales must follow
        that batch. Chunks of 128 split both extend chunks (0-199, 200-319)."""
        for kv_scales in (None, (0.5, 2.0)):
            with self.subTest(kv_scales=kv_scales):
                err = self._extend_error(kv_scales, logit_scale=0.1, chunk_size=128)
                self.assertLess(err, 0.05)

    def test_unit_descales_are_cached_per_stream_and_never_during_capture(self):
        """The ones that fill missing FP8 descales come from a buffer per (device,
        stream, KV heads), so a hit is ordered after its fill; graph capture gets
        a fresh tensor, never a cached one."""
        from sglang.kernels.ops.attention.flash_attn.cute import interface

        first = interface._unit_descale((3, 2), "cuda")
        again = interface._unit_descale((5, 2), "cuda")
        self.assertEqual(first.data_ptr(), again.data_ptr())
        self.assertTrue(torch.equal(again, torch.ones(5, 2, device="cuda")))
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            other = interface._unit_descale((3, 2), "cuda")
        self.assertNotEqual(other.data_ptr(), first.data_ptr())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = interface._unit_descale((3, 2), "cuda")
        self.assertNotIn(
            captured.data_ptr(),
            [buf.data_ptr() for buf in interface._unit_descales.values()],
        )

    def test_extend_with_unit_logits_saturation_regression(self):
        """Interim saturation regression at unit logits. The vendored FA4 kernel
        saturates P before its FP8 P@V convert, so the bound is loose."""
        for kv_scales in (None, (0.5, 2.0)):
            with self.subTest(kv_scales=kv_scales):
                err = self._extend_error(kv_scales)
                # Measured: 0.21 on the vendored kernel (P saturates before its FP8
                # convert), 0.02 with Dao-AILab/flash-attention's fix for that, and 0.70
                # with misplaced descales. Tighten to 0.05 once the FA4 kernel has the fix.
                self.assertLess(err, 0.35)

    def test_fp16_model_is_rejected_at_startup(self):
        """BUG REGRESSION. FA4 returns BF16 for FP8 Q/K/V, which an FP16 model's
        o_proj rejected on the first decode; the backend must refuse the setup
        at construction with a clear error instead."""
        with get_context().override_server_args():
            with self.assertRaisesRegex(ValueError, "--dtype bfloat16"):
                _make_backend(model_dtype=torch.float16)

    def test_fp16_embedding_model_without_a_kv_cache_is_accepted(self):
        """The skip-KV-cache embedding prefill attends the batch's 16-bit k/v and
        never reads the FP8 cache, so an FP16 model is fine there."""
        with get_context().override_server_args(
            prefill_only_disable_kv_cache=True,
            is_embedding=True,
            chunked_prefill_size=-1,
            disable_radix_cache=True,
        ):
            backend, _ = _make_backend(model_dtype=torch.float16)
            self.assertTrue(backend.fa_skip_kv_cache)

    def test_fp8_e4m3_cache_warns_about_accuracy_at_startup(self):
        """FA4 on an fp8_e4m3 cache serves, but its FP8 P@V can saturate P and lose
        accuracy on some models; users get a warning that names the way out."""
        with (
            get_context().override_server_args(),
            patch.object(fa_backend_module, "print_warning_once") as warn,
        ):
            _make_backend()
        warn.assert_called_once()
        self.assertIn("--attention-backend trtllm_mha", warn.call_args.args[0])

    def test_backend_that_runs_no_attention_skips_the_fp8_checks(self):
        """minicpm_flashinfer keeps this backend for metadata and cache views but
        runs attention in FlashInfer, so neither the FP8 accuracy warning nor the
        FP16 rejection applies."""
        with (
            get_context().override_server_args(),
            patch.object(fa_backend_module, "print_warning_once") as warn,
        ):
            _make_backend(model_dtype=torch.float16, runs_attention=False)
        warn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
