import unittest
from types import SimpleNamespace

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

_CACHE_DTYPE = torch.float8_e4m3fn


def _make_backend(tokens, heads, kv_heads, head_dim):
    size = tokens + 1
    pool = MHATokenToKVPool(
        size=size,
        page_size=1,
        dtype=_CACHE_DTYPE,
        head_num=kv_heads,
        head_dim=head_dim,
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
            is_local_attention_model=False,
            head_dim=head_dim,
            hf_text_config=SimpleNamespace(num_attention_heads=heads),
            get_num_kv_heads=lambda _: kv_heads,
        ),
        device="cuda",
        req_to_token_pool=req_pool,
        token_to_kv_pool=pool,
        kv_cache_dtype=_CACHE_DTYPE,
        kv_cache_dtype_str="fp8_e4m3",
        page_size=1,
        is_draft_worker=False,
        runner_ids=RunnerIds(
            req_to_token=req_pool.req_to_token,
            token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
            token_to_kv_pool=pool,
            page_size=1,
            device="cuda",
        ),
    )
    backend = FlashAttentionBackend(runner, fa_impl_ver=4)
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.zeros(tokens, device="cuda", dtype=torch.int64),
        req_pool_indices=torch.zeros(1, device="cuda", dtype=torch.int64),
        seq_lens=torch.tensor([tokens], device="cuda"),
        seq_lens_cpu=torch.tensor([tokens]),
        seq_lens_sum=tokens,
        out_cache_loc=torch.arange(1, tokens + 1, device="cuda"),
        extend_num_tokens=tokens,
        extend_prefix_lens_cpu=[0],
        extend_seq_lens_cpu=[tokens],
        extend_seq_lens=torch.tensor([tokens], device="cuda"),
        extend_prefix_lens=torch.zeros(1, device="cuda", dtype=torch.int64),
        extend_start_loc=torch.zeros(1, device="cuda", dtype=torch.int64),
    )
    return backend, batch


@unittest.skipIf(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    "FA4 prefill quantizes Q for an FP8 KV cache on SM100 only.",
)
class TestFA4FP8KVPrefillOutputDtype(CustomTestCase):
    """FA4 returns BF16 for FP8 Q/K/V. Prefill over an FP8 cache quantizes Q on
    SM100, so an FP16 model got a BF16 attention output that its FP16 o_proj
    rejects, and a graph-owned FP16 output buffer was refused by the kernel."""

    def test_extend_output_keeps_the_query_dtype(self):
        torch.manual_seed(0)
        tokens, heads, kv_heads, head_dim = 96, 8, 2, 128
        with get_context().override_server_args():
            backend, batch = _make_backend(tokens, heads, kv_heads, head_dim)
            layer = RadixAttention(
                heads, head_dim, head_dim**-0.5, num_kv_heads=kv_heads, layer_id=0
            )
            for dtype in (torch.float16, torch.bfloat16):
                q = torch.randn(tokens, heads, head_dim, device="cuda", dtype=dtype)
                k = torch.randn(tokens, kv_heads, head_dim, device="cuda", dtype=dtype)
                v = torch.randn_like(k)
                backend.init_forward_metadata(batch)
                out = backend.forward_extend(q, k, v, layer, batch)
                self.assertEqual(out.dtype, dtype)

                # Reference on the FP8-rounded inputs the kernel sees.
                qf, kf, vf = (
                    t.to(_CACHE_DTYPE).float().repeat_interleave(r, 1)
                    for t, r in ((q, 1), (k, heads // kv_heads), (v, heads // kv_heads))
                )
                scores = torch.einsum("qhd,khd->hqk", qf, kf) * layer.scaling
                mask = torch.ones(tokens, tokens, device="cuda").triu(1).bool()
                scores.masked_fill_(mask[None], -torch.inf)
                ref = torch.einsum("hqk,khd->qhd", scores.softmax(-1), vf)
                err = (out.view_as(ref).float() - ref).abs().mean()
                self.assertLess(err.item(), 0.1 * ref.abs().mean().item())

                # A graph-owned output buffer in the model dtype is filled in place.
                batch._attn_output = torch.empty(
                    tokens, heads * head_dim, device="cuda", dtype=dtype
                )
                try:
                    graph_out = backend.forward_extend(
                        q, k, v, layer, batch, save_kv_cache=False
                    )
                    self.assertEqual(
                        graph_out.data_ptr(), batch._attn_output.data_ptr()
                    )
                    torch.testing.assert_close(graph_out, out, rtol=0, atol=0)
                finally:
                    batch._attn_output = None

    def test_explicit_out_dtype_is_kept(self):
        torch.manual_seed(0)
        tokens, heads, kv_heads, head_dim = 96, 8, 2, 128
        with get_context().override_server_args():
            backend, batch = _make_backend(tokens, heads, kv_heads, head_dim)
            layer = RadixAttention(
                heads,
                head_dim,
                head_dim**-0.5,
                num_kv_heads=kv_heads,
                layer_id=0,
                out_dtype=torch.bfloat16,
            )
            q = torch.randn(tokens, heads, head_dim, device="cuda", dtype=torch.float16)
            k = torch.randn(tokens, kv_heads, head_dim, device="cuda", dtype=q.dtype)
            v = torch.randn_like(k)
            backend.init_forward_metadata(batch)
            out = backend.forward_extend(q, k, v, layer, batch)
            self.assertEqual(out.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
