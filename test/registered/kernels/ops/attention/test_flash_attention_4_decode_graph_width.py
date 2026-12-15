"""Eager and CUDA-graph decode give the same FA4 result on the SM100 family.

FA4 sizes split-KV from the page table's width. CUDA-graph decode fills a
max_num_pages-wide table (normal_decode_set_metadata); eager decode on the SM100
family builds its table at the same width, so both calls choose the same splits
and return the same bits.
"""

import math

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires an SM100-family GPU",
)

PAGE_SIZE, HEADS, KV_HEADS, HEAD_DIM = 128, 32, 8, 128
MAX_KV_LEN = 40960  # Qwen3-8B's req_to_token row width
CASES = {
    "one_short": (700,),
    "four_mixed": (300, 1500, 820, 211),
    "eight_with_long": (512, 1300, 260, 900, 1490, 333, 9000, 30000),
}


def _setup(lengths):
    torch.manual_seed(0)
    device, batch = "cuda", len(lengths)
    pages = [math.ceil(n / PAGE_SIZE) for n in lengths]
    pool_pages = sum(pages) + 1
    shape = (pool_pages, PAGE_SIZE, KV_HEADS, HEAD_DIM)
    k = torch.randn(shape, device=device).bfloat16()
    v = torch.randn_like(k)
    q = torch.randn(batch, HEADS, HEAD_DIM, device=device).bfloat16()
    # Token slots per request, pages shuffled; slot 0 page is never used.
    order = torch.randperm(pool_pages - 1, device=device) + 1
    req_to_token = torch.zeros(batch, MAX_KV_LEN, dtype=torch.int32, device=device)
    start = 0
    for i, n in enumerate(pages):
        own = order[start : start + n]
        start += n
        offsets = torch.arange(PAGE_SIZE, device=device)
        slots = (own[:, None] * PAGE_SIZE + offsets).flatten()
        req_to_token[i, : slots.numel()] = slots.int()
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    return q, k, v, req_to_token, seq_lens


def _call(q, k, v, page_table, seq_lens):
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache

    batch = q.shape[0]
    return flash_attn_with_kvcache(
        q=q,
        k_cache=k,
        v_cache=v,
        page_table=page_table,
        cache_seqlens=seq_lens,
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32, device=q.device),
        max_seqlen_q=1,
        softmax_scale=HEAD_DIM**-0.5,
        causal=True,
        num_splits=0,
    )


def test_only_fa4_sm100_non_mla_decode_takes_the_graph_width():
    from sglang.srt.layers.attention.flashattention_backend import (
        fa4_eager_decode_uses_graph_width as uses,
    )

    assert uses(4, False, (10, 0)) and uses(4, False, (10, 3))
    assert not uses(3, False, (10, 0))
    assert not uses(4, True, (10, 0))
    assert not uses(4, False, (9, 0)) and not uses(4, False, (12, 0))


@pytest.mark.parametrize("case", sorted(CASES))
def test_eager_decode_matches_graph_replay(case):
    from sglang.kernels.ops.attention.metadata import normal_decode_set_metadata

    q, k, v, req_to_token, seq_lens = _setup(CASES[case])
    batch = q.shape[0]
    max_num_pages = MAX_KV_LEN // PAGE_SIZE
    req_pool_indices = torch.arange(batch, dtype=torch.int64, device=q.device)

    # Eager, as the backend builds it on the SM100 family: max_kv_len wide.
    strided = torch.arange(0, MAX_KV_LEN, PAGE_SIZE, device=q.device)
    eager_table = req_to_token[req_pool_indices, :MAX_KV_LEN][:, strided] // PAGE_SIZE
    eager = _call(q, k, v, eager_table, seq_lens)

    # CUDA graph: the decode buffers filled by the replay metadata kernel.
    cache_seqlens = torch.zeros(batch, dtype=torch.int32, device=q.device)
    cu_seqlens_k = torch.zeros(batch + 1, dtype=torch.int32, device=q.device)
    graph_table = torch.zeros(batch, max_num_pages, dtype=torch.int32, device=q.device)
    normal_decode_set_metadata(
        cache_seqlens,
        cu_seqlens_k,
        graph_table,
        req_to_token,
        req_pool_indices,
        max_num_pages,
        seq_lens,
        0,
        PAGE_SIZE,
    )
    _call(q, k, v, graph_table, cache_seqlens)  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _call(q, k, v, graph_table, cache_seqlens)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(eager, out)
