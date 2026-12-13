"""Deterministic inference needs FA4's batch-invariant mode: the bits of a query
row depend on that row and its keys only, not on the pass that computes it.

The last query row of one request is computed in eight passes through
flash_attn_with_kvcache (paged KV, causal, one split, as the FA backend calls it
under deterministic inference): alone as a decode step, alone inside longer
query chunks up to a full prefill, and batched with other requests. All eight
must agree bit for bit.
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires an SM100-family GPU",
)

PAGE_SIZE = 128
LENGTHS = (4097, 1500, 300, 129)


@pytest.fixture(scope="module")
def batch_invariant_mode():
    from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance

    previous = batch_invariance.is_batch_invariant()
    batch_invariance.set_batch_invariant(True)
    yield
    batch_invariance.set_batch_invariant(previous)


def _last_rows(requests, keys, values, queries, window):
    """requests: (request index, number of trailing query rows). Returns the
    output of each request's last query row."""
    from sglang.kernels.ops.attention.flash_attention_v4 import (
        flash_attn_with_kvcache,
    )

    device = queries[0].device
    num_pages = [-(-keys[r].shape[0] // PAGE_SIZE) for r, _ in requests]
    k_pages, v_pages, table, cu_seqlens_q, first_page = [], [], [], [0], 0
    for (r, num_q), pages in zip(requests, num_pages):
        for pool, source in ((k_pages, keys[r]), (v_pages, values[r])):
            padded = source.new_zeros(pages * PAGE_SIZE, *source.shape[1:])
            padded[: source.shape[0]] = source
            pool.append(padded.view(pages, PAGE_SIZE, *source.shape[1:]))
        table.append(
            list(range(first_page, first_page + pages)) + [0] * (max(num_pages) - pages)
        )
        first_page += pages
        cu_seqlens_q.append(cu_seqlens_q[-1] + num_q)
    out = flash_attn_with_kvcache(
        q=torch.cat([queries[r][-num_q:] for r, num_q in requests]),
        k_cache=torch.cat(k_pages),
        v_cache=torch.cat(v_pages),
        page_table=torch.tensor(table, device=device, dtype=torch.int32),
        cache_seqlens=torch.tensor(
            [keys[r].shape[0] for r, _ in requests], device=device, dtype=torch.int32
        ),
        cu_seqlens_q=torch.tensor(cu_seqlens_q, device=device, dtype=torch.int32),
        max_seqlen_q=max(num_q for _, num_q in requests),
        causal=True,
        window_size=window,
        num_splits=1,
    )
    torch.cuda.synchronize()
    return {
        r: out[cu_seqlens_q[i + 1] - 1].clone() for i, (r, _) in enumerate(requests)
    }


@pytest.mark.parametrize("window", [(-1, -1), (127, 0)], ids=["full", "swa128"])
@pytest.mark.parametrize(
    "head_dim,num_heads,num_kv_heads",
    [(128, 8, 2), (64, 4, 4), (256, 8, 4)],
    ids=["hd128_gqa", "hd64", "hd256_gqa"],
)
@pytest.mark.parametrize("target", [0, 1], ids=["len4097", "len1500"])
def test_last_row_bits_do_not_depend_on_the_pass(
    batch_invariant_mode, head_dim, num_heads, num_kv_heads, window, target
):
    torch.manual_seed(0)
    device = "cuda"

    def rand(length, heads):
        return torch.randn(length, heads, head_dim, device=device, dtype=torch.bfloat16)

    keys = [rand(length, num_kv_heads) for length in LENGTHS]
    values = [rand(length, num_kv_heads) for length in LENGTHS]
    queries = [rand(length, num_heads) for length in LENGTHS]
    a, b, c = [i for i in range(len(LENGTHS)) if i != target]
    passes = {
        "alone_1": [(target, 1)],
        "alone_2": [(target, 2)],
        "alone_37": [(target, 37)],
        "alone_300": [(target, 300)],
        "alone_full": [(target, LENGTHS[target])],
        "batch_all_1": [(a, 1), (target, 1), (b, 1), (c, 1)],
        "batch_mixed_1": [(a, 100), (target, 1), (b, 129), (c, 1)],
        "batch_mixed_300": [(a, 1), (target, 300), (b, 129), (c, 64)],
    }
    rows = {
        name: _last_rows(requests, keys, values, queries, window)[target]
        for name, requests in passes.items()
    }
    differing = [
        name for name, row in rows.items() if not torch.equal(row, rows["alone_1"])
    ]
    assert not differing, f"rows differ from the single-row decode pass: {differing}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
