"""Relative-bias prefill through the vendored forward's rel_bias keyword.

On SM100 / SM103 a call with more than one query row per sequence stages the bias band
through shared memory and adds it in the kernel; SM90 skips score_mod outside the window.
Either must give the bits of the same bias as a plain score_mod (no window, no staging) and
match an FP32 reference.
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10),
    reason="Requires an SM90 or SM100-family GPU",
)

PAGE_SIZE, HEADS, KV_HEADS, HEAD_DIM = 128, 48, 8, 128


def _inputs(q_lens, k_lens, rel_extent):
    torch.manual_seed(0)
    device, batch = "cuda", len(q_lens)
    pages = -(-max(k_lens) // PAGE_SIZE)
    total_q = sum(q_lens)
    q = (torch.randn(total_q, HEADS, HEAD_DIM, device=device) * 0.3).bfloat16()
    k = torch.randn(batch * pages, PAGE_SIZE, KV_HEADS, HEAD_DIM, device=device).bfloat16()
    v = torch.randn_like(k)
    page_table = torch.randperm(batch * pages, device=device, dtype=torch.int32)
    cu = torch.tensor((0,) + tuple(q_lens), device=device).cumsum(0).to(torch.int32)
    kwargs = dict(
        cache_seqlens=torch.tensor(k_lens, device=device, dtype=torch.int32),
        page_table=page_table.view(batch, pages),
        cu_seqlens_q=cu,
        max_seqlen_q=max(q_lens),
        causal=True,
        softmax_scale=HEAD_DIM**-0.5,
        num_splits=1,
    )
    rel_bias = torch.randn(total_q, HEADS, rel_extent, device=device).bfloat16()
    return q, k, v, kwargs, rel_bias


def _reference(q, k, v, kwargs, rel_bias, window_left):
    cu, page_table = kwargs["cu_seqlens_q"].tolist(), kwargs["page_table"]
    extent = rel_bias.shape[-1]
    outs = []
    for i, length in enumerate(kwargs["cache_seqlens"].tolist()):
        nq = cu[i + 1] - cu[i]
        ki = k[page_table[i].long()].float().flatten(0, 1)[:length]
        vi = v[page_table[i].long()].float().flatten(0, 1)[:length]
        ki = ki.repeat_interleave(HEADS // KV_HEADS, dim=1)
        vi = vi.repeat_interleave(HEADS // KV_HEADS, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q[cu[i] : cu[i + 1]].float(), ki) * HEAD_DIM**-0.5
        rel = (torch.arange(nq, device=q.device)[:, None] + length - nq) - torch.arange(length, device=q.device)
        bias = rel_bias[cu[i] : cu[i + 1]].float().permute(1, 0, 2)
        gathered = bias.gather(2, rel.clamp(0, extent - 1).expand(HEADS, -1, -1))
        scores = scores + torch.where((rel >= 0) & (rel < extent), gathered, 0.0)
        scores = scores.masked_fill(rel < 0, -torch.inf)
        if window_left is not None:
            scores = scores.masked_fill(rel > window_left, -torch.inf)
        outs.append(torch.einsum("hqk,khd->qhd", torch.softmax(scores, -1), vi))
    return torch.cat(outs)


@pytest.mark.parametrize(
    "q_lens, k_lens, rel_extent, window_left",
    [
        ((2048, 700, 1500), (2048, 700, 1500), 1024, None),
        ((256, 77, 5), (4096, 3000, 1100), 1024, None),
        ((2048, 333), (2048, 333), 512, 511),
    ],
    ids=["prefill", "extend", "local"],
)
def test_rel_bias_prefill_matches_score_mod(q_lens, k_lens, rel_extent, window_left):
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache
    from sglang.kernels.ops.attention.flash_attn.cute.interface import (
        _flash_attn_fwd,
        _rel_bias_score_mod,
    )

    q, k, v, kwargs, rel_bias = _inputs(q_lens, k_lens, rel_extent)
    window = (window_left, 0) if window_left is not None else (-1, -1)
    # As the Inkling2 layers call it: FP32 output, LSE returned, pack_gqa pinned.
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    out, lse = flash_attn_with_kvcache(
        q, k, v, window_size=window, pack_gqa=False, return_softmax_lse=True,
        out=out, rel_bias=rel_bias, **kwargs,
    )
    ref_out, ref_lse = _flash_attn_fwd(
        q, k, v,
        cu_seqlens_q=kwargs["cu_seqlens_q"], seqused_k=kwargs["cache_seqlens"],
        max_seqlen_q=kwargs["max_seqlen_q"], page_table=kwargs["page_table"],
        softmax_scale=kwargs["softmax_scale"], causal=True,
        window_size_left=window_left, window_size_right=0 if window_left is not None else None,
        pack_gqa=False, num_splits=1, return_lse=True,
        score_mod=_rel_bias_score_mod(rel_extent, False), aux_tensors=[rel_bias],
    )[:2]
    assert torch.equal(out, ref_out.float())
    assert torch.equal(lse, ref_lse)
    torch.testing.assert_close(
        out, _reference(q, k, v, kwargs, rel_bias, window_left), rtol=0, atol=2e-2
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
