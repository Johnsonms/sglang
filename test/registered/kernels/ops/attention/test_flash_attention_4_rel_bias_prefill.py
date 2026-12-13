"""Relative-bias prefill through the vendored forward's rel_bias keyword.

On SM100 / SM103 a call with more than one query row per sequence stages the bias band
through shared memory and adds it in the kernel; SM90 skips score_mod outside the window.
Either must give the bits of the same bias as a plain score_mod (no window, no staging) and
match an FP32 reference.
"""

import functools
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


# ---- Forward-level cases: the rel_bias keyword against a plain score_mod on the same call ----


@pytest.fixture
def staged(monkeypatch):
    """Records the staged-band entry of each forward compile key (None: not staged)."""
    from sglang.kernels.ops.attention.flash_attn.cute import interface

    seen, needs_compile = [], interface._needs_compile

    def spy(cache, key):
        if cache is interface._flash_attn_fwd.compile_cache:
            seen.append(key[9])  # (..., causal, score_mod_hash, score_mod_window, staged_band, ...)
        return needs_compile(cache, key)

    monkeypatch.setattr(interface, "_needs_compile", spy)
    return seen


def _sm100():
    return torch.cuda.get_device_capability()[0] == 10


def _varlen(q_lens, k_lens, heads, kv_heads, hd, hdv, paged, extent, bias_dtype, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    q = (torch.randn(sum(q_lens), heads, hd, device=dev) * 0.3).bfloat16()
    cu_q = torch.tensor((0,) + tuple(q_lens), device=dev).cumsum(0).to(torch.int32)
    kwargs = dict(cu_seqlens_q=cu_q, max_seqlen_q=max(q_lens))
    if paged:
        pages = max(1, -(-max(k_lens) // PAGE_SIZE))
        k = torch.randn(len(k_lens) * pages, PAGE_SIZE, kv_heads, hd, device=dev).bfloat16()
        v = torch.randn(len(k_lens) * pages, PAGE_SIZE, kv_heads, hdv, device=dev).bfloat16()
        kwargs.update(
            page_table=torch.randperm(len(k_lens) * pages, device=dev, dtype=torch.int32).view(
                len(k_lens), pages
            ),
            seqused_k=torch.tensor(k_lens, device=dev, dtype=torch.int32),
        )
    else:
        k = torch.randn(sum(k_lens), kv_heads, hd, device=dev).bfloat16()
        v = torch.randn(sum(k_lens), kv_heads, hdv, device=dev).bfloat16()
        kwargs.update(
            cu_seqlens_k=torch.tensor((0,) + tuple(k_lens), device=dev).cumsum(0).to(torch.int32),
            max_seqlen_k=max(k_lens),
        )
    rel_bias = torch.randn(sum(q_lens), heads, extent, device=dev).to(bias_dtype)
    return q, k, v, rel_bias, kwargs


def _seq_kv(k, v, kwargs, i, length):
    if "page_table" in kwargs:
        pages = kwargs["page_table"][i].long()
        return k[pages].flatten(0, 1)[:length], v[pages].flatten(0, 1)[:length]
    start = kwargs["cu_seqlens_k"][i].item()
    return k[start : start + length], v[start : start + length]


def _fp32_reference(q, k, v, rel_bias, kwargs, k_lens, sink=None):
    cu = kwargs["cu_seqlens_q"].tolist()
    heads, kv_heads, extent = q.shape[1], k.shape[-2], rel_bias.shape[-1]
    outs = []
    for i, length in enumerate(k_lens):
        nq = cu[i + 1] - cu[i]
        if nq == 0:
            continue
        ki, vi = (t.float().repeat_interleave(heads // kv_heads, dim=1) for t in _seq_kv(k, v, kwargs, i, length))
        scores = torch.einsum("qhd,khd->hqk", q[cu[i] : cu[i + 1]].float(), ki) * q.shape[-1] ** -0.5
        rel = (torch.arange(nq, device=q.device)[:, None] + length - nq) - torch.arange(length, device=q.device)
        bias = rel_bias[cu[i] : cu[i + 1]].float().permute(1, 0, 2)
        gathered = bias.gather(2, rel.clamp(0, extent - 1).expand(heads, -1, -1))
        scores = scores + torch.where((rel >= 0) & (rel < extent), gathered, 0.0)
        scores = scores.masked_fill(rel < 0, -torch.inf)
        if sink is not None:
            sink_col = sink.float()[:, None, None].expand(-1, nq, 1)
            probs = torch.softmax(torch.cat([scores, sink_col], -1), -1)[..., :-1]
        else:
            probs = torch.softmax(scores, -1)
        outs.append(torch.einsum("hqk,khd->qhd", probs, vi))
    return torch.cat(outs)


def _both(q, k, v, rel_bias, kwargs, **extra):
    """(rel_bias keyword, plain score_mod) outputs and LSEs of the same causal call."""
    from sglang.kernels.ops.attention.flash_attn.cute.interface import (
        _flash_attn_fwd,
        _rel_bias_score_mod,
    )

    common = dict(causal=True, return_lse=True, **kwargs, **extra)
    out, lse = _flash_attn_fwd(q, k, v, rel_bias=rel_bias, **common)[:2]
    ref_out, ref_lse = _flash_attn_fwd(
        q, k, v, score_mod=_rel_bias_score_mod(rel_bias.shape[-1], False),
        aux_tensors=[rel_bias], **common,
    )[:2]
    return out, lse, ref_out, ref_lse


@pytest.mark.parametrize(
    "name, q_lens, k_lens, heads, kv_heads, hd, hdv, paged, extent, bias_dtype, extra",
    [
        # FP16 bias: the band widens 16 bits as BF16, so it must not stage.
        ("fp16_bias", (700, 300), (900, 300), 8, 2, 128, 128, True, 1024, torch.float16, {}),
        ("pack_gqa", (700, 300), (900, 300), 16, 2, 128, 128, True, 1024, torch.bfloat16, {"pack_gqa": True}),
        ("unpaged", (700, 300), (900, 300), 8, 2, 128, 128, False, 1024, torch.bfloat16, {}),
        ("hd64", (700, 300), (900, 300), 8, 2, 64, 64, True, 1024, torch.bfloat16, {}),
        ("hd256", (700, 300), (900, 300), 8, 2, 256, 256, False, 1024, torch.bfloat16, {}),
        ("extent1000", (700, 300), (2100, 300), 8, 2, 128, 128, True, 1000, torch.bfloat16, {}),
        ("trailing_empty", (700, 300, 0), (900, 300, 128), 8, 2, 128, 128, True, 1024, torch.bfloat16, {}),
        # tile_n 64: the different-head-dim split-KV config; the band copy is 128 columns wide.
        ("hd192_128_split", (64, 64), (8192, 6000), 8, 2, 192, 128, False, 1024, torch.bfloat16, {"num_splits": 4}),
        ("sink", (700, 300), (900, 300), 8, 2, 128, 128, True, 1024, torch.bfloat16, {"sink": True}),
    ],
    ids=lambda x: x if isinstance(x, str) else None,
)
def test_rel_bias_keyword_matches_plain_score_mod(
    staged, name, q_lens, k_lens, heads, kv_heads, hd, hdv, paged, extent, bias_dtype, extra
):
    """Same bits as the plain score_mod and within 2e-2 of FP32. On SM100 the band is staged
    only for a BF16 bias at tile_n 128."""
    extra = dict(extra)
    q, k, v, rel_bias, kwargs = _varlen(q_lens, k_lens, heads, kv_heads, hd, hdv, paged, extent, bias_dtype)
    sink = None
    if extra.pop("sink", False):
        sink = torch.randn(heads, device="cuda", dtype=torch.float32)
        extra["learnable_sink"] = sink
    out, lse, ref_out, ref_lse = _both(q, k, v, rel_bias, kwargs, **extra)
    if _sm100():
        expect_staged = name not in ("fp16_bias", "hd192_128_split")
        assert (staged[0] is not None) == expect_staged, staged
    assert torch.equal(out, ref_out)
    assert torch.equal(lse, ref_lse)
    ref = _fp32_reference(q, k, v, rel_bias, kwargs, k_lens, sink=sink)
    assert (out.float() - ref).abs().max().item() < 2e-2


@functools.cache
def _left_window_mask_mod(left):
    """An aux-free mask_mod (rel_bias takes the aux_tensors)."""
    import cutlass
    import cutlass.cute as cute

    from sglang.kernels.ops.attention.flash_attn.cute import utils

    @cute.jit
    def mask(batch, head, m_idx, n_idx, seqlen_info, aux_tensors):
        offset = seqlen_info.seqlen_k - seqlen_info.seqlen_q - left
        return n_idx >= m_idx + utils.scalar_to_ssa(offset, cutlass.Int32)

    return mask


def test_rel_bias_with_mask_mod_matches_plain_score_mod(staged):
    """mask_mod next to the staged band: the same bits as the plain score_mod path with the
    same mask_mod (the mask_mod's own semantics are not what this checks)."""
    q, k, v, rel_bias, kwargs = _varlen((700, 300), (900, 300), 8, 2, 128, 128, True, 1024, torch.bfloat16)
    out, lse, ref_out, ref_lse = _both(q, k, v, rel_bias, kwargs, mask_mod=_left_window_mask_mod(300))
    if _sm100():
        assert staged[0] is not None
    assert torch.equal(out, ref_out)
    assert torch.equal(lse, ref_lse)


def test_rel_bias_tensor_hint_is_not_read_on_the_host(staged):
    """A CUDA-tensor max_seqlen_q hint must not be compared on the host: the call is captured
    in a CUDA graph and replays the eager bits."""
    from sglang.kernels.ops.attention.flash_attn.cute.interface import _flash_attn_fwd

    q, k, v, rel_bias, kwargs = _varlen((700, 300), (900, 300), 8, 2, 128, 128, True, 1024, torch.bfloat16)
    kwargs["max_seqlen_q"] = torch.tensor(700, device="cuda", dtype=torch.int32)
    eager = _flash_attn_fwd(q, k, v, rel_bias=rel_bias, causal=True, **kwargs)[0].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _flash_attn_fwd(q, k, v, rel_bias=rel_bias, causal=True, **kwargs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _flash_attn_fwd(q, k, v, rel_bias=rel_bias, causal=True, **kwargs)[0]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)


def test_rel_bias_prefill_bits_do_not_depend_on_the_batch(staged):
    """Batch-invariant mode with the band staged: the first sequence's rows have the same bits
    alone and next to other sequences."""
    from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
        is_batch_invariant,
        set_batch_invariant,
    )
    from sglang.kernels.ops.attention.flash_attn.cute.interface import _flash_attn_fwd

    q_lens, k_lens = (300,) * 16, (2000,) * 16
    q, k, v, rel_bias, kwargs = _varlen(q_lens, k_lens, 8, 2, 128, 128, True, 1024, torch.bfloat16)

    def first(batch):
        rows = 300 * batch
        sub = dict(
            cu_seqlens_q=kwargs["cu_seqlens_q"][: batch + 1], max_seqlen_q=300,
            page_table=kwargs["page_table"][:batch], seqused_k=kwargs["seqused_k"][:batch],
        )
        out = _flash_attn_fwd(q[:rows], k, v, rel_bias=rel_bias[:rows], causal=True, num_splits=0, **sub)[0]
        return out[:300].clone()

    previous = is_batch_invariant()
    set_batch_invariant(True)
    try:
        results = {batch: first(batch) for batch in (1, 4, 16)}
    finally:
        set_batch_invariant(previous)
    if _sm100():
        assert all(band is not None for band in staged), staged
    assert all(torch.equal(r, results[1]) for r in results.values())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
