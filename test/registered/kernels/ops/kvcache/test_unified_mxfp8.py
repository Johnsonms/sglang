"""Unified MXFP8 payload, scales, page moves, and FA4 attention parity."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=420, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_device_sm() < 100, reason="Requires Blackwell"
)
PS, HD = 128, 128


def _make_unified_pool(heads, page_size=PS):
    from sglang.srt.mem_cache.kv.layout.mha import MHASubPoolSpec, MHAView
    from sglang.test.unified_allocator_fixtures import arena_of

    specs = [
        MHASubPoolSpec(
            name=name,
            layer_num=2,
            head_num=heads,
            head_dim=HD,
            store_dtype=torch.uint8,
            kv_cache_dtype=torch.float8_e4m3fn,
            is_mxfp8=True,
            grow_direction=grow,
        )
        for name, grow in (("full", "down"), ("swa", "up"))
    ]
    arena = arena_of(
        specs,
        total_bytes=8 * PS * specs[0].entry_bytes(),
        device="cuda",
        page_size=page_size,
    )
    return MHAView(
        arena=arena, spec=specs[0], page_size=page_size, model_layer_ids=(0, 1)
    )


@pytest.mark.parametrize("pack_gqa", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize(
    "relative_bias,bias_dtype",
    [(False, torch.float32), (True, torch.float32), (True, torch.bfloat16)],
    ids=["unbiased", "fp32_bias", "bf16_bias"],
)
@pytest.mark.parametrize("query_tokens,num_splits", [(1, 1), (8, 1), (129, 1), (8, 32)])
@pytest.mark.parametrize("window", [-1, 127], ids=["full", "swa128"])
def test_fa4_matches_mxfp8_and_bf16_references(
    query_tokens, num_splits, window, relative_bias, bias_dtype, pack_gqa
):
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache
    from sglang.kernels.ops.quantization.mxfp8_quant import to_mxfp8
    from sglang.srt.mem_cache.layout.paged_view import paged_view
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPoolMXFP8

    torch.manual_seed(7)
    heads = 2
    group = 8 if pack_gqa else 6
    query_heads = heads * group
    unified = _make_unified_pool(heads)
    static = MHATokenToKVPoolMXFP8(
        size=unified.size,
        page_size=PS,
        dtype=torch.float8_e4m3fn,
        head_num=heads,
        head_dim=HD,
        layer_num=1,
        device="cuda",
        enable_memory_saver=False,
    )
    loc = torch.arange(PS, 4 * PS, device="cuda")
    k, v = [
        torch.randn(loc.numel(), heads, HD, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    ]
    small_pages = _make_unified_pool(heads, page_size=16)
    for pool in (unified, static, small_pages):
        pool.set_kv_buffer(
            SimpleNamespace(layer_id=0), KVWriteLoc(loc, physical=True), k, v
        )
    for family in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
        assert torch.equal(
            getattr(small_pages, family)[0][loc].view(torch.uint8),
            getattr(unified, family)[0][loc].view(torch.uint8),
        )
    q = to_mxfp8(
        torch.randn(query_tokens, query_heads, HD, device="cuda", dtype=torch.bfloat16)
    )
    kwargs = dict(
        q=q.data,
        sfq=q.scale.view(torch.float8_e8m0fnu),
        page_table=torch.tensor([[1, 2, 3]], dtype=torch.int32, device="cuda"),
        cache_seqlens=torch.tensor([loc.numel()], dtype=torch.int32, device="cuda"),
        cu_seqlens_q=torch.tensor([0, query_tokens], dtype=torch.int32, device="cuda"),
        max_seqlen_q=query_tokens,
        causal=True,
        window_size=(window, 0),
        num_splits=num_splits,
        pack_gqa=pack_gqa,
    )
    if relative_bias:
        from sglang.srt.models.inkling_common.attn import (
            get_inkling_relative_attention_score_mod,
        )

        kwargs.update(
            score_mod=get_inkling_relative_attention_score_mod(1024),
            aux_tensors=[
                torch.randn(
                    query_tokens, query_heads, 1024, device="cuda", dtype=bias_dtype
                )
            ],
        )
    outputs = []
    for pool in (unified, static):
        sk, sv = pool.get_kv_scale_buffer(0)
        outputs.append(
            flash_attn_with_kvcache(
                k_cache=paged_view(pool.get_key_buffer(0), PS),
                v_cache=paged_view(pool.get_value_buffer(0), PS),
                sfk=sk,
                sfv=sv,
                out=torch.empty_like(q.data, dtype=torch.float32),
                **kwargs,
            )
        )
    torch.testing.assert_close(outputs[0], outputs[1], atol=3e-3, rtol=3e-3)

    def dequantize(data, scales):
        scale = torch.exp2(scales.view(torch.uint8).float() - 127)
        return (
            data.view(torch.float8_e4m3fn).float() * scale.repeat_interleave(32, dim=-1)
        ).bfloat16()

    reference_kwargs = {
        key: value for key, value in kwargs.items() if key not in ("q", "sfq")
    }
    reference = flash_attn_with_kvcache(
        q=dequantize(q.data, q.scale),
        k_cache=paged_view(
            dequantize(unified.k_buffer[0], unified.k_scale_buffer[0]), PS
        ),
        v_cache=paged_view(
            dequantize(unified.v_buffer[0], unified.v_scale_buffer[0]), PS
        ),
        out=torch.empty_like(q.data, dtype=torch.float32),
        **reference_kwargs,
    )
    torch.testing.assert_close(outputs[0], reference, atol=3e-3, rtol=3e-3)

    if relative_bias and query_tokens == 1 and window == -1:
        # Verify the relative-bias convention independently of FA4.
        query = dequantize(q.data, q.scale).float()
        keys = dequantize(unified.k_buffer[0], unified.k_scale_buffer[0])[loc]
        values = dequantize(unified.v_buffer[0], unified.v_scale_buffer[0])[loc]
        keys = keys.repeat_interleave(group, dim=1).float()
        values = values.repeat_interleave(group, dim=1).float()
        scores = torch.einsum("thd,shd->hts", query, keys) / HD**0.5
        bias = kwargs["aux_tensors"][0][..., : loc.numel()].flip(-1).transpose(0, 1)
        expected = torch.einsum("hts,shd->thd", (scores + bias).softmax(-1), values)
        torch.testing.assert_close(outputs[0], expected, atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("window", [-1, 127], ids=["full", "swa128"])
@pytest.mark.parametrize("query_tokens", [1, 129])
@pytest.mark.parametrize("num_splits", [1, 4], ids=["unsplit", "split4"])
def test_fa4_dense_mxfp8_qk_matches_bf16_reference(num_splits, query_tokens, window):
    """Dense MXFP8 Q / K with BF16 V: per-token scales reach the block-scaled QK kernel.

    The split ids guard the interleaved scale chunks following the K blocks of each
    split: a wrong chunk index gives a result far outside the tolerance.
    """
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
    from sglang.kernels.ops.quantization.mxfp8_quant import to_mxfp8

    torch.manual_seed(7)
    batch, keys, kv_heads, group = 2, 3 * PS, 2, 6
    q = to_mxfp8(
        torch.randn(
            batch,
            query_tokens,
            kv_heads * group,
            HD,
            device="cuda",
            dtype=torch.bfloat16,
        )
    )
    k = to_mxfp8(
        torch.randn(batch, keys, kv_heads, HD, device="cuda", dtype=torch.bfloat16)
    )
    v = torch.randn(batch, keys, kv_heads, HD, device="cuda", dtype=torch.bfloat16)

    def dequantize(x):
        scale = torch.exp2(x.scale.view(torch.uint8).float() - 127)
        return (
            x.data.view(torch.float8_e4m3fn).float()
            * scale.repeat_interleave(32, dim=-1)
        ).bfloat16()

    kwargs = dict(
        causal=True, window_size=(window, 0), pack_gqa=False, num_splits=num_splits
    )
    out = flash_attn_varlen_func(
        q=q.data,
        k=k.data,
        v=v,
        sfq=q.scale.view(torch.float8_e8m0fnu),
        sfk=k.scale.view(torch.float8_e8m0fnu),
        **kwargs,
    )
    reference = flash_attn_varlen_func(q=dequantize(q), k=dequantize(k), v=v, **kwargs)
    torch.testing.assert_close(out.float(), reference.float(), atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("pack_gqa", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("window", [-1, 127], ids=["full", "swa128"])
@pytest.mark.parametrize("query_tokens", [(1,), (129,), (129, 5, 300)])
@pytest.mark.parametrize("num_splits", [1, 4], ids=["unsplit", "split4"])
def test_fa4_paged_mxfp8_qk_matches_bf16_reference(
    num_splits, query_tokens, window, pack_gqa
):
    """Paged MXFP8 K, varlen MXFP8 Q, BF16 V: the kernel reads the per-token scales."""
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
    from sglang.kernels.ops.quantization.mxfp8_quant import to_mxfp8

    torch.manual_seed(7)
    kv_heads, group = 2, 8 if pack_gqa else 6
    keys = [3 * PS, PS + 2, 8 * PS - 24][: len(query_tokens)]
    pages = [-(-n // PS) for n in keys]
    num_pages = sum(pages) + 2
    order = torch.randperm(num_pages, device="cuda").int()
    page_table = torch.zeros(len(keys), max(pages), dtype=torch.int32, device="cuda")
    start = 0
    for i, n in enumerate(pages):
        page_table[i, :n] = order[start : start + n]
        start += n
    q = to_mxfp8(
        torch.randn(
            sum(query_tokens), kv_heads * group, HD, device="cuda", dtype=torch.bfloat16
        )
    )
    k = to_mxfp8(
        torch.randn(num_pages, PS, kv_heads, HD, device="cuda", dtype=torch.bfloat16)
    )
    v = torch.randn(num_pages, PS, kv_heads, HD, device="cuda", dtype=torch.bfloat16)

    def dequantize(x):
        scale = torch.exp2(x.scale.view(torch.uint8).float() - 127)
        return (
            x.data.view(torch.float8_e4m3fn).float()
            * scale.repeat_interleave(32, dim=-1)
        ).bfloat16()

    kwargs = dict(
        v=v,
        cu_seqlens_q=torch.tensor(
            [0, *torch.tensor(query_tokens).cumsum(0).tolist()],
            dtype=torch.int32,
            device="cuda",
        ),
        seqused_k=torch.tensor(keys, dtype=torch.int32, device="cuda"),
        max_seqlen_q=max(query_tokens),
        page_table=page_table,
        causal=True,
        window_size=(window, 0),
        pack_gqa=pack_gqa,
        num_splits=num_splits,
    )
    out = flash_attn_varlen_func(
        q=q.data,
        k=k.data,
        sfq=q.scale.view(torch.float8_e8m0fnu),
        # A KV pool stores the scales per token.
        sfk=k.scale.view(torch.float8_e8m0fnu).reshape(num_pages * PS, kv_heads, -1),
        **kwargs,
    )
    reference = flash_attn_varlen_func(q=dequantize(q), k=dequantize(k), **kwargs)
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out.float(), reference.float(), atol=3e-3, rtol=3e-3)


def _paged_mxfp8_case(page_size, query_tokens, keys, pack_gqa):
    """MXFP8 Q / K / V of a paged cache with shuffled pages, and the dequantized copies."""
    from sglang.kernels.ops.quantization.mxfp8_quant import to_mxfp8

    torch.manual_seed(7)
    kv_heads, group = 2, 8 if pack_gqa else 6
    pages = [-(-n // page_size) for n in keys]
    num_pages = sum(pages) + 2
    order = torch.randperm(num_pages, device="cuda").int()
    page_table = torch.zeros(len(keys), max(pages), dtype=torch.int32, device="cuda")
    start = 0
    for i, n in enumerate(pages):
        page_table[i, :n] = order[start : start + n]
        start += n

    def randn(*shape):
        return torch.randn(*shape, HD, device="cuda", dtype=torch.bfloat16)

    q = to_mxfp8(randn(sum(query_tokens), kv_heads * group))
    k, v = (to_mxfp8(randn(num_pages, page_size, kv_heads)) for _ in range(2))

    def dequantize(x):
        scale = torch.exp2(x.scale.view(torch.uint8).float() - 127)
        return (
            x.data.view(torch.float8_e4m3fn).float()
            * scale.repeat_interleave(32, dim=-1)
        ).bfloat16()

    def scales(x):
        return x.scale.view(torch.float8_e8m0fnu).reshape(*x.data.shape[:-1], -1)

    kwargs = dict(
        cu_seqlens_q=torch.tensor(
            [0, *torch.tensor(query_tokens).cumsum(0).tolist()],
            dtype=torch.int32,
            device="cuda",
        ),
        seqused_k=torch.tensor(keys, dtype=torch.int32, device="cuda"),
        max_seqlen_q=max(query_tokens),
        page_table=page_table,
        causal=True,
        pack_gqa=pack_gqa,
    )
    mxfp8 = dict(
        q=q.data, k=k.data, v=v.data, sfq=scales(q), sfk=scales(k), sfv=scales(v)
    )
    reference = dict(q=dequantize(q), k=dequantize(k), v=dequantize(v))
    return mxfp8, reference, kwargs


@pytest.mark.parametrize("pack_gqa", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("num_splits", [1, 4], ids=["unsplit", "split4"])
def test_fa4_page16_mxfp8_qkv_matches_bf16_reference(num_splits, pack_gqa):
    """MXFP8 Q / K / V attended through 16-token pages (the page-128 ids never do this).

    Guards the page and offset lookup of the scale rows and of the V rows the kernel
    dequantizes: with pages shorter than a KV block one block spans eight pages, and a
    lookup per block instead of per token reads seven of them from the wrong page.
    """
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    mxfp8, reference, kwargs = _paged_mxfp8_case(
        16, (129, 5, 300), [3 * PS, PS + 2, 8 * PS - 24], pack_gqa
    )
    kwargs.update(window_size=(-1, 0), num_splits=num_splits)
    out = flash_attn_varlen_func(**mxfp8, **kwargs)
    expected = flash_attn_varlen_func(**reference, **kwargs)
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out.float(), expected.float(), atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("pack_gqa", [False, True], ids=["unpacked", "packed"])
@pytest.mark.parametrize("query_tokens", [(1, 1, 1), (129, 5, 300)])
def test_fa4_split_mxfp8_returns_lse(query_tokens, pack_gqa):
    """Split MXFP8 Q / K / V attention returns the log-sum-exp of the whole key range.

    Guards the LSE of the split path, which the combine kernel writes from the partial
    LSEs: a missing or per-split LSE differs from the BF16 kernel's by far more than
    the tolerance (the splits cover different keys).
    """
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    mxfp8, reference, kwargs = _paged_mxfp8_case(
        PS, query_tokens, [3 * PS, PS + 2, 8 * PS - 24], pack_gqa
    )
    kwargs.update(window_size=(-1, 0), num_splits=4, return_softmax_lse=True)
    out, lse = flash_attn_varlen_func(**mxfp8, **kwargs)
    expected, expected_lse = flash_attn_varlen_func(**reference, **kwargs)
    assert torch.isfinite(lse).all()
    torch.testing.assert_close(out.float(), expected.float(), atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(lse, expected_lse, atol=3e-3, rtol=3e-3)


def _repeat_request(mxfp8, kwargs, batch):
    """The one-row request of a _paged_mxfp8_case, batch times, on the same pages."""
    rows = dict(mxfp8, q=mxfp8["q"].expand(batch, -1, -1).contiguous())
    rows["sfq"] = mxfp8["sfq"].expand(batch, -1, -1).contiguous()
    batched = dict(
        kwargs,
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32, device="cuda"),
        seqused_k=kwargs["seqused_k"].expand(batch).contiguous(),
        page_table=kwargs["page_table"].expand(batch, -1).contiguous(),
    )
    return rows, batched


@pytest.fixture
def selected_splits(monkeypatch):
    """The split counts of the forward configs selected while the test runs."""
    from sglang.kernels.ops.attention.flash_attn.cute import interface

    counts, get_fwd_config = [], interface._get_fwd_config

    def spy(**kwargs):
        config, inputs = get_fwd_config(**kwargs)
        counts.append(config.num_splits)
        return config, inputs

    monkeypatch.setattr(interface, "_get_fwd_config", spy)
    return counts


def test_fa4_mxfp8_automatic_split_count_splits_a_long_decode(selected_splits):
    """One decode row over 16,375 keys with the split count left open (0) is split.

    Guards the selector: MXFP8 was pinned to one split when its kernels could not
    split; with the pin back, the selected count here is 1. The result is also checked
    against the BF16 kernel on the dequantized inputs.
    """
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    mxfp8, reference, kwargs = _paged_mxfp8_case(PS, (1,), [128 * PS - 9], True)
    kwargs.update(window_size=(-1, 0), num_splits=0)
    out = flash_attn_varlen_func(**mxfp8, **kwargs)
    assert selected_splits[-1] > 1
    expected = flash_attn_varlen_func(**reference, **kwargs)
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out.float(), expected.float(), atol=3e-3, rtol=3e-3)


def test_fa4_mxfp8_batch_invariant_automatic_split_count_is_one(selected_splits):
    """In batch-invariant mode an open split count (0) means one split at every batch size.

    Guards the pin: the automatic count depends on the batch size (74 splits for this
    row alone, 18 in a batch of 4, 1 in a batch of 64 on B200), and a row combined
    from another number of splits has other bits (up to 2.4e-4 apart).
    """
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
    from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance

    mxfp8, _, kwargs = _paged_mxfp8_case(PS, (1,), [128 * PS - 9], True)
    kwargs.update(window_size=(-1, 0), num_splits=0)
    previous = batch_invariance.is_batch_invariant()
    batch_invariance.set_batch_invariant(True)
    try:
        rows = []
        for batch in (1, 4, 64):
            rows_in, batched = _repeat_request(mxfp8, kwargs, batch)
            out = flash_attn_varlen_func(**rows_in, **batched)
            assert selected_splits[-1] == 1
            rows.append(out[0].clone())
    finally:
        batch_invariance.set_batch_invariant(previous)
    assert torch.equal(rows[1], rows[0]) and torch.equal(rows[2], rows[0])


def test_fa4_mxfp8_flat_q_scale_layout_same_bits():
    """Q scales given as (tokens, 1, heads * 4) give the bits of the (tokens, heads, 4) layout.

    Guards the wrapper's view of the scales into the layout of Q: passing a buffer of
    the right rank through unchanged makes the kernel entry reject this layout
    ("Row-wise scales.q must have shape ...").
    """
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    mxfp8, _, kwargs = _paged_mxfp8_case(PS, (5,), [3 * PS - 5], False)
    kwargs.update(window_size=(-1, 0), num_splits=1)
    expected = flash_attn_varlen_func(**mxfp8, **kwargs)
    flat = dict(mxfp8, sfq=mxfp8["sfq"].reshape(5, 1, -1))
    assert torch.equal(flash_attn_varlen_func(**flat, **kwargs), expected)


def test_fa4_mxfp8_batch_invariant_kernel_entry_rejects_fp32_out(monkeypatch):
    """The kernel entry itself refuses to write an FP32 out in batch-invariant mode.

    Guards the entry below the wrapper: with the wrapper's own choice bypassed, a
    direct FP32 write would give a row other bits than the BF16 kernel plus cast.
    """
    from sglang.kernels.ops.attention import flash_attention_v4
    from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance

    mxfp8, _, kwargs = _paged_mxfp8_case(PS, (1,), [3 * PS - 5], False)
    kwargs.update(window_size=(-1, 0), num_splits=1)
    monkeypatch.setattr(flash_attention_v4, "_mxfp8_fp32_out_direct", lambda *a: True)
    previous = batch_invariance.is_batch_invariant()
    batch_invariance.set_batch_invariant(True)
    try:
        with pytest.raises((AssertionError, ValueError)):
            flash_attention_v4.flash_attn_varlen_func(
                **mxfp8, **kwargs, out=torch.empty(1, 12, HD, device="cuda")
            )
    finally:
        batch_invariance.set_batch_invariant(previous)


def test_fa4_mxfp8_batch_invariant_fp32_out_same_bits_alone_and_batched():
    """In batch-invariant mode a decode row has the same bits alone and in a large batch.

    Guards the choice between the two ways an FP32 out is written (by the kernel for
    short calls, by a cast of the BF16 result for long ones): they round differently,
    so a choice by call size gives the row of one request different bits in a batch
    of 200 than alone.
    """
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func
    from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance

    mxfp8, _, kwargs = _paged_mxfp8_case(PS, (1,), [3 * PS - 5], False)
    kwargs.update(window_size=(-1, 0), num_splits=1)
    batch = 200
    rows, batched = _repeat_request(mxfp8, kwargs, batch)
    previous = batch_invariance.is_batch_invariant()
    batch_invariance.set_batch_invariant(True)
    try:
        alone = flash_attn_varlen_func(
            **mxfp8, **kwargs, out=torch.empty(1, 12, HD, device="cuda")
        )
        together = flash_attn_varlen_func(
            **rows, **batched, out=torch.empty(batch, 12, HD, device="cuda")
        )
    finally:
        batch_invariance.set_batch_invariant(previous)
    assert torch.equal(together, alone.expand(batch, -1, -1))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
