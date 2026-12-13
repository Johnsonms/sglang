"""Calls the FA4 wrapper sends to the frozen pre-beta43 forward (flash_attn/cute_legacy).

The rule (flash_attn/cute/UPSTREAM.md, "Frozen pre-sync copy"): MXFP8 block scales, and
relative-bias prefill / extend that the old sheared-bias kernel takes, run on the copy; other
relative-bias calls run on the synced forward as a score_mod. Each test asserts the route
taken, and the result against an FP32 reference.
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10),
    reason="Requires an SM90 or SM100-family GPU",
)
needs_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="MXFP8 block scales need an SM100-family GPU",
)

PAGE_SIZE, HEADS, KV_HEADS, HEAD_DIM = 128, 48, 8, 128


@pytest.fixture
def routes(monkeypatch):
    """Records "synced", or "legacy" plus what reached it: block scales, the bias as the
    sheared rel_bias or as a score_mod."""
    import sglang.kernels.ops.attention.flash_attention_v4 as wrapper
    import sglang.kernels.ops.attention.flash_attention_v4_legacy as legacy

    seen, synced, old = [], wrapper._flash_attn_varlen_func, legacy.flash_attn_varlen_func

    def synced_spy(*args, **kwargs):
        seen.append("synced")
        return synced(*args, **kwargs)

    def legacy_spy(*args, **kwargs):
        route = "legacy"
        if kwargs["sfq"] is not None:
            route += "+scales"
        if kwargs["rel_bias"] is not None:
            route += "+sheared"
        if kwargs["score_mod"] is not None:
            route += "+score_mod"
        seen.append(route)
        return old(*args, **kwargs)

    monkeypatch.setattr(wrapper, "_flash_attn_varlen_func", synced_spy)
    monkeypatch.setattr(legacy, "flash_attn_varlen_func", legacy_spy)
    return seen


def _inputs(q_lens, k_lens, rel_extent, seed=0):
    torch.manual_seed(seed)
    device, batch = "cuda", len(q_lens)
    pages = -(-max(k_lens) // PAGE_SIZE)
    total_q = sum(q_lens)
    q = (torch.randn(total_q, HEADS, HEAD_DIM, device=device) * 0.3).bfloat16()
    k = torch.randn(batch * pages, PAGE_SIZE, KV_HEADS, HEAD_DIM, device=device).bfloat16()
    v = torch.randn_like(k)
    page_table = torch.randperm(batch * pages, device=device, dtype=torch.int32)
    rel_bias = torch.randn(total_q, HEADS, rel_extent, device=device).bfloat16()
    return q, k, v, page_table.view(batch, pages), rel_bias


def _kwargs(q_lens, k_lens, page_table, num_splits=1):
    device = page_table.device
    return dict(
        cache_seqlens=torch.tensor(k_lens, device=device, dtype=torch.int32),
        page_table=page_table,
        cu_seqlens_q=torch.tensor((0,) + tuple(q_lens), device=device)
        .cumsum(0)
        .to(torch.int32),
        max_seqlen_q=max(q_lens),
        causal=True,
        softmax_scale=HEAD_DIM**-0.5,
        num_splits=num_splits,
    )


def _call(q, k, v, kwargs, rel_bias, window_left, pack_gqa=False, **extra):
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache

    # As the Inkling2 layers call it: FP32 output, LSE returned, pack_gqa pinned.
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    out, lse = flash_attn_with_kvcache(
        q, k, v,
        window_size=(window_left, 0) if window_left is not None else (-1, -1),
        pack_gqa=pack_gqa, return_softmax_lse=True, out=out, rel_bias=rel_bias,
        **kwargs, **extra,
    )
    return out.clone(), lse.clone()


# FP32 attention with rel_bias[q, h, q_pos - k_pos] added for 0 <= q_pos - k_pos < extent.
def _reference(q, k, v, kwargs, rel_bias, window_left):
    cu, page_table = kwargs["cu_seqlens_q"].tolist(), kwargs["page_table"]
    heads, kv_heads = q.shape[1], k.shape[2]
    extent = rel_bias.shape[-1]
    outs, lses = [], []
    for i, length in enumerate(kwargs["cache_seqlens"].tolist()):
        nq = cu[i + 1] - cu[i]
        ki = k[page_table[i].long()].float().flatten(0, 1)[:length]
        vi = v[page_table[i].long()].float().flatten(0, 1)[:length]
        ki = ki.repeat_interleave(heads // kv_heads, dim=1)
        vi = vi.repeat_interleave(heads // kv_heads, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q[cu[i] : cu[i + 1]].float(), ki)
        scores = scores * kwargs["softmax_scale"]
        rel = (torch.arange(nq, device=q.device)[:, None] + length - nq) - torch.arange(
            length, device=q.device
        )
        bias = rel_bias[cu[i] : cu[i + 1]].float().permute(1, 0, 2)
        gathered = bias.gather(2, rel.clamp(0, extent - 1).expand(heads, -1, -1))
        scores = scores + torch.where((rel >= 0) & (rel < extent), gathered, 0.0)
        scores = scores.masked_fill(rel < 0, -torch.inf)
        if window_left is not None:
            scores = scores.masked_fill(rel > window_left, -torch.inf)
        lses.append(torch.logsumexp(scores, -1))
        outs.append(torch.einsum("hqk,khd->qhd", torch.softmax(scores, -1), vi))
    return torch.cat(outs), torch.cat(lses, dim=1)


@pytest.mark.parametrize(
    "q_lens, k_lens, rel_extent, window_left",
    [
        ((2048, 700, 1500), (2048, 700, 1500), 1024, None),
        ((256, 77, 5), (4096, 3000, 1100), 1024, None),
        ((2048, 333), (2048, 333), 512, 511),
    ],
    ids=["prefill", "extend", "local"],
)
def test_rel_bias_prefill_runs_on_the_frozen_copy(
    routes, q_lens, k_lens, rel_extent, window_left
):
    q, k, v, page_table, rel_bias = _inputs(q_lens, k_lens, rel_extent)
    kwargs = _kwargs(q_lens, k_lens, page_table)
    out, lse = _call(q, k, v, kwargs, rel_bias, window_left)
    assert routes == ["legacy+sheared"]
    ref_out, ref_lse = _reference(q, k, v, kwargs, rel_bias, window_left)
    assert (out - ref_out).abs().max().item() < 2e-2
    assert (lse - ref_lse).abs().max().item() < 1e-2


@pytest.mark.parametrize(
    "rel_extent, pack_gqa",
    [(1000, False), (64, False), (1024, None), (1024, True)],
    ids=["extent1000", "extent64", "group6_pack_gqa_unset", "group6_pack_gqa"],
)
def test_rel_bias_the_old_kernel_does_not_take_stays_on_score_mod(
    routes, rel_extent, pack_gqa
):
    """The sheared kernel asserts an extent that is a multiple of 128 and, with packed
    GQA, a group (here 6) that divides 128: such calls stay on the synced score_mod."""
    q_lens, k_lens = (300, 40), (1200, 40)
    q, k, v, page_table, rel_bias = _inputs(q_lens, k_lens, rel_extent)
    kwargs = _kwargs(q_lens, k_lens, page_table)
    out, lse = _call(q, k, v, kwargs, rel_bias, None, pack_gqa=pack_gqa)
    assert routes == ["synced"]
    ref_out, ref_lse = _reference(q, k, v, kwargs, rel_bias, None)
    assert (out - ref_out).abs().max().item() < 2e-2
    assert (lse - ref_lse).abs().max().item() < 1e-2


@pytest.mark.parametrize(
    "length, rel_extent, window_left",
    [(3000, 1024, None), (3000, 512, 511)],
    ids=["global", "local"],
)
def test_prefill_on_the_copy_and_decode_on_the_synced_forward_agree(
    routes, length, rel_extent, window_left
):
    """The last token of one sequence, as the last row of an all-prefill call (frozen
    copy) and as a decode call after it (synced forward on SM100, the copy on SM90): both
    within the FP32 tolerance of the reference, and of each other."""
    q, k, v, page_table, rel_bias = _inputs((length,), (length,), rel_extent)
    prefill = _kwargs((length,), (length,), page_table)
    out, lse = _call(q, k, v, prefill, rel_bias, window_left)
    decode = _kwargs((1,), (length,), page_table)
    dec_out, dec_lse = _call(q[-1:], k, v, decode, rel_bias[-1:], window_left)
    sm90 = torch.cuda.get_device_capability()[0] == 9
    assert routes == ["legacy+sheared", "legacy+sheared" if sm90 else "synced"]

    ref_out, ref_lse = _reference(q, k, v, prefill, rel_bias, window_left)
    assert (out[-1] - ref_out[-1]).abs().max().item() < 2e-2
    assert (dec_out[0] - ref_out[-1]).abs().max().item() < 2e-2
    assert (dec_out[0] - out[-1]).abs().max().item() < 2e-2
    assert (dec_lse[:, 0] - lse[:, -1]).abs().max().item() < 1e-2


def test_rel_bias_prefill_open_split_count_does_not_depend_on_the_batch(routes):
    """Batch-invariant mode, split count left open: two query rows over 16k keys have the
    same bits alone and next to 63 other such sequences (the old forward's automatic
    count follows the batch)."""
    from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
        is_batch_invariant,
        set_batch_invariant,
    )

    keys, rows = 16384, 2
    q, k, v, page_table, rel_bias = _inputs((rows,) * 64, (keys,) * 64, 1024)

    def first_sequence(batch):
        kwargs = _kwargs((rows,) * batch, (keys,) * batch, page_table[:batch], num_splits=0)
        out, _ = _call(q[: rows * batch], k, v, kwargs, rel_bias[: rows * batch], None)
        return out[:rows]

    previous = is_batch_invariant()
    set_batch_invariant(True)
    try:
        results = {batch: first_sequence(batch) for batch in (1, 4, 64)}
    finally:
        set_batch_invariant(previous)
    assert routes == ["legacy+sheared"] * 3
    differing = [b for b, rows_out in results.items() if not torch.equal(rows_out, results[1])]
    assert not differing, f"rows differ from the single-sequence call at batch {differing}"


def _mxfp8_inputs(q_lens, k_lens, rel_extent):
    from sglang.kernels.ops.quantization.mxfp8_quant import to_mxfp8

    q, k, v, page_table, rel_bias = _inputs(q_lens, k_lens, rel_extent)
    e8m0 = torch.float8_e8m0fnu
    qm = to_mxfp8(q)
    km, vm = (to_mxfp8(x.flatten(0, 1)) for x in (k, v))

    def paged(x):
        return x.view(k.shape[0], PAGE_SIZE, KV_HEADS, -1)

    def dequantize(data, scales):
        scale = torch.exp2(scales.view(torch.uint8).float() - 127)
        return (
            data.view(torch.float8_e4m3fn).float() * scale.repeat_interleave(32, dim=-1)
        ).bfloat16()

    scaled = dict(
        q=qm.data, k=paged(km.data), v=paged(vm.data),
        sfq=qm.scale.view(e8m0), sfk=paged(km.scale).view(e8m0), sfv=paged(vm.scale).view(e8m0),
    )
    dequantized = (
        dequantize(qm.data, qm.scale),
        paged(dequantize(km.data, km.scale)),
        paged(dequantize(vm.data, vm.scale)),
    )
    return scaled, dequantized, page_table, rel_bias


@needs_sm100
@pytest.mark.parametrize(
    "q_lens, k_lens, rel_extent, route",
    [
        ((129, 8), (384, 200), 1024, "legacy+scales+score_mod"),
        ((129,), (384,), 1000, "legacy+scales+score_mod"),
        ((1, 1), (384, 200), 1024, "legacy+scales+sheared"),
    ],
    ids=["prefill", "prefill_extent1000", "decode"],
)
def test_block_scales_with_rel_bias_keep_the_scales(routes, q_lens, k_lens, rel_extent, route):
    """MXFP8 Q / K / V with rel_bias: the scales reach the frozen copy and the result
    matches the dequantized FP32 reference. Rows > 1 take the bias as a score_mod (the
    sheared stage does not fit beside the block scales); decode keeps main's sheared path."""
    scaled, (q, k, v), page_table, rel_bias = _mxfp8_inputs(q_lens, k_lens, rel_extent)
    kwargs = _kwargs(q_lens, k_lens, page_table)
    out, lse = _call(
        scaled["q"], scaled["k"], scaled["v"], kwargs, rel_bias, None,
        sfq=scaled["sfq"], sfk=scaled["sfk"], sfv=scaled["sfv"],
    )
    assert routes == [route]
    ref_out, ref_lse = _reference(q, k, v, kwargs, rel_bias, None)
    assert (out - ref_out).abs().max().item() < 3e-2
    assert (lse - ref_lse).abs().max().item() < 1e-2

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
