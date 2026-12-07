"""Host side of the 1-CTA absorbed-MLA forward with split-KV (SM100/SM110).

Inference only: 16-bit Q/K/V, dense or paged KV, no descales, softcap, window or sink.
The routing and split heuristic follow upstream flash-attention cee70605
(flash_attn/cute/config.py: mla_1cta_route, can_use_mla_kb64, select_mla_tiles,
select_mla_fwd_config); the launch follows its interface.py _flash_attn_fwd (qv branch).
"""

from functools import lru_cache
from typing import NamedTuple, Optional

import cutlass.cute as cute
import torch

from sglang.kernels.ops.attention.flash_attn.cute.upstream.cute_dsl_utils import (
    to_cute_tensor,
)

MLA_KB64_TILE_MN = (64, 64)
_MAX_SPLITS = 128
# kb64 split sizing per sequence (in-kernel, see BlockInfo.split_floor): a sequence of n 64-key
# blocks takes at least min(8, ceil(n / 32)) blocks per split, i.e. about 32 splits up to 16k
# keys and 512 keys per split beyond. Measured on B200 decode (bs1, 16 heads, 512 to 64k keys).
MLA_KB64_SPLIT_FLOOR = (32, 8)


class Mla1CtaConfig(NamedTuple):
    kb64: bool  # 64-key-block mainloop (else the 128-key mainloop)
    tile_n: int
    num_splits: int
    use_clc_scheduler: bool
    # kb64 + split-KV: per-sequence split sizing in the kernel (BlockInfo.split_floor)
    split_floor: Optional[tuple] = None


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@lru_cache(maxsize=None)
def get_num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _kb64_blocks_per_split(num_n_blocks: int) -> int:
    target, max_blocks = MLA_KB64_SPLIT_FLOOR
    return max(1, min(max_blocks, _ceil_div(num_n_blocks, target)))


def _num_splits_heuristic(total_mblocks, num_sms, num_n_blocks, max_splits) -> int:
    if num_n_blocks <= 4 or total_mblocks == 0:
        return 1
    return max(1, min(num_sms // total_mblocks, max_splits, num_n_blocks))


@lru_cache(maxsize=1024)
def select_mla_1cta_config(
    *,
    num_sms: int,
    batch_size: int,
    total_q: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads_kv: int,
    nheads_per_kv: int,
    num_splits: int,
) -> Optional[Mla1CtaConfig]:
    """Return the 1-CTA config for a dense MLA call, or None to keep the 2-CTA kernel.

    num_splits < 1 asks for the split heuristic; num_splits > 1 is an explicit split count.
    """
    if not 0 < nheads_per_kv <= 128:
        return None
    auto_split = num_splits < 1
    # 2CTA pads a non-power-of-two MQA head count to 64+ rows; 1CTA packs any ratio.
    pads_dense = num_heads_kv == 1 and nheads_per_kv & (nheads_per_kv - 1) != 0
    ctas_2cta = 2 * num_heads_kv * batch_size

    def route_unsplit() -> bool:
        if pads_dense and nheads_per_kv <= 32:
            return True
        if max_seqlen_q * nheads_per_kv > 64:
            return False
        return ctas_2cta > num_sms

    kb64 = nheads_per_kv == 64 or (num_heads_kv == 1 and max_seqlen_q == 1)
    kb64 = kb64 and nheads_per_kv <= 64
    # Decode with auto splits: the kb64 kernel sizes each sequence's splits from its own length.
    split_floor = MLA_KB64_SPLIT_FLOOR if kb64 and auto_split and max_seqlen_q == 1 else None
    if kb64:
        tile_m, tile_n = MLA_KB64_TILE_MN
        q_stage, rows_per_token = 1, tile_m
    else:
        tile_m, tile_n = 128, 128
        rows_per_token = nheads_per_kv
        q_stage = 2 if max_seqlen_q * rows_per_token > tile_m else 1
    if not auto_split:
        splits = num_splits
    else:
        num_n_blocks = _ceil_div(max_seqlen_k, tile_n)
        m_rows = q_stage * tile_m
        partial_tiles = 0 if rows_per_token % m_rows == 0 else batch_size - 1
        num_tiles = num_heads_kv * min(
            batch_size * _ceil_div(max_seqlen_q * rows_per_token, m_rows),
            _ceil_div(total_q * rows_per_token, m_rows) + partial_tiles,
        )
        if split_floor is not None:
            # Upstream caps kb64 at num_n_blocks // 4 splits. With split_floor the cap is the
            # kernel's per-sequence rule applied to max_seqlen_k, so a live length (eager) and
            # a capacity bound (CUDA graphs) give a sequence of a given length the same splits.
            max_splits = _ceil_div(num_n_blocks, _kb64_blocks_per_split(num_n_blocks))
        else:
            max_splits = max(1, num_n_blocks // (4 if kb64 else 1))
        max_splits = min(_MAX_SPLITS, max_splits)
        splits = _num_splits_heuristic(num_tiles, num_sms, num_n_blocks, max_splits)
        # Too few splits for 1CTA to beat 2CTA: 2 on kb64 and 5 on the 128-key mainloop, as
        # upstream. (A head-aware kb64 minimum was needed only while decode ran the varlen
        # combine; see flash_attn_mla_1cta_fwd.)
        min_splits = 2 if kb64 else 5
        if splits < min_splits and not route_unsplit():
            return None
    return Mla1CtaConfig(
        kb64=kb64,
        tile_n=tile_n,
        num_splits=splits,
        # Dense 128-key mainloop runs without CLC; kb64 uses it on prefill only.
        use_clc_scheduler=kb64 and max_seqlen_q > 1,
        split_floor=split_floor if splits > 1 else None,
    )


@lru_cache(maxsize=1)
def _jit_cache():
    # One cache object per process, like interface.py's compile caches. A fresh
    # _get_jit_cache() per call starts with an empty in-memory dict, so every call
    # reloaded the compiled kernel from the persistent cache (about 3 ms of host time
    # per call, eager extend and decode) or, without one, recompiled it.
    from sglang.kernels.ops.attention.flash_attn.cute.interface import _get_jit_cache

    return _get_jit_cache("fwd_mla_1cta")


def _layout_key(t: Optional[torch.Tensor]):
    if t is None:
        return None
    # Which modes are unit-stride or broadcast: the compiled layouts depend on these.
    return (t.ndim, t.dtype, tuple(s if s in (0, 1) else 2 for s in t.stride()))


def flash_attn_mla_1cta_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: torch.Tensor,
    config: Mla1CtaConfig,
    *,
    softmax_scale: float,
    causal: bool,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    max_seqlen_q: Optional[int] = None,
):
    """Absorbed MLA forward on the 1-CTA kernel, then the split-KV combine.

    q: rope part (..., h, 64); qv: latent part (..., h, 512); k: rope cache
    (..., h_k, 64); v: latent cache (..., h_k, 512); paged caches are
    (num_pages, page_size, h_k, d). Returns (out, lse or None).
    """
    if (
        cu_seqlens_q is not None
        and seqused_q is None
        and max_seqlen_q == 1
        and q.shape[0] == cu_seqlens_q.shape[0] - 1
    ):
        # Varlen decode with one token per sequence (at most one each, and as many tokens as
        # sequences) is the batched layout with seqlen 1. Run it batched: the varlen combine
        # launches a grid over total_q for every sequence (O(batch^2) CTAs, 20 us at batch
        # 64 on B200), the batched one over each sequence's own rows (3.4 us).
        out_b, lse_b = flash_attn_mla_1cta_fwd(
            q.unsqueeze(1),
            k,
            v,
            qv.unsqueeze(1),
            config,
            softmax_scale=softmax_scale,
            causal=causal,
            seqused_k=seqused_k,
            cu_seqlens_k=cu_seqlens_k,
            page_table=page_table,
            out=out.unsqueeze(1) if out is not None else None,
            return_lse=return_lse,
        )
        return out_b.squeeze(1), lse_b.squeeze(1) if lse_b is not None else None
    from sglang.kernels.ops.attention.flash_attn.cute.interface import (
        _flash_attn_fwd_combine,
    )
    from sglang.kernels.ops.attention.flash_attn.cute.upstream.flash_fwd_mla_1cta_kb64_sm100 import (
        FlashAttentionMLAForward1CtaKb64Sm100,
    )
    from sglang.kernels.ops.attention.flash_attn.cute.upstream.flash_fwd_mla_1cta_sm100 import (
        FlashAttentionMLAForward1CtaSm100,
    )

    num_head, head_dim = q.shape[-2:]
    head_dim_v = qv.shape[-1]
    num_head_kv = v.shape[-2]
    device = q.device
    if cu_seqlens_q is None:
        batch_size, seqlen_q = q.shape[:2]
        q_batch_seqlen_shape = (batch_size, seqlen_q)
        lse_shape = (batch_size, seqlen_q, num_head)
    else:
        batch_size = cu_seqlens_q.shape[0] - 1
        total_q = q.shape[0]
        q_batch_seqlen_shape = (total_q,)
        lse_shape = (total_q, num_head)
    page_size = v.shape[1] if page_table is not None else None
    num_splits = config.num_splits
    is_split_kv = num_splits > 1

    if out is None:
        out = torch.empty(*q_batch_seqlen_shape, num_head, head_dim_v, dtype=q.dtype, device=device)
    lse = torch.empty(lse_shape, dtype=torch.float32, device=device) if return_lse else None
    if is_split_kv:
        out_partial = torch.empty(
            num_splits,
            *q_batch_seqlen_shape,
            num_head,
            head_dim_v,
            dtype=torch.float32,
            device=device,
        )
        # Combine reads the LSE partials seqlen-contiguous; the kernel takes (..., s, h).
        lse_partial_shape = (
            (batch_size, num_head, q.shape[1]) if cu_seqlens_q is None else (num_head, q.shape[0])
        )
        lse_partial = torch.empty(
            num_splits, *lse_partial_shape, dtype=torch.float32, device=device
        )
        lse_partial_kernel = lse_partial.transpose(-1, -2)
        o_kernel, lse_kernel = out_partial, lse_partial_kernel
    else:
        o_kernel, lse_kernel = out, lse

    paged_kv_tma = (
        None
        if page_table is None
        else (page_size % 64 == 0 if config.kb64 else page_size == config.tile_n)
    )
    rescale_threshold = 8.0
    # TMA pages: the load warp bounds the V loads of a sequence's last, partially used page by a
    # per-CTA copy of the V descriptor, so the rows past seqused_k (stale, possibly NaN) arrive
    # zero-filled. A tile holds at least one token's rows of one KV head, so ceil(heads per KV
    # head / 64) tiles per token bound the grid. With varlen Q (cu_seqlens_q / seqused_q) the
    # varlen scheduler also pads every batch entry by up to one tile, empty entries included
    # (grid_x <= rows // T + c * batch per scheduled head, c <= 2). Persistent (CLC) grids are
    # at most 2 x num_sms.
    tensormap_workspace = None
    if paged_kv_tma:
        n_q_tokens = q.shape[0] if cu_seqlens_q is not None else q.shape[0] * q.shape[1]
        qhead_per_kvhead = num_head // num_head_kv
        tiles_per_token = (qhead_per_kvhead + 63) // 64
        n_batch_pad = (
            2 * (cu_seqlens_q.shape[0] - 1) + 1
            if cu_seqlens_q is not None
            else 2 * q.shape[0] + 1
            if seqused_q is not None
            else 0
        )
        heads_sched = num_head_kv if qhead_per_kvhead > 1 else num_head
        n_tiles = (
            n_q_tokens * num_head_kv * tiles_per_token + n_batch_pad * heads_sched
        ) * num_splits
        n_ctas = max(2 * n_tiles, 2 * get_num_sms(device.index)) + 8
        tensormap_workspace = torch.empty((n_ctas, 16), dtype=torch.int64, device=device)
    compile_key = (
        # The kernel specializes on split-KV on or off, not on the split count: keying on
        # the count would JIT-compile again for every new batch shape.
        config._replace(num_splits=min(num_splits, 2)),
        q.dtype,
        head_dim,
        head_dim_v,
        num_head // num_head_kv,
        num_head_kv,
        causal,
        paged_kv_tma,
        page_size if not config.kb64 and page_table is not None else None,
        tuple(
            _layout_key(t)
            for t in (
                q,
                qv,
                k,
                v,
                o_kernel,
                lse_kernel,
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_q,
                seqused_k,
                page_table,
            )
        ),
        device.index,
    )
    cache = _jit_cache()
    if compile_key not in cache:
        qhead_per_kvhead = num_head // num_head_kv
        common = dict(
            is_causal=causal,
            qhead_per_kvhead=qhead_per_kvhead,
            nheads_kv=num_head_kv,
            hdim=head_dim,
            hdimv=head_dim_v,
            use_clc_scheduler=config.use_clc_scheduler,
            has_qk=True,
            has_seqused_q=seqused_q is not None,
            has_cu_seqlens_q=cu_seqlens_q is not None,
            topk_length=0,
            rescale_threshold=rescale_threshold,
            is_topk_gather=False,
            is_split_kv=is_split_kv,
        )
        if config.kb64:
            fa_fwd = FlashAttentionMLAForward1CtaKb64Sm100(
                **common, paged_kv_tma=paged_kv_tma, split_floor=config.split_floor
            )
        else:
            fa_fwd = FlashAttentionMLAForward1CtaSm100(
                **common,
                pack_gqa=qhead_per_kvhead > 1,
                page_size=page_size,
                is_fp8=False,
                s_ahead=False,
            )
        meta = [
            to_cute_tensor(t, assumed_align=4, leading_dim=0) if t is not None else None
            for t in (cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k)
        ]
        page_table_tensor = (
            to_cute_tensor(page_table, assumed_align=4, leading_dim=1)
            if page_table is not None
            else None
        )
        o_align = 32 if head_dim_v == 512 else 16
        if is_split_kv:
            lse_tensor = to_cute_tensor(
                lse_kernel, assumed_align=4, leading_dim=lse_kernel.ndim - 2
            )
        else:
            lse_tensor = to_cute_tensor(lse_kernel, assumed_align=4)
        ptxas = fa_fwd.ptxas_options
        options = "--enable-tvm-ffi" + (f" --ptxas-options '{ptxas}'" if ptxas else "")
        cache[compile_key] = cute.compile(
            fa_fwd,
            to_cute_tensor(q),
            to_cute_tensor(qv),
            to_cute_tensor(k),
            to_cute_tensor(v),
            to_cute_tensor(o_kernel, assumed_align=o_align),
            lse_tensor,
            softmax_scale,
            None,  # mP
            None,  # mRowMax
            *meta,
            None,  # mIndexTopk
            page_table_tensor,
            None,  # descale_tensors
            None,  # window_size_left
            None,  # window_size_right
            learnable_sink=None,
            mOlo=None,
            tensormap_workspace=(
                to_cute_tensor(tensormap_workspace, assumed_align=128, leading_dim=1)
                if tensormap_workspace is not None
                else None
            ),
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=options,
        )
    cache[compile_key](
        q,
        qv,
        k,
        v,
        o_kernel,
        lse_kernel,
        softmax_scale,
        None,
        None,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        None,
        page_table,
        None,
        None,
        None,
        None,
        None,
        tensormap_workspace,
    )
    if is_split_kv:
        lse_combine = None
        if lse is not None:
            # Combine writes a seqlen-contiguous LSE; stage it and copy back.
            lse_combine = torch.empty(
                lse.transpose(-1, -2).shape, dtype=lse.dtype, device=device
            ).transpose(-1, -2)
        _flash_attn_fwd_combine(
            out_partial,
            lse_partial.transpose(-1, -2),
            out,
            lse_combine,
            cu_seqlens_q,
            seqused_q,
        )
        if lse is not None:
            lse.copy_(lse_combine)
    return out, lse
