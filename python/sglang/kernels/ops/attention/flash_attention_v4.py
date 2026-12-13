from __future__ import annotations

from functools import cache, lru_cache
from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from sglang.kernels.kernel_api_logging import debug_kernel_api

try:
    from sglang.kernels.ops.attention.flash_attn.cute.interface import (
        BlockScales as _BlockScales,
    )
    from sglang.kernels.ops.attention.flash_attn.cute.interface import (
        TensorwiseScales as _TensorwiseScales,
    )
    from sglang.kernels.ops.attention.flash_attn.cute.interface import (
        _flash_attn_fwd as _flash_attn_varlen_func,
    )
except Exception as _e:  # pragma: no cover
    _flash_attn_varlen_func = None
    _flash_attn_import_error = _e
else:
    _flash_attn_import_error = None


def is_flash_attention_v4_available() -> bool:
    return _flash_attn_varlen_func is not None


@lru_cache(maxsize=None)
def _is_sm100_family(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10


def _interleave_block_scales(sf: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Per-token MXFP8 scales in the layout the block-scaled MMA reads.

    sf holds one UE8M0 scale per 32 head-dim elements of x, in x's own layout
    (batch, seqlen, heads, head_dim // 32). The kernel reads 512 scales per
    (batch, head, 128-token tile): token t of a tile and block j at byte
    16 * (t % 32) + 4 * (t // 32) + j. A buffer that is already in that layout
    (any other shape) is passed through.
    """
    batch, seqlen, heads, head_dim = x.shape
    blocks = head_dim // 32
    if sf.shape != (batch, seqlen, heads, blocks):
        return sf
    tiles = -(-seqlen // 128)
    sf = sf.contiguous().view(torch.uint8).permute(0, 2, 1, 3)
    # Padding tokens and blocks get scale 2^0.
    sf = F.pad(sf, (0, 4 - blocks, 0, tiles * 128 - seqlen), value=127)
    sf = sf.reshape(batch, heads, tiles, 4, 32, 4).permute(0, 1, 2, 4, 3, 5)
    return sf.contiguous().view(torch.float8_e8m0fnu)


def _mxfp8_block_scales(
    q, k, v, sfq, sfk, sfv, cu_seqlens_q, cu_seqlens_k, seqused_q, page_table, pack_gqa
):
    """BlockScales for MXFP8 Q / K (one UE8M0 scale per token per 32 head-dim elements)."""
    if sfq is None or sfk is None:
        raise ValueError("MXFP8 block scales need both sfq and sfk")
    if sfv is not None and page_table is None:
        # V is scaled per token along the head dimension; the kernel dequantizes it
        # while loading, which is implemented for the paged KV cache only.
        raise NotImplementedError(
            "MXFP8 V with per-token head-dim scales (sfv) needs a paged KV cache"
        )
    blocks = q.shape[-1] // 32
    dense = (
        page_table is None
        and cu_seqlens_q is None
        and cu_seqlens_k is None
        and seqused_q is None
        and q.dim() == 4
    )
    if dense and not pack_gqa:
        # TMA-loaded interleaved chunks.
        return _BlockScales(
            q=_interleave_block_scales(sfq, q), k=_interleave_block_scales(sfk, k)
        )
    # Varlen or packed Q, or a paged K: the kernel reads the per-token scales as stored.
    # The KV pools hand out K / V scales either per token, in the layout of the paged
    # K (a per-token buffer is viewed that way), or for 128-token pages as one
    # interleaved 512-byte chunk per page and head, (num_pages, heads, 32, 4, 4).
    def row_scales(sf, x, paged):
        # Already in the operand's layout (what the pools hand out): pass it through.
        # Anything else with the same scales, such as (tokens, 1, heads * blocks), is
        # viewed in that layout; the kernel entry checks the full shape.
        if (
            sf is None
            or (sf.dim() == x.dim() and sf.shape[-1] == blocks)
            or (paged and sf.dim() == 5)
        ):
            return sf
        return sf.reshape(*x.shape[:-1], blocks)

    paged = page_table is not None
    return _BlockScales(
        q=row_scales(sfq, q, False),
        k=row_scales(sfk, k, paged),
        rowwise=True,
        v_rowwise=row_scales(sfv, v, paged),
    )


# Work bound (Q tiles x KV rows per sequence) up to which the MXFP8 kernel writes an
# FP32 out itself.
_MXFP8_FP32_OUT_DIRECT_MAX_WORK = 1 << 16


def _mxfp8_fp32_out_direct(
    q: torch.Tensor, k: torch.Tensor, page_table: Optional[torch.Tensor]
) -> bool:
    """Whether the MXFP8 kernel should write the caller's FP32 out itself.

    Writing FP32 directly saves the cast kernel (about 15 us per call on B200) and the
    BF16 rounding, but its FP32 O staging takes the SMEM of one KV stage, which slows
    long calls (2 to 15 % on B200 at a work bound of 1M). Short calls write directly,
    long ones keep the BF16 kernel and the cast. The bound uses host-visible sizes
    only: Q tiles (at least one per sequence) times the KV capacity of a sequence.

    Batch-invariant mode never writes directly: a row must get the same bits in a
    short call and in a long one, and the two paths round differently.
    """
    from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance

    if batch_invariance.is_batch_invariant():
        return False
    if page_table is not None:
        batch, kv_rows = page_table.shape[0], page_table.shape[1] * k.shape[1]
    elif k.dim() == 4:
        batch, kv_rows = k.shape[0], k.shape[1]
    else:
        batch, kv_rows = 1, k.shape[0]
    q_rows = q.shape[0] if q.dim() == 3 else q.shape[0] * q.shape[1]
    return max(batch, q_rows // 128) * kv_rows <= _MXFP8_FP32_OUT_DIRECT_MAX_WORK


def _skip_split_metadata(
    q: torch.Tensor,
    qv: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    num_splits: int,
) -> bool:
    """Whether a split-KV decode call should run without per-sequence split metadata.

    With more than one split the upstream standard SM100 forward first launches a
    prepare-scheduler kernel that writes a split count per sequence. For one query
    row per sequence that launch costs more than it saves (about 1.7 us of a 13 us
    call at batch 1 on B200; batch 32 runs one split and is unaffected). Upstream's
    disable_scheduler_metadata skips it: every sequence then uses the same split
    count, so results can differ from the default by rounding when lengths differ.

    The switch also rules out the SwapAB decode kernel, which is faster than either
    form, so it is passed only where SwapAB cannot run anyway: Q is not FP16 / BF16
    (an FP8 KV cache), or FLASH_ATTENTION_SM100_BACKEND=standard. Batch-invariant
    mode, MLA (qv), prefill and single-split calls are left as they are.
    """
    if qv is not None or max_seqlen_q != 1 or num_splits == 1:
        return False
    if not _is_sm100_family(q.device):
        return False
    from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance, utils

    if batch_invariance.is_batch_invariant():
        return False
    return (
        q.dtype not in (torch.float16, torch.bfloat16)
        or utils._get_sm100_backend_override() is False
    )


@cache
def _rel_bias_score_mod(rel_extent: int, dense: bool) -> Callable:
    """score_mod that adds rel_bias[q, head, q_pos - k_pos] for 0 <= q_pos - k_pos < rel_extent.

    Stand-in for the sheared-bias kernel path. rel_bias is (total_q, heads,
    rel_extent) with cu_seqlens_q, or (batch, seqlen_q, heads, rel_extent) when dense.
    """
    import cutlass.cute as cute
    from cutlass.cute import Float32

    @cute.jit
    def _add_bias(scores, bias, rel_dist_0, rel_idx):
        bias = Float32(bias) if rel_dist_0 == rel_idx else Float32(0.0)
        return scores + bias

    @cute.jit
    def _rel_index(q_idx, kv_idx, seqlen_info):
        rel_dist = (q_idx + (seqlen_info.seqlen_k - seqlen_info.seqlen_q)) - kv_idx
        rel_dist_0 = rel_dist[0]
        rel_idx = rel_dist_0 if rel_dist_0 >= 0 else 0
        rel_idx = rel_idx if rel_idx < rel_extent else (rel_extent - 1)
        return rel_dist_0, rel_idx

    @cute.jit
    def score_mod_rel_bias_varlen(
        scores, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors
    ):
        rel_dist_0, rel_idx = _rel_index(q_idx, kv_idx, seqlen_info)
        global_q_idx = seqlen_info.offset_q + q_idx
        bias = aux_tensors[0][global_q_idx[0], h_idx[0], rel_idx]
        return _add_bias(scores, bias, rel_dist_0, rel_idx)

    @cute.jit
    def score_mod_rel_bias_dense(
        scores, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors
    ):
        rel_dist_0, rel_idx = _rel_index(q_idx, kv_idx, seqlen_info)
        bias = aux_tensors[0][b_idx[0], q_idx[0], h_idx[0], rel_idx]
        return _add_bias(scores, bias, rel_dist_0, rel_idx)

    return score_mod_rel_bias_dense if dense else score_mod_rel_bias_varlen


@lru_cache(maxsize=1)
def _get_gqa_512_jit_cache():
    from sglang.kernels.ops.attention.flash_attn.cute.interface import _get_jit_cache

    return _get_jit_cache("fwd_gqa_512")


def flash_attn_gqa_512(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: float = 1.0,
    lse: Optional[torch.Tensor] = None,
    pack_gqa: bool = True,
    causal: bool = False,
) -> torch.Tensor:
    """GQA with 512-dimensional keys and separate values."""
    import cutlass.cute as cute

    from sglang.kernels.ops.attention.flash_attn.cute.cute_dsl_utils import (
        to_cute_tensor,
    )
    from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_mla_sm100 import (
        FlashAttentionMLAForwardSm100,
    )

    if cu_seqlens_q is not None:
        cu_seqlens_q = cu_seqlens_q.to(dtype=torch.int32)
    args = (
        q,
        k,
        v,
        out,
        lse,
        softmax_scale,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_k,
        page_table,
    )
    use_cpasync = page_table is not None and k.shape[1] != 128
    key = (
        pack_gqa,
        causal,
        q.device,
        q.shape[-2] // k.shape[-2],
        k.shape[-2],
        q.shape[-1],
        v.shape[-1],
        use_cpasync,
        tuple(
            (t.ndim, t.dtype, tuple(s if s in (0, 1) else 2 for s in t.stride()))
            if isinstance(t, torch.Tensor)
            else t
            for t in args
        ),
    )
    cache = _get_gqa_512_jit_cache()
    if key not in cache:
        compile_args = [
            to_cute_tensor(
                t,
                assumed_align=4
                if t.dtype in (torch.int32, torch.int64, torch.float32)
                else 16,
            )
            if isinstance(t, torch.Tensor)
            else t
            for t in args
        ]
        kernel = FlashAttentionMLAForwardSm100(
            is_causal=causal,
            use_cpasync_load_KV=use_cpasync,
            is_topk_gather=False,
            pack_gqa=pack_gqa,
            qhead_per_kvhead=q.shape[-2] // k.shape[-2],
            nheads_kv=k.shape[-2],
            has_cu_seqlens_q=cu_seqlens_q is not None,
            has_qk=False,
        )
        cache[key] = cute.compile(
            kernel.forward_gqa,
            *compile_args,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    cache[key](*args)
    return out


def _maybe_contiguous(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _pad_mla_q_heads(q, qv, v, pack_gqa):
    if qv is None or pack_gqa is False:
        return q, qv, None

    num_heads = qv.shape[-2]
    num_kv_heads = v.shape[-2]
    qhead_per_kvhead = num_heads // num_kv_heads
    if 128 % qhead_per_kvhead == 0 or qhead_per_kvhead % 128 == 0:
        return q, qv, None

    qhead_per_kvhead_padded = 1 << (qhead_per_kvhead - 1).bit_length()

    def pad(x):
        if x is None:
            return None
        prefix = x.shape[:-2]
        x = x.reshape(*prefix, num_kv_heads, qhead_per_kvhead, x.shape[-1])
        x = F.pad(x, (0, 0, 0, qhead_per_kvhead_padded - qhead_per_kvhead))
        return x.reshape(*prefix, num_kv_heads * qhead_per_kvhead_padded, x.shape[-1])

    # Pad each KV group to a valid ratio so MLA stays on the packed kernel.
    return (
        pad(q),
        pad(qv),
        (
            num_kv_heads,
            qhead_per_kvhead,
            qhead_per_kvhead_padded,
        ),
    )


def _unpad_mla_result(result, head_padding):
    if head_padding is None:
        return result

    num_kv_heads, qhead_per_kvhead, qhead_per_kvhead_padded = head_padding
    out, lse = result
    prefix = out.shape[:-2]
    out = out.reshape(*prefix, num_kv_heads, qhead_per_kvhead_padded, out.shape[-1])[
        ..., :qhead_per_kvhead, :
    ]
    out = out.reshape(
        *prefix, num_kv_heads * qhead_per_kvhead, out.shape[-1]
    ).contiguous()
    if lse is not None:
        prefix = lse.shape[:-1]
        lse = lse.reshape(*prefix, num_kv_heads, qhead_per_kvhead_padded)[
            ..., :qhead_per_kvhead
        ]
        lse = lse.reshape(*prefix, num_kv_heads * qhead_per_kvhead).contiguous()
    return out, lse


@debug_kernel_api
def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    qv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: Optional[float] = None,
    window_size: Tuple[Optional[int], Optional[int]] = (-1, -1),
    learnable_sink: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    score_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    q_descale: Optional[
        torch.Tensor
    ] = None,  # legacy per-tensor FP8 descale scalar (fp8_e4m3/e5m2 KV)
    k_descale: Optional[torch.Tensor] = None,  # legacy per-tensor FP8 descale scalar
    v_descale: Optional[torch.Tensor] = None,  # legacy per-tensor FP8 descale scalar
    sfq: Optional[
        torch.Tensor
    ] = None,  # MXFP8 UE8M0 per-32-elem block scales (block-scaled QK^T)
    sfk: Optional[
        torch.Tensor
    ] = None,  # MXFP8 UE8M0 per-32-elem block scales (block-scaled QK^T)
    sfv: Optional[
        torch.Tensor
    ] = None,  # MXFP8 UE8M0 per-32-elem block scales (in-kernel V dequant)
    rel_bias: Optional[torch.Tensor] = None,
    rel_bias_prep_cache: Optional[dict] = None,
    return_softmax_lse: bool = False,
    mask_mod: Optional[Callable] = None,
    out: Optional[torch.Tensor] = None,
    rel_bias_presheared: bool = False,
    **_: object,
):
    if _flash_attn_varlen_func is None:  # pragma: no cover
        raise ImportError(
            "The vendored FlashAttention-4 CuTe kernels failed to import; check "
            "that nvidia-cutlass-dsl and its CUDA dependencies are installed."
        ) from _flash_attn_import_error

    # TRIAL (fa4-v4.0.0.beta43 sync): features of the old vendored copy that the
    # upstream kernels do not have and that are not re-attached yet.
    if rel_bias is not None:
        # The sheared-bias kernel path (bias staged in shared memory) is not
        # re-attached to the upstream forward kernels. Apply the same bias through
        # upstream's score_mod / aux_tensors hook instead: same result up to
        # rounding, without the sheared path's speed.
        if rel_bias_presheared or score_mod is not None or aux_tensors:
            raise NotImplementedError(
                "FA4 beta43 sync trial: pre-sheared relative bias, or rel_bias "
                "combined with score_mod / aux_tensors, is not re-attached."
            )
        score_mod = _rel_bias_score_mod(rel_bias.shape[-1], rel_bias.dim() == 4)
        aux_tensors = [rel_bias]
    block_scales = None
    if sfq is not None or sfk is not None or sfv is not None:
        block_scales = _mxfp8_block_scales(
            q,
            k,
            v,
            _maybe_contiguous(sfq),
            _maybe_contiguous(sfk),
            _maybe_contiguous(sfv),
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            page_table,
            pack_gqa,
        )
    if out is not None and out.stride(-1) != 1:
        raise ValueError("out must have stride 1 in the last dimension")

    q, k, v, qv = [_maybe_contiguous(t) for t in (q, k, v, qv)]
    q, qv, mla_head_padding = _pad_mla_q_heads(q, qv, v, pack_gqa)
    if qv is not None and num_splits < 1:
        # FA4 MLA does not implement split-KV; auto mode must use one split.
        num_splits = 1
    cu_seqlens_q, cu_seqlens_k = [
        _maybe_contiguous(t) for t in (cu_seqlens_q, cu_seqlens_k)
    ]
    seqused_q, seqused_k = [_maybe_contiguous(t) for t in (seqused_q, seqused_k)]
    page_table = _maybe_contiguous(page_table)

    if learnable_sink is None and sinks is not None:
        learnable_sink = sinks

    if window_size == (-1, -1):
        window_size = (None, None)

    # Upstream takes the per-(batch, kv_head) FP8 descales as one typed argument.
    scales = block_scales
    if q_descale is not None or k_descale is not None or v_descale is not None:
        if block_scales is not None:
            raise ValueError("MXFP8 block scales exclude per-tensor FP8 descales")
        scales = _TensorwiseScales(q=q_descale, k=k_descale, v=v_descale)
    # The kernel writes into out, except where it pads MLA heads: its output
    # then has more heads than out, and the result is a new tensor.
    out_kwargs = {"out": out} if out is not None and mla_head_padding is None else {}
    # TRIAL (fa4-v4.0.0.beta43 sync): the old vendored kernels could write an FP32
    # out for 16-bit inputs. Upstream requires out to have the input dtype, so the
    # kernel writes its own 16-bit output here and it is cast into out afterwards
    # (the FP32 precision of the old path is lost).
    cast_out = None
    # MXFP8 Q / K produce BF16 output, or write an FP32 out directly.
    kernel_out_dtype = torch.bfloat16 if block_scales is not None else v.dtype
    if (
        out_kwargs
        and out.dtype != kernel_out_dtype
        and not (
            block_scales is not None
            and out.dtype == torch.float32
            and _mxfp8_fp32_out_direct(q, k, page_table)
        )
    ):
        cast_out, out_kwargs = out, {}
    # The upstream public flash_attn_varlen_func has no out= (upstream PR 3224 is
    # open) and wraps the call in an autograd Function. SGLang is forward-only, so
    # call the forward directly.
    result = _flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        qv=qv,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_table=page_table,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=softcap,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        learnable_sink=learnable_sink,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        mask_mod=mask_mod,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
        return_lse=return_softmax_lse,
        scales=scales,
        disable_scheduler_metadata=_skip_split_metadata(
            q, qv, max_seqlen_q, num_splits
        ),
        **out_kwargs,
    )
    # _flash_attn_fwd returns (out, lse, p, row_max, o_lo).
    result = _unpad_mla_result(result[:2], mla_head_padding)
    if cast_out is not None:
        cast_out.copy_(result[0])
        result = (cast_out, result[1])

    if return_softmax_lse:
        return result
    if isinstance(result, tuple):
        return result[0]
    return result


@debug_kernel_api
def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    qv: Optional[torch.Tensor] = None,
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[Union[int, torch.Tensor]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    rotary_seqlens: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    attention_chunk: Optional[int] = None,
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    scheduler_metadata=None,
    num_splits: int = 0,
    pack_gqa: Optional[bool] = None,
    sm_margin: int = 0,
    sinks: Optional[torch.Tensor] = None,
    score_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    sfq: Optional[torch.Tensor] = None,
    sfk: Optional[torch.Tensor] = None,
    sfv: Optional[torch.Tensor] = None,
    rel_bias: Optional[torch.Tensor] = None,
    rel_bias_prep_cache: Optional[dict] = None,
    return_softmax_lse: bool = False,
    mask_mod: Optional[Callable] = None,
    out: Optional[torch.Tensor] = None,
    rel_bias_presheared: bool = False,
    **_: object,
):
    if k is not None or v is not None:
        raise NotImplementedError("FA4 does not support updating KV cache in-place.")
    if rotary_cos is not None or rotary_sin is not None or rotary_seqlens is not None:
        raise NotImplementedError("FA4 path does not support rotary embedding.")
    if cache_batch_idx is not None or cache_leftpad is not None:
        raise NotImplementedError(
            "FA4 path does not support non-consecutive batch indices or left padding."
        )
    if isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (k_cache.shape[0],), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )

    result = flash_attn_varlen_func(
        q=q,
        k=k_cache,
        v=v_cache,
        qv=qv,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=cache_seqlens,
        max_seqlen_q=max_seqlen_q,
        page_table=page_table,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=softcap if softcap != 0.0 else None,
        window_size=window_size,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        learnable_sink=sinks,
        mask_mod=mask_mod,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        sfq=sfq,
        sfk=sfk,
        sfv=sfv,
        rel_bias=rel_bias,
        rel_bias_presheared=rel_bias_presheared,
        rel_bias_prep_cache=rel_bias_prep_cache,
        return_softmax_lse=True,
        out=out,
    )

    if return_softmax_lse:
        return result
    if isinstance(result, tuple):
        return result[0]
    return result


@cache
def make_image_mask_mod(window_left: int = -1):
    """Causal text plus same-image bidirectionality, with a left-window bound.

    aux_tensors are packed query image ranges (inclusive, -1 for text) and
    cu_seqlens_q. Ranges use absolute positions in each request's KV sequence.
    Cache the callback so its identity remains stable across forward passes.
    """
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32

    from sglang.kernels.ops.attention.flash_attn.cute.utils import (
        scalar_to_ssa,
        ssa_to_scalar,
    )

    @cute.jit
    def image_mask(batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        ranges, cu_q = aux_tensors
        # Partial tiles can call the mask on padded query rows. Clamp the load;
        # the kernel separately masks those rows out of the output.
        local_q = cutlass.min(ssa_to_scalar(q_idx), seqlen_info.seqlen_q - 1)
        row = cutlass.max(cu_q[batch_idx[0]] + local_q, Int32(0))
        begin = scalar_to_ssa(ranges[row, 0], Int32)
        end = scalar_to_ssa(ranges[row, 1], Int32)
        absolute_q = q_idx + scalar_to_ssa(
            seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32
        )
        keep = (kv_idx <= absolute_q) | ((kv_idx >= begin) & (kv_idx <= end))
        if cutlass.const_expr(window_left >= 0):
            keep = keep & (kv_idx >= absolute_q - window_left)
        return keep

    image_mask.__vec_size__ = 1
    return image_mask
