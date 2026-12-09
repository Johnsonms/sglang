"""Per-call routing of the fa4 wrappers to the released flash-attn-4 package.

With SGLANG_FA4_IMPL=upstream, a call runs on ``flash_attn.cute`` (the installed
flash-attn-4 package) when it uses only features that package supports, and on
the vendored copy otherwise. The default, "vendored", never imports the package.
"""

from __future__ import annotations

import logging
from collections import Counter
from functools import cache
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

IMPL_VENDORED = "vendored"
IMPL_UPSTREAM = "upstream"

# (impl, reason) -> number of wrapper calls; CUDA-graph replays are not counted.
_route_counts: Counter = Counter()


@cache
def _requested_impl() -> str:
    impl = envs.SGLANG_FA4_IMPL.get()
    if impl not in (IMPL_VENDORED, IMPL_UPSTREAM):
        raise ValueError(
            f"SGLANG_FA4_IMPL must be {IMPL_VENDORED!r} or {IMPL_UPSTREAM!r}, got {impl!r}"
        )
    return impl


@cache
def _upstream_module():
    """flash_attn.cute.interface from the installed package, or None if absent."""
    try:
        from flash_attn.cute import interface
    except ImportError as e:
        logger.warning(
            "SGLANG_FA4_IMPL=upstream but flash_attn.cute does not import (%s); "
            "every fa4 call stays on the vendored kernels.",
            e,
        )
        return None
    logger.info("FA4 upstream package: %s", _upstream_version())
    return interface


@cache
def _upstream_version() -> str:
    import importlib.metadata

    try:
        return importlib.metadata.version("flash-attn-4")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


@cache
def _device_arch(device_index: int) -> int:
    major, minor = torch.cuda.get_device_capability(device_index)
    return major * 10 + minor


def _batch_invariant() -> bool:
    from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
        is_batch_invariant,
    )

    return is_batch_invariant()


def upstream_unsupported_reason(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    qv: Optional[torch.Tensor],
    descale_given: bool,
    sf_given: bool,
    rel_bias_given: bool,
) -> Optional[str]:
    """Name of the first feature of this call flash-attn-4 cannot run, else None.

    The order is fixed so a call reports one stable reason.
    """
    arch = _device_arch(q.device.index if q.device.index is not None else 0)
    if arch // 10 not in (9, 10, 11):
        # SM12x keeps its own wrapper (flash_attention_v4_sm120); SM8x is unused.
        return "arch"
    if rel_bias_given:
        return "rel_bias"
    if sf_given:
        # Upstream BlockScales are dense-only (flash_attn_func), not varlen / paged.
        return "mxfp8_block_scales"
    if descale_given:
        if q.dtype != k.dtype:
            # Vendored-only: bf16/fp16 Q with an fp8 KV cache cast in-kernel.
            return "fp8_kv_mixed_q"
        if arch // 10 != 10:
            return "fp8_non_sm100"
    if qv is not None and arch // 10 not in (10, 11):
        return "qv_non_sm100"
    if arch // 10 == 9 and q.shape[-1] > 256:
        # Vendored-only: hd512 on SM90 (Gemma-4 global layers).
        return "hd512_sm90"
    if _batch_invariant():
        # The batch-invariant switch is a vendored module global.
        return "batch_invariant"
    return None


def select_impl(**features) -> tuple[str, str]:
    """(impl, reason) for one call; reason is "ok", "default" or a feature name."""
    if _requested_impl() == IMPL_VENDORED:
        return IMPL_VENDORED, "default"
    if _upstream_module() is None:
        return IMPL_VENDORED, "package_missing"
    reason = upstream_unsupported_reason(**features)
    if reason is not None:
        return IMPL_VENDORED, reason
    return IMPL_UPSTREAM, "ok"


def record_route(impl: str, reason: str) -> None:
    key = (impl, reason)
    _route_counts[key] += 1
    n = _route_counts[key]
    if envs.SGLANG_DEBUG_FA4_IMPL_ROUTING.get() and n & (n - 1) == 0:
        logger.info("FA4 route impl=%s reason=%s count=%d", impl, reason, n)


def get_route_counts() -> dict[tuple[str, str], int]:
    return dict(_route_counts)


def reset_route_counts() -> None:
    _route_counts.clear()


def upstream_varlen_fwd(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor],
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    page_table: Optional[torch.Tensor],
    softmax_scale: Optional[float],
    causal: bool,
    softcap: Optional[float],
    window_size: tuple,
    learnable_sink: Optional[torch.Tensor],
    num_splits: int,
    pack_gqa: Optional[bool],
    mask_mod,
    score_mod,
    aux_tensors: Optional[list],
    q_descale: Optional[torch.Tensor],
    k_descale: Optional[torch.Tensor],
    v_descale: Optional[torch.Tensor],
    return_lse: bool,
    out: Optional[torch.Tensor],
):
    """Forward on flash-attn-4; returns (out, lse) like the vendored interface.

    Calls the package's _flash_attn_fwd: its public flash_attn_varlen_func has
    no out= argument, and copying into the caller's buffer would cost a pass.
    """
    fa = _upstream_module()
    scales = None
    if q_descale is not None or k_descale is not None or v_descale is not None:
        scales = fa.TensorwiseScales(q=q_descale, k=k_descale, v=v_descale)
    if window_size == (-1, -1):
        window_size = (None, None)
    if k is v and v.shape[-1] == 512:
        # Upstream's shared-latent MLA form (see FlashAttnVarlenFunc.forward).
        qv = q if qv is None else qv
        q = k = None
    result = fa._flash_attn_fwd(
        q,
        k,
        v,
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
        score_mod=score_mod,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        return_lse=return_lse,
        out=out,
        scales=scales,
    )
    return result[0], result[1]
