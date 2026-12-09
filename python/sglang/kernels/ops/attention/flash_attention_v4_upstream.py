"""Per-call routing of the fa4 wrappers to the released flash-attn-4 package.

With SGLANG_FA4_IMPL=upstream, a call runs on ``flash_attn.cute`` (the installed
flash-attn-4 package) when it uses only features that package supports, and on
the vendored copy otherwise. The default, "vendored", never imports the package.
"""

from __future__ import annotations

import logging
import os
import sys
from collections import Counter
from functools import cache
from typing import Callable, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

IMPL_VENDORED = "vendored"
IMPL_UPSTREAM = "upstream"

# flash-attn-4's persistent JIT cache switch and directory, read once when
# flash_attn.cute is imported; the package default is off (memory-only cache).
UPSTREAM_JIT_CACHE_ENV = "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"
UPSTREAM_JIT_CACHE_DIR_ENV = "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR"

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


def _enable_upstream_jit_cache() -> None:
    """Turn on flash-attn-4's persistent JIT cache before the package imports.

    Unless the user set the switch, the cache goes on, in a directory under
    SGLANG_CACHE_DIR unless the user chose one. Without it every server start
    recompiles each kernel variant, and a variant first met by traffic
    compiles on the request path. The vendored copy keeps its own persistent
    cache (SGLANG_CUTE_AOT_CACHE_DIR), so this matches it.
    """
    if "flash_attn.cute" in sys.modules or UPSTREAM_JIT_CACHE_ENV in os.environ:
        return
    from sglang.srt.environ import _default_cache_subdir

    os.environ[UPSTREAM_JIT_CACHE_ENV] = "1"
    os.environ.setdefault(
        UPSTREAM_JIT_CACHE_DIR_ENV, _default_cache_subdir("flash_attn_cute")
    )


@cache
def _upstream_module():
    """flash_attn.cute.interface from the installed package, or None if absent."""
    _enable_upstream_jit_cache()
    try:
        from flash_attn.cute import interface
    except ImportError as e:
        logger.warning(
            "SGLANG_FA4_IMPL=upstream but flash_attn.cute does not import (%s); "
            "every fa4 call stays on the vendored kernels.",
            e,
        )
        return None
    logger.info(
        "FA4 upstream package: %s, %s=%s, %s=%s",
        _upstream_version(),
        UPSTREAM_JIT_CACHE_ENV,
        os.environ.get(UPSTREAM_JIT_CACHE_ENV, "<unset>"),
        UPSTREAM_JIT_CACHE_DIR_ENV,
        os.environ.get(UPSTREAM_JIT_CACHE_DIR_ENV, "<package default>"),
    )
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


def vendored_sm90_num_splits(
    *,
    q: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    page_table: Optional[torch.Tensor],
    causal: bool,
    window_size: tuple,
    mask_mod,
    num_splits: int,
) -> int:
    """Split count the vendored SM90 forward would run for this call.

    Mirrors the num_splits < 1 (auto) branch of the vendored _flash_attn_fwd on
    SM90, with the vendored helpers, so the router sees the same choice.
    """
    if num_splits >= 1:
        return num_splits
    from sglang.kernels.ops.attention.flash_attn.cute import interface as vendored

    num_head, head_dim = q.shape[-2:]
    if cu_seqlens_q is None:
        batch_size, seqlen_q = q.shape[:2]
        total_q = batch_size * seqlen_q
    else:
        batch_size = cu_seqlens_q.shape[0] - 1
        seqlen_q = None
        total_q = q.shape[0]
    if page_table is not None:
        seqlen_k = v.shape[0] * v.shape[1]
    else:
        seqlen_k = v.shape[-3]
    if seqlen_k == 0 or total_q == 0:
        return 1
    num_head_kv, head_dim_v = v.shape[-2:]
    left, right = window_size
    if (left, right) == (-1, -1):
        left = right = None
    causal, local, left, right = vendored._resolve_causal_local_window(
        causal, left, right, mask_mod
    )
    tile = vendored._tile_size_fwd_sm90(head_dim, head_dim_v, causal, local)
    tile_m, tile_n = tile.m_block_size, tile.n_block_size
    if max_seqlen_q is None:
        max_seqlen_q = seqlen_q if cu_seqlens_q is None else total_q
    if max_seqlen_k is None:
        max_seqlen_k = seqlen_k
    seqlen_k_loaded = max_seqlen_k
    if local:
        seqlen_k_loaded = max(
            0,
            min(
                max_seqlen_k,
                (max_seqlen_k if right is None else right)
                + (max_seqlen_k if left is None else left)
                + 1
                + tile_m,
            ),
        )
    num_m_blocks = (max_seqlen_q * (num_head // num_head_kv) + tile_m - 1) // tile_m
    total_mblocks = batch_size * num_head_kv * num_m_blocks
    num_n_blocks = (seqlen_k_loaded + tile_n - 1) // tile_n
    selector = (
        vendored.num_splits_heuristic_sm90_decode
        if max_seqlen_q == 1
        else vendored.num_splits_heuristic
    )
    return selector(
        total_mblocks, vendored._get_device_num_sms(q.device), num_n_blocks, 128
    )


def upstream_unsupported_reason(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    qv: Optional[torch.Tensor],
    descale_given: bool,
    sf_given: bool,
    rel_bias_given: bool,
    v: Optional[torch.Tensor] = None,
    num_splits: int = 1,
    sm90_num_splits: Optional[Callable[[], int]] = None,
) -> Optional[str]:
    """Name of the first feature of this call flash-attn-4 cannot run, else None.

    The order is fixed so a call reports one stable reason. sm90_num_splits,
    evaluated only on SM90 when num_splits < 1 (auto), returns the split count
    the vendored kernel would pick for the call.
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
    if any(t is not None and t.dtype != q.dtype for t in (k, v)):
        # flash-attn-4 requires one dtype for q, k and v. With descales this is
        # the vendored-only bf16/fp16 Q over an fp8 KV cache, cast in-kernel;
        # without them the call is malformed for both implementations, and the
        # vendored side raises the error.
        return "fp8_kv_mixed_q" if descale_given else "mixed_dtype"
    if descale_given and arch // 10 != 10:
        return "fp8_non_sm100"
    if qv is not None and arch // 10 not in (10, 11):
        return "qv_non_sm100"
    if arch // 10 == 9 and q.shape[-1] > 256:
        # Vendored-only: hd512 on SM90 (Gemma-4 global layers).
        return "hd512_sm90"
    if arch // 10 == 9:
        # b42's SM90 forward has no split-KV (it asserts num_splits == 1), so a
        # call the vendored kernel would split (small-batch long-context decode)
        # stays vendored; unsplit, it is several times slower.
        splits = num_splits
        if splits < 1 and sm90_num_splits is not None:
            splits = sm90_num_splits()
        if splits > 1:
            return "num_splits_sm90"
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
