"""Host-side memo of the synced FA4 forward's per-call config work.

The synced interface rebuilds its config-selection inputs (a 57-field tuple, plus environment
reads) and copies the selected config twice for the compile key on every call; attention that
runs eagerly (prefill between breakable-graph segments, decode with the graph off) pays that
per layer. install() memoizes both without editing the vendored files, by rebinding the
interface module globals ``_get_fwd_config`` and ``replace`` that ``_flash_attn_fwd`` looks
up per call. A miss runs the original function, so a hit returns what it would have returned.
"""

from __future__ import annotations

import dataclasses
import os
from types import ModuleType

# Arbitrary bound; a forward reuses one entry per layer, so the bound only caps growth.
_MAX_ENTRIES = 4096
# _get_fwd_config reads these tensors by presence only (has_cu_seqlens_q and so on).
_PRESENCE_ARGS = ("cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k")

_installed = False


def make_cached_get_fwd_config(*, get_fwd_config, fa_utils, is_batch_invariant):
    memo: dict = {}
    environ = os.environ

    def cached_get_fwd_config(**kwargs):
        # Explicit configs are validated, and block-sparse inputs are read beyond presence.
        if (
            kwargs.get("config") is not None
            or kwargs.get("block_sparse_tensors") is not None
        ):
            return get_fwd_config(**kwargs)
        key_args = kwargs.copy()
        for name in _PRESENCE_ARGS:
            if name in key_args:
                key_args[name] = key_args[name] is not None
        metadata = key_args.get("scheduler_metadata")
        if metadata is not None:
            key_args["scheduler_metadata"] = (
                True,
                metadata.tile_count_semaphore is not None,
            )
        mla = key_args.get("mla")
        if mla is not None:
            key_args["mla"] = tuple(sorted(mla.items()))
        # The global state _get_fwd_inputs and the MLA branch read on every call.
        key = (
            tuple(key_args.items()),
            is_batch_invariant(),
            fa_utils._get_disable_2cta_default(is_fwd=True),
            fa_utils._get_disable_s_ping_pong_default(),
            environ.get("FLASH_ATTENTION_SM100_BACKEND"),
            environ.get("FLASH_ATTENTION_MLA_1CTA") if mla is not None else None,
        )
        try:
            hit = memo.get(key)
        except TypeError:  # an unhashable argument
            return get_fwd_config(**kwargs)
        if hit is None:
            hit = get_fwd_config(**kwargs)
            if len(memo) >= _MAX_ENTRIES:
                memo.clear()
            memo[key] = hit
        return hit

    cached_get_fwd_config.__wrapped__ = get_fwd_config
    cached_get_fwd_config.cache_clear = memo.clear
    return cached_get_fwd_config


def make_cached_replace(*, replace):
    memo: dict = {}

    def cached_replace(obj, /, **changes):
        if not (
            dataclasses.is_dataclass(obj)
            and not isinstance(obj, type)
            and type(obj).__dataclass_params__.frozen
        ):
            return replace(obj, **changes)
        try:
            key = (id(obj), tuple(changes.items()))
            hit = memo.get(key)
        except TypeError:
            return replace(obj, **changes)
        # The entry holds obj, so its id cannot be reused while the entry exists.
        if hit is not None and hit[0] is obj:
            return hit[1]
        result = replace(obj, **changes)
        if len(memo) >= _MAX_ENTRIES:
            memo.clear()
        memo[key] = (obj, result)
        return result

    cached_replace.__wrapped__ = replace
    cached_replace.cache_clear = memo.clear
    return cached_replace


def install(interface: ModuleType) -> bool:
    """Rebind the interface's _get_fwd_config and replace once; return whether active."""
    global _installed
    if _installed:
        return True
    from sglang.srt.environ import envs

    if envs.SGLANG_DISABLE_FA4_HOST_CACHE.get():
        return False
    from sglang.kernels.ops.attention.flash_attn.cute import utils as fa_utils
    from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
        is_batch_invariant,
    )

    interface._get_fwd_config = make_cached_get_fwd_config(
        get_fwd_config=interface._get_fwd_config,
        fa_utils=fa_utils,
        is_batch_invariant=is_batch_invariant,
    )
    interface.replace = make_cached_replace(replace=interface.replace)
    _installed = True
    return True
