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
import dis
import inspect
import logging
import os
from types import ModuleType

# Arbitrary bound; a forward reuses one entry per layer, so the bound only caps growth.
_MAX_ENTRIES = 4096
# _get_fwd_config reads these tensors by presence only (has_cu_seqlens_q and so on).
_PRESENCE_ARGS = ("cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k")

# Set on the interface module, so a reload of this module does not install twice.
_INSTALLED_MARK = "_sglang_fa4_host_cache_installed"

logger = logging.getLogger(__name__)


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


# Module globals of the vendored interface that _flash_attn_fwd must look up per call.
_REBOUND_NAMES = ("_get_fwd_config", "replace")


def check_interface(interface: ModuleType) -> None:
    """Raise if a synced interface no longer has the names install() rebinds."""
    problems = []
    try:
        # unwrap: an interface this module already rebound still passes.
        get_fwd_config = inspect.unwrap(interface.__dict__.get("_get_fwd_config"))
        replace = inspect.unwrap(interface.__dict__.get("replace"))
    except ValueError as e:  # a __wrapped__ cycle
        problems.append(f"its _get_fwd_config or replace cannot be unwrapped ({e})")
    else:
        if not callable(get_fwd_config):
            problems.append("it has no function _get_fwd_config")
        if replace is not dataclasses.replace:
            problems.append("its module global replace is not dataclasses.replace")
    fwd = interface.__dict__.get("_flash_attn_fwd")
    if fwd is None:
        problems.append("it has no function _flash_attn_fwd")
    else:
        try:
            # Global loads only: an attribute such as dataclasses.replace has the same name.
            loads = {
                ins.argval
                for ins in dis.get_instructions(fwd)
                if ins.opname == "LOAD_GLOBAL"
            }
        except TypeError as e:  # not a Python function
            problems.append(f"_flash_attn_fwd cannot be inspected ({e})")
        else:
            missing = [n for n in _REBOUND_NAMES if n not in loads]
            if missing:
                problems.append(
                    f"_flash_attn_fwd no longer reads the globals {missing}"
                )
    if problems:
        raise RuntimeError(
            "the vendored FA4 interface does not match the host cache: "
            + "; ".join(problems)
            + ". Update flash_attention_v4_host_cache.py for the synced interface."
        )


def is_installed(interface: ModuleType) -> bool:
    return interface.__dict__.get(_INSTALLED_MARK, False)


def install(interface: ModuleType) -> bool:
    """Rebind the interface's _get_fwd_config and replace once; return whether active."""
    if is_installed(interface):
        return True
    from sglang.srt.environ import envs

    if envs.SGLANG_DISABLE_FA4_HOST_CACHE.get():
        return False
    try:
        check_interface(interface)
    except RuntimeError as e:
        # The cache is optional: run uncached; the host-cache tests fail on the same check.
        logger.warning("FA4 host cache is off: %s", e)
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
    setattr(interface, _INSTALLED_MARK, True)
    return True
