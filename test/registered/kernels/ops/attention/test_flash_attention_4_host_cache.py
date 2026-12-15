"""The FA4 wrapper's host cache must select exactly what the uncached interface selects.

Arguments are captured from real wrapper calls (stopped before any kernel compiles) over
decode and prefill shapes at the selection thresholds: 512 and 32,768 keys of page-table
capacity, 512 batch x KV heads, and explicit split counts, under each SwapAB environment
override and with batch-invariant mode on and off. The file also runs with
SGLANG_DISABLE_FA4_HOST_CACHE=1: every test but the install check builds its own memo.
"""

import dataclasses
import importlib
import itertools
import logging
import os
import types

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires an SM100-family GPU",
)

from sglang.kernels.ops.attention import flash_attention_v4 as fa4  # noqa: E402
from sglang.kernels.ops.attention import flash_attention_v4_host_cache  # noqa: E402
from sglang.kernels.ops.attention.flash_attn.cute import (  # noqa: E402
    batch_invariance,
)
from sglang.kernels.ops.attention.flash_attn.cute import (  # noqa: E402
    interface as fa_interface,
)
from sglang.kernels.ops.attention.flash_attn.cute import utils as fa_utils  # noqa: E402

# The originals, whether or not the wrapper import installed the cache.
_CACHE_ACTIVE = flash_attention_v4_host_cache.is_installed(fa_interface)
_UNCACHED_GET_FWD_CONFIG = (
    fa_interface._get_fwd_config.__wrapped__
    if _CACHE_ACTIVE
    else fa_interface._get_fwd_config
)
_UNCACHED_REPLACE = (
    fa_interface.replace.__wrapped__ if _CACHE_ACTIVE else fa_interface.replace
)

PAGE_SIZE, HEADS, KV_HEADS = 128, 32, 8
# One pool size for every case, so page-table width alone sets the key capacity.
POOL_PAGES = 64
# Page-table widths around 512 and 32,768 keys; batches around 512 batch x KV heads.
PAGE_COUNTS = (3, 4, 5, 255, 256, 257)
DECODE_BATCHES = (1, 63, 64, 65)
PREFILL_LENGTHS = ((150,), (100, 200, 37, 512), tuple(range(100, 164)))
BACKENDS = (None, "standard", "swapab")


class _Captured(Exception):
    pass


def _capture(call):
    """kwargs of the _get_fwd_config call that call() makes; nothing is launched."""
    current = fa_interface._get_fwd_config
    seen = {}

    def spy(**kwargs):
        seen.update(kwargs)
        raise _Captured

    fa_interface._get_fwd_config = spy
    try:
        call()
    except _Captured:
        pass
    finally:
        fa_interface._get_fwd_config = current
    assert seen, "the call did not reach config selection"
    return seen


def _paged_call(lengths, pages, *, head_dim, dtype, causal, num_splits, decode):
    device = "cuda"
    batch = len(lengths)
    k = torch.zeros(
        POOL_PAGES, PAGE_SIZE, KV_HEADS, head_dim, device=device, dtype=dtype
    )
    page_table = (
        torch.arange(batch * pages, device=device, dtype=torch.int32) % POOL_PAGES
    ).view(batch, pages)
    seqlens = torch.tensor(lengths, device=device, dtype=torch.int32)
    q_lens = [1] * batch if decode else list(lengths)
    cu_q = torch.tensor(
        [0, *itertools.accumulate(q_lens)], device=device, dtype=torch.int32
    )
    q = torch.zeros(sum(q_lens), HEADS, head_dim, device=device, dtype=dtype)

    def call():
        fa4.flash_attn_with_kvcache(
            q=q,
            k_cache=k,
            v_cache=k,
            page_table=page_table,
            cache_seqlens=seqlens,
            cu_seqlens_q=cu_q,
            max_seqlen_q=max(q_lens),
            causal=causal,
            num_splits=num_splits,
        )

    return call


def _cases():
    for pages, batch, num_splits in itertools.product(
        PAGE_COUNTS, DECODE_BATCHES, (0, 1, 3)
    ):
        # The same lengths at every width (all within 3 pages).
        lengths = [100 + 37 * (i % 7) for i in range(batch)]
        yield (
            f"decode-p{pages}-b{batch}-s{num_splits}",
            lengths,
            pages,
            dict(
                head_dim=128,
                dtype=torch.bfloat16,
                causal=True,
                num_splits=num_splits,
                decode=True,
            ),
        )
    for lengths, head_dim, dtype, causal in itertools.product(
        PREFILL_LENGTHS, (64, 128), (torch.bfloat16, torch.float16), (True, False)
    ):
        pages = -(-max(lengths) // PAGE_SIZE)
        yield (
            f"prefill-b{len(lengths)}-d{head_dim}-{dtype}-{causal}",
            list(lengths),
            pages,
            dict(
                head_dim=head_dim,
                dtype=dtype,
                causal=causal,
                num_splits=0,
                decode=False,
            ),
        )


@pytest.fixture
def selection_state():
    saved_env = os.environ.get("FLASH_ATTENTION_SM100_BACKEND")
    saved_invariant = batch_invariance.is_batch_invariant()
    yield
    batch_invariance.set_batch_invariant(saved_invariant)
    if saved_env is None:
        os.environ.pop("FLASH_ATTENTION_SM100_BACKEND", None)
    else:
        os.environ["FLASH_ATTENTION_SM100_BACKEND"] = saved_env


def test_wrapper_import_installs_the_cache_unless_disabled():
    from sglang.srt.environ import envs

    if envs.SGLANG_DISABLE_FA4_HOST_CACHE.get():
        assert not _CACHE_ACTIVE
        assert fa_interface.replace is dataclasses.replace
        assert "__wrapped__" not in vars(fa_interface._get_fwd_config)
    else:
        assert _CACHE_ACTIVE
        assert fa_interface._get_fwd_config is not _UNCACHED_GET_FWD_CONFIG
        assert fa_interface.replace.__wrapped__ is dataclasses.replace


@pytest.fixture(scope="module")
def shared_cache():
    # One memo across all cases: a key that misses a field the selection reads
    # serves one case's config to another.
    return flash_attention_v4_host_cache.make_cached_get_fwd_config(
        get_fwd_config=_UNCACHED_GET_FWD_CONFIG,
        fa_utils=fa_utils,
        is_batch_invariant=batch_invariance.is_batch_invariant,
    )


@pytest.mark.parametrize("case", list(_cases()), ids=lambda c: c[0])
def test_cached_selection_matches_uncached(case, selection_state, shared_cache):
    _, lengths, pages, options = case
    uncached = _UNCACHED_GET_FWD_CONFIG
    cached = shared_cache
    call = _paged_call(lengths, pages, **options)
    for backend, invariant in itertools.product(BACKENDS, (False, True)):
        if backend is None:
            os.environ.pop("FLASH_ATTENTION_SM100_BACKEND", None)
        else:
            os.environ["FLASH_ATTENTION_SM100_BACKEND"] = backend
        batch_invariance.set_batch_invariant(invariant)
        kwargs = _capture(call)
        expected = uncached(**kwargs)
        # A miss, then a hit; both under the state just set.
        assert cached(**kwargs) == expected, (backend, invariant)
        assert cached(**kwargs) == expected, (backend, invariant)


def test_state_change_is_not_served_from_the_memo(selection_state):
    """The same arguments under another SwapAB override select again."""
    uncached = _UNCACHED_GET_FWD_CONFIG
    cached = flash_attention_v4_host_cache.make_cached_get_fwd_config(
        get_fwd_config=uncached,
        fa_utils=fa_utils,
        is_batch_invariant=batch_invariance.is_batch_invariant,
    )
    os.environ.pop("FLASH_ATTENTION_SM100_BACKEND", None)
    call = _paged_call(
        [300] * 64,
        4,
        head_dim=128,
        dtype=torch.bfloat16,
        causal=True,
        num_splits=0,
        decode=True,
    )
    kwargs = _capture(call)
    auto, _ = cached(**kwargs)
    os.environ["FLASH_ATTENTION_SM100_BACKEND"] = "swapab"
    forced, _ = cached(**kwargs)
    assert forced == uncached(**kwargs)[0]
    assert auto.use_swapab != forced.use_swapab


def test_cached_replace_matches_dataclasses_replace():
    call = _paged_call(
        [300] * 8,
        4,
        head_dim=128,
        dtype=torch.bfloat16,
        causal=True,
        num_splits=0,
        decode=True,
    )
    config, _ = _UNCACHED_GET_FWD_CONFIG(**_capture(call))
    cached = flash_attention_v4_host_cache.make_cached_replace(
        replace=_UNCACHED_REPLACE
    )
    for changes in ({"use_dynamic_varlen": False}, {"num_splits": 1}, {}):
        first = cached(config, **changes)
        assert first == _UNCACHED_REPLACE(config, **changes)
        assert cached(config, **changes) is first


def test_check_interface_rejects_a_changed_interface():
    """A sync that renames or stops looking up a rebound global must fail at install."""
    host_cache = flash_attention_v4_host_cache

    def module(**names):
        return types.SimpleNamespace(**names)

    def reads_both(**kwargs):
        return _get_fwd_config(**kwargs), replace(None)  # noqa: F821

    def reads_only_replace(**kwargs):
        return replace(None)  # noqa: F821

    # dataclasses.replace has the attribute name replace but is not a global load.
    def calls_replace_as_attribute(**kwargs):
        return _get_fwd_config(**kwargs), dataclasses.replace(None)  # noqa: F821

    good = dict(
        _get_fwd_config=_UNCACHED_GET_FWD_CONFIG,
        replace=dataclasses.replace,
        _flash_attn_fwd=reads_both,
    )
    host_cache.check_interface(module(**good))
    for broken, match in (
        (dict(good, _get_fwd_config=None), "_get_fwd_config"),
        (dict(good, replace=lambda obj, **changes: obj), "replace"),
        (
            dict(good, _flash_attn_fwd=reads_only_replace),
            r"no longer reads the globals \['_get_fwd_config'\]",
        ),
        (
            dict(good, _flash_attn_fwd=calls_replace_as_attribute),
            r"no longer reads the globals \['replace'\]",
        ),
    ):
        with pytest.raises(RuntimeError, match=match):
            host_cache.check_interface(module(**broken))


def test_check_interface_accepts_the_vendored_interface():
    # Also after install: the rebound globals unwrap to the originals.
    flash_attention_v4_host_cache.check_interface(fa_interface)


def _interface_with_forward(forward):
    return types.SimpleNamespace(
        _get_fwd_config=_UNCACHED_GET_FWD_CONFIG,
        replace=dataclasses.replace,
        _flash_attn_fwd=forward,
    )


def test_failed_check_leaves_the_interface_uncached(monkeypatch, caplog):
    """A sync the cache does not fit must run uncached, not fail the wrapper import."""
    monkeypatch.setenv("SGLANG_DISABLE_FA4_HOST_CACHE", "0")

    def no_global_replace(**kwargs):
        return _get_fwd_config(**kwargs), dataclasses.replace(None)  # noqa: F821

    interface = _interface_with_forward(no_global_replace)
    with caplog.at_level(logging.WARNING):
        assert not flash_attention_v4_host_cache.install(interface)
    assert interface._get_fwd_config is _UNCACHED_GET_FWD_CONFIG
    assert interface.replace is dataclasses.replace
    assert not flash_attention_v4_host_cache.is_installed(interface)
    warnings = [r for r in caplog.records if "FA4 host cache is off" in r.getMessage()]
    assert len(warnings) == 1


def _wrapper_cycle():
    def wrapper(**kwargs):
        pass

    wrapper.__wrapped__ = wrapper
    return wrapper


@pytest.mark.parametrize(
    "name, value, match",
    [
        ("_flash_attn_fwd", len, "_flash_attn_fwd cannot be inspected"),
        ("replace", _wrapper_cycle(), "cannot be unwrapped"),
    ],
    ids=["builtin-forward", "wrapper-cycle"],
)
def test_uninspectable_interface_runs_uncached(name, value, match, monkeypatch, caplog):
    """Errors from inspecting the interface are check problems, not import errors."""
    monkeypatch.setenv("SGLANG_DISABLE_FA4_HOST_CACHE", "0")

    def reads_both(**kwargs):
        return _get_fwd_config(**kwargs), replace(None)  # noqa: F821

    interface = _interface_with_forward(reads_both)
    setattr(interface, name, value)
    with pytest.raises(RuntimeError, match=match):
        flash_attention_v4_host_cache.check_interface(interface)
    with caplog.at_level(logging.WARNING):
        assert not flash_attention_v4_host_cache.install(interface)
    assert getattr(interface, name) is value
    assert interface._get_fwd_config is _UNCACHED_GET_FWD_CONFIG
    warnings = [r for r in caplog.records if "FA4 host cache is off" in r.getMessage()]
    assert len(warnings) == 1


def test_reloaded_module_does_not_install_twice(monkeypatch):
    monkeypatch.setenv("SGLANG_DISABLE_FA4_HOST_CACHE", "0")

    def reads_both(**kwargs):
        return _get_fwd_config(**kwargs), replace(None)  # noqa: F821

    interface = _interface_with_forward(reads_both)
    assert flash_attention_v4_host_cache.install(interface)
    installed = interface._get_fwd_config, interface.replace
    importlib.reload(flash_attention_v4_host_cache)
    assert flash_attention_v4_host_cache.install(interface)
    assert (interface._get_fwd_config, interface.replace) == installed
    assert interface._get_fwd_config.__wrapped__ is _UNCACHED_GET_FWD_CONFIG


class _CountingSelection:
    def __init__(self):
        self.calls = 0

    def __call__(self, **kwargs):
        self.calls += 1
        return object(), kwargs


def _counting_memo():
    selection = _CountingSelection()
    cached = flash_attention_v4_host_cache.make_cached_get_fwd_config(
        get_fwd_config=selection,
        fa_utils=fa_utils,
        is_batch_invariant=batch_invariance.is_batch_invariant,
    )
    return selection, cached


def test_memo_is_cleared_at_its_bound():
    selection, cached = _counting_memo()
    bound = flash_attention_v4_host_cache._MAX_ENTRIES
    for i in range(bound):
        cached(total_q=i)
    cached(total_q=0)
    assert selection.calls == bound, "a full memo must still serve its entries"
    cached(total_q=bound)
    cached(total_q=0)
    assert selection.calls == bound + 2, "the entry past the bound clears the memo"


def test_replace_memo_is_cleared_at_its_bound():
    @dataclasses.dataclass(frozen=True)
    class Config:
        value: int = 0

    calls = []

    def counting_replace(obj, /, **changes):
        calls.append(obj)
        return dataclasses.replace(obj, **changes)

    cached = flash_attention_v4_host_cache.make_cached_replace(replace=counting_replace)
    bound = flash_attention_v4_host_cache._MAX_ENTRIES
    configs = [Config(i) for i in range(bound + 1)]
    for config in configs[:bound]:
        cached(config, value=-1)
    cached(configs[0], value=-1)
    assert len(calls) == bound, "a full memo must still serve its entries"
    cached(configs[bound], value=-1)
    cached(configs[0], value=-1)
    assert len(calls) == bound + 2, "the entry past the bound clears the memo"


@pytest.mark.parametrize("bypass", ["config", "block_sparse_tensors"])
def test_explicit_config_and_block_sparsity_are_not_memoized(bypass):
    selection, cached = _counting_memo()
    marker = object()
    first = cached(total_q=1, **{bypass: marker})
    second = cached(total_q=1, **{bypass: marker})
    assert selection.calls == 2
    assert first is not second
    cached(total_q=1, **{bypass: None})
    cached(total_q=1, **{bypass: None})
    assert selection.calls == 3


def test_mla_1cta_override_is_keyed_only_for_mla(monkeypatch):
    selection, cached = _counting_memo()
    mla = {"head_dim_v": 512}
    monkeypatch.delenv("FLASH_ATTENTION_MLA_1CTA", raising=False)
    cached(total_q=1, mla=mla)
    cached(total_q=1, mla=None)
    monkeypatch.setenv("FLASH_ATTENTION_MLA_1CTA", "1")
    cached(total_q=1, mla=mla)
    assert selection.calls == 3, "the override must select an MLA call again"
    cached(total_q=1, mla=None)
    assert selection.calls == 3, "a non-MLA call does not read the override"


def _random_paged(lengths, q_lens, *, head_dim, head_dim_v, num_heads, kv_heads):
    gen = torch.Generator(device="cuda").manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    pages = [-(-length // PAGE_SIZE) for length in lengths]
    k_cache = rand(sum(pages), PAGE_SIZE, kv_heads, head_dim)
    v_cache = rand(sum(pages), PAGE_SIZE, kv_heads, head_dim_v)
    table = torch.zeros(len(lengths), max(pages), device="cuda", dtype=torch.int32)
    first = 0
    for i, n in enumerate(pages):
        table[i, :n] = torch.arange(first, first + n)
        first += n
    cu_q = torch.tensor(
        [0, *itertools.accumulate(q_lens)], device="cuda", dtype=torch.int32
    )
    return dict(
        q=rand(sum(q_lens), num_heads, head_dim),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=table,
        cache_seqlens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        cu_seqlens_q=cu_q,
        max_seqlen_q=max(q_lens),
        causal=True,
    )


def _output_case(name):
    return dict(_output_cases())[name]


def _output_cases():
    decode_lengths = [100 + 37 * (i % 7) for i in range(8)]
    for num_splits in (0, 3):
        yield (
            f"decode-s{num_splits}",
            dict(
                _random_paged(
                    decode_lengths,
                    [1] * 8,
                    head_dim=128,
                    head_dim_v=128,
                    num_heads=HEADS,
                    kv_heads=KV_HEADS,
                ),
                num_splits=num_splits,
            ),
        )
    prefill_lengths = [100, 200, 37, 512]
    yield (
        "prefill",
        dict(
            _random_paged(
                prefill_lengths,
                prefill_lengths,
                head_dim=128,
                head_dim_v=128,
                num_heads=HEADS,
                kv_heads=KV_HEADS,
            ),
            num_splits=0,
        ),
    )
    mla_lengths = [700, 300, 129, 1500]
    mla = _random_paged(
        mla_lengths, [1] * 4, head_dim=64, head_dim_v=512, num_heads=16, kv_heads=1
    )
    gen = torch.Generator(device="cuda").manual_seed(1)
    mla["qv"] = torch.randn(
        4, 16, 512, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    yield "mla", dict(mla, softmax_scale=(64 + 512) ** -0.5, num_splits=1)


@pytest.mark.parametrize("name", ["decode-s0", "decode-s3", "prefill", "mla"])
def test_outputs_match_with_the_cache_on_and_off(name, monkeypatch):
    """Interleaved calls with and without the memo give bitwise equal outputs."""
    kwargs = _output_case(name)
    cached_select = flash_attention_v4_host_cache.make_cached_get_fwd_config(
        get_fwd_config=_UNCACHED_GET_FWD_CONFIG,
        fa_utils=fa_utils,
        is_batch_invariant=batch_invariance.is_batch_invariant,
    )
    cached_replace = flash_attention_v4_host_cache.make_cached_replace(
        replace=_UNCACHED_REPLACE
    )
    outputs = []
    for cache_on in (True, False, True, False):
        monkeypatch.setattr(
            fa_interface,
            "_get_fwd_config",
            cached_select if cache_on else _UNCACHED_GET_FWD_CONFIG,
        )
        monkeypatch.setattr(
            fa_interface, "replace", cached_replace if cache_on else _UNCACHED_REPLACE
        )
        outputs.append(fa4.flash_attn_with_kvcache(**kwargs).clone())
    torch.cuda.synchronize()
    for out in outputs[1:]:
        assert torch.equal(out, outputs[0])
