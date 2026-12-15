"""The FA4 wrapper's host cache must select exactly what the uncached interface selects.

Arguments are captured from real wrapper calls (stopped before any kernel compiles) over
decode and prefill shapes at the selection thresholds: 512 and 32,768 keys of page-table
capacity, 512 batch x KV heads, and explicit split counts, under each SwapAB environment
override and with batch-invariant mode on and off.
"""

import itertools
import os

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


def test_wrapper_import_installs_the_cache():
    assert fa_interface._get_fwd_config.__wrapped__ is not None
    assert fa_interface.replace.__wrapped__ is not None


@pytest.fixture(scope="module")
def shared_cache():
    # One memo across all cases: a key that misses a field the selection reads
    # serves one case's config to another.
    return flash_attention_v4_host_cache.make_cached_get_fwd_config(
        get_fwd_config=fa_interface._get_fwd_config.__wrapped__,
        fa_utils=fa_utils,
        is_batch_invariant=batch_invariance.is_batch_invariant,
    )


@pytest.mark.parametrize("case", list(_cases()), ids=lambda c: c[0])
def test_cached_selection_matches_uncached(case, selection_state, shared_cache):
    _, lengths, pages, options = case
    uncached = fa_interface._get_fwd_config.__wrapped__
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
    uncached = fa_interface._get_fwd_config.__wrapped__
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
    config, _ = fa_interface._get_fwd_config.__wrapped__(**_capture(call))
    cached = flash_attention_v4_host_cache.make_cached_replace(
        replace=fa_interface.replace.__wrapped__
    )
    for changes in ({"use_dynamic_varlen": False}, {"num_splits": 1}, {}):
        first = cached(config, **changes)
        assert first == fa_interface.replace.__wrapped__(config, **changes)
        assert cached(config, **changes) is first
