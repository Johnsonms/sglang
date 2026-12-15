"""Which forward the FA4 entry points pick, per architecture.

On SM12x main serves every FA4 forward with the fa4_sm120 kernels; the synced interface does
not call them, so on SM12x the wrapper sends every call to the frozen copy and the SM12x text
backend calls the copy's forward. Every other architecture keeps the synced forward for these
calls. The device capability is mocked: no kernel runs.
"""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires a CUDA device for the input tensors"
)

TOTAL_Q, HEADS, KV_HEADS, HEAD_DIM, PAGE = 64, 8, 2, 128, 64
SM12X = [(12, 0), (12, 1)]
OTHER = [(9, 0), (10, 0), (10, 3), (11, 0)]


@pytest.fixture
def route(monkeypatch):
    """Returns a function that sets the mocked capability and records the forward taken."""
    import sglang.kernels.ops.attention.flash_attention_v4 as wrapper
    import sglang.kernels.ops.attention.flash_attention_v4_legacy as legacy

    # Every capability check in the wrapper is cached per device.
    cached = [
        fn
        for fn in vars(wrapper).values()
        if callable(fn) and hasattr(fn, "cache_clear")
    ]
    seen = []

    def _out(q, v):
        return torch.empty(*q.shape[:-1], v.shape[-1], dtype=q.dtype, device=q.device)

    def synced_spy(*, q, v, **kwargs):
        seen.append("synced")
        return _out(q, v), None

    def legacy_varlen_spy(*, q, v, **kwargs):
        seen.append("legacy")
        return _out(q, v)

    def legacy_kvcache_spy(*, q, v_cache, **kwargs):
        seen.append("legacy-kvcache")
        return _out(q, v_cache)

    monkeypatch.setattr(wrapper, "_flash_attn_varlen_func", synced_spy)
    monkeypatch.setattr(legacy, "flash_attn_varlen_func", legacy_varlen_spy)
    monkeypatch.setattr(legacy, "flash_attn_with_kvcache", legacy_kvcache_spy)

    def set_capability(capability):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: capability
        )
        for fn in cached:
            fn.cache_clear()

    yield set_capability, seen
    for fn in cached:
        fn.cache_clear()


def _rand(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")


def _varlen_kwargs():
    cu_seqlens = torch.tensor([0, 16, TOTAL_Q], dtype=torch.int32, device="cuda")
    return dict(
        q=_rand(TOTAL_Q, HEADS, HEAD_DIM),
        k=_rand(TOTAL_Q, KV_HEADS, HEAD_DIM),
        v=_rand(TOTAL_Q, KV_HEADS, HEAD_DIM),
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=48,
        max_seqlen_k=48,
    )


def _plain_varlen():
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    flash_attn_varlen_func(**_varlen_kwargs())


def _dense():
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    flash_attn_varlen_func(
        q=_rand(2, 48, HEADS, HEAD_DIM),
        k=_rand(2, 48, KV_HEADS, HEAD_DIM),
        v=_rand(2, 48, KV_HEADS, HEAD_DIM),
    )


def _causal_open_split():
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    flash_attn_varlen_func(**_varlen_kwargs(), causal=True, num_splits=0)


def _score_mod():
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    flash_attn_varlen_func(
        **_varlen_kwargs(),
        score_mod=lambda score, b, h, q_idx, kv_idx, aux: score,
    )


def _paged_decode():
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache

    flash_attn_with_kvcache(
        q=_rand(2, 1, HEADS, HEAD_DIM),
        k_cache=_rand(8, PAGE, KV_HEADS, HEAD_DIM),
        v_cache=_rand(8, PAGE, KV_HEADS, HEAD_DIM),
        cache_seqlens=torch.tensor([100, 200], dtype=torch.int32, device="cuda"),
        page_table=torch.arange(8, dtype=torch.int32, device="cuda").reshape(2, 4),
    )


CALLS = {
    "plain_varlen": (_plain_varlen, "legacy", "synced"),
    "dense": (_dense, "legacy", "synced"),
    "causal_open_split": (_causal_open_split, "legacy", "synced"),
    "score_mod": (_score_mod, "legacy", "synced"),
    # Off SM12x the wrapper's kvcache call runs its own varlen function on the synced forward.
    "paged_decode": (_paged_decode, "legacy-kvcache", "synced"),
}


@pytest.mark.parametrize("capability", SM12X)
@pytest.mark.parametrize("call", CALLS)
def test_sm12x_wrapper_call_runs_on_the_frozen_copy(route, call, capability):
    set_capability, seen = route
    set_capability(capability)
    fn, sm12x_route, _ = CALLS[call]
    fn()

    assert seen == [sm12x_route]


@pytest.mark.parametrize("capability", OTHER)
@pytest.mark.parametrize("call", CALLS)
def test_wrapper_call_stays_on_the_synced_forward_off_sm12x(route, call, capability):
    set_capability, seen = route
    set_capability(capability)
    fn, _, other_route = CALLS[call]
    fn()

    assert seen == [other_route]


def test_sm12x_text_backend_calls_the_frozen_copy_forward():
    """flash_attention_v4_sm120 (the SM12x FA backend) must call main's forward: the synced
    one takes no window_size and does not build the fa4_sm120 kernels."""
    import sglang.kernels.ops.attention.flash_attention_v4 as wrapper
    import sglang.kernels.ops.attention.flash_attention_v4_legacy as legacy
    import sglang.kernels.ops.attention.flash_attention_v4_sm120 as sm12x

    assert sm12x._flash_attn_varlen_func is legacy._flash_attn_varlen_func
    assert sm12x._flash_attn_varlen_func is not wrapper._flash_attn_varlen_func
