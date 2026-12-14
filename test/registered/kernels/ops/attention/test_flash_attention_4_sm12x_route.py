"""Which forward the FA4 wrapper picks for a plain varlen call, per architecture.

On SM12x main serves a plain varlen call (one split, no LSE, score_mod, mask, bias, page
table or scales) with the fa4_sm120 kernels; the synced interface does not call them, so the
wrapper sends that call to the frozen copy. Every other architecture and every non-plain
SM12x call stays on the synced forward. The device capability is mocked: no kernel runs.
"""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires a CUDA device for the input tensors"
)

TOTAL_Q, HEADS, KV_HEADS, HEAD_DIM = 64, 8, 2, 128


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

    def synced_spy(*, q, v, **kwargs):
        seen.append(("synced", kwargs))
        return torch.empty(
            *q.shape[:-1], v.shape[-1], dtype=q.dtype, device=q.device
        ), None

    def legacy_spy(*, q, v, **kwargs):
        seen.append(("legacy", kwargs))
        return torch.empty(*q.shape[:-1], v.shape[-1], dtype=q.dtype, device=q.device)

    monkeypatch.setattr(wrapper, "_flash_attn_varlen_func", synced_spy)
    monkeypatch.setattr(legacy, "flash_attn_varlen_func", legacy_spy)

    def set_capability(capability):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: capability
        )
        for fn in cached:
            fn.cache_clear()

    yield set_capability, seen
    for fn in cached:
        fn.cache_clear()


def _plain_varlen_kwargs():
    q = torch.randn(TOTAL_Q, HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(TOTAL_Q, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    v = torch.randn_like(k)
    cu_seqlens = torch.tensor([0, 16, TOTAL_Q], dtype=torch.int32, device="cuda")
    return dict(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=48,
        max_seqlen_k=48,
        causal=False,
    )


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_sm12x_plain_varlen_runs_on_the_frozen_copy(route, capability):
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    set_capability, seen = route
    set_capability(capability)
    kwargs = _plain_varlen_kwargs()
    flash_attn_varlen_func(**kwargs, window_size=(32, 0))

    assert [taken for taken, _ in seen] == ["legacy"]
    forwarded = seen[0][1]
    assert forwarded["cu_seqlens_q"] is kwargs["cu_seqlens_q"]
    assert forwarded["window_size"] == (32, 0)
    assert forwarded["num_splits"] == 1


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (10, 3), (11, 0)])
def test_plain_varlen_stays_on_the_synced_forward_off_sm12x(route, capability):
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    set_capability, seen = route
    set_capability(capability)
    flash_attn_varlen_func(**_plain_varlen_kwargs())

    assert [taken for taken, _ in seen] == ["synced"]


@pytest.mark.parametrize(
    "extra",
    [
        dict(num_splits=0),
        dict(softcap=30.0),
        dict(return_softmax_lse=True),
        dict(cu_seqlens_q=None, max_seqlen_q=None),
        dict(score_mod=lambda score, b, h, q_idx, kv_idx, aux: score),
        dict(page_table="cuda"),
    ],
    ids=["open_split", "softcap", "lse", "dense_q", "score_mod", "page_table"],
)
def test_sm12x_call_that_is_not_plain_stays_on_the_synced_forward(route, extra):
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    set_capability, seen = route
    set_capability((12, 0))
    kwargs = _plain_varlen_kwargs()
    if "page_table" in extra:
        extra = dict(page_table=torch.zeros(2, 1, dtype=torch.int32, device="cuda"))
    if "cu_seqlens_q" in extra:
        kwargs["q"] = kwargs["q"].reshape(1, TOTAL_Q, HEADS, HEAD_DIM)
    flash_attn_varlen_func(**{**kwargs, **extra})

    assert [taken for taken, _ in seen] == ["synced"]
