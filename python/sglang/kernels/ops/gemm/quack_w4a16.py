"""SM90 AWQ int4 linear (4-bit, zero points, group 128, bf16 activations) through quack's
``gemm_w4a16`` on weights from ``quantization.awq_to_quack_w4a16``; every batch size M >= 0.
SM90 only: the configs below are measured on H100. Marlin (``awq_marlin``) covers the
other architectures and fp16 activations.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once

_TILE_K = 64  # quack int4awq k-tile


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _pick_config(m: int, n: int, k: int, num_sms: int) -> tuple[int, int, int]:
    """(tile_m, tile_n, split_k) for gemm_w4a16 on H100; tile_m tiles N (quack's
    weight-stationary layout), tile_n tiles the token rows.

    Measured on H100 for the Qwen3-8B / 32B AWQ linears at M = 1..256 (CUDA graph, cold L2)
    on quack-kernels 0.6.5: the fastest config takes 128-row weight tiles for K >= 5120 and
    64-row tiles below, the smallest token tile that covers M, and serial split-k (at most 4,
    each split keeping at least 16 k-tiles) to bring a starved grid to about one CTA per SM.
    M > 256 keeps quack's prefill default (128, 256, 1).
    """
    if m > 256:
        return 128, 256, 1
    tile_m = 128 if k >= 5120 else 64
    tile_n = next(t for t in (16, 32, 64, 128, 192, 256) if m <= t)
    ctas = -(-n // tile_m) * -(-m // tile_n)
    split_k = (
        1 if ctas >= 80 else max(1, min(4, k // (16 * _TILE_K), round(num_sms / ctas)))
    )
    return tile_m, tile_n, split_k


def _pick_decode_config(n: int, k: int, num_sms: int) -> tuple[int, int, int]:
    """(tile_m, 16, split_k) for M <= 16 on quack with caller-owned split-k buffers.

    There decode runs 2 CTAs/SM (occupancy-2 grid) and split-k costs no per-call fill
    kernel, which moves the H100 optimum (Qwen3-8B / 32B AWQ linears, CUDA graph, cold L2):
    64-row weight tiles once N alone fills both CTA slots of every SM (32B / 8B gate_up),
    otherwise 128-row tiles with serial split-k sized to the grid: about one wave of
    num_sms CTAs, and up to one wave of 2 * num_sms CTAs when the plain grid already
    covers more than half the SMs (32B qkv: 80 tiles -> split 3).
    """
    kt = k // _TILE_K
    if -(-n // 64) >= 2 * num_sms:
        return 64, 16, 1
    tiles = -(-n // 128)
    cap = 2 * num_sms if 2 * tiles > num_sms else num_sms
    split_k = max(
        (s for s in (1, 2, 3, 4) if s == 1 or (tiles * s <= cap and kt // s >= 16)),
        key=lambda s: (tiles * s, -s),
    )
    return 128, 16, split_k


def _quack_has_split_k_buffers() -> bool:
    import quack.gemm_w4 as gw4

    return hasattr(gw4, "gemm_w4a16_split_k_buffers")


_split_k_buffers: dict = {}


def prepare_split_k_buffers(n_full: int, k: int, device: torch.device) -> None:
    """Allocate (once per weight shape and device) the zeroed split-k semaphore and
    workspace that every M <= 16 call of this shape reuses. Call at weight load, outside
    CUDA-graph capture; a no-op on quack without caller-owned buffers or without split-k."""
    if not _quack_has_split_k_buffers():
        return
    from quack.gemm_w4 import gemm_w4a16_split_k_buffers

    tile_m, tile_n, split_k = _pick_decode_config(n_full, k, _num_sms(device.index))
    key = (device.index, n_full, tile_m, tile_n, split_k)
    if split_k > 1 and key not in _split_k_buffers:
        # Any M <= tile_n gives the same buffers: one token tile.
        _split_k_buffers[key] = gemm_w4a16_split_k_buffers(
            tile_n, n_full, tile_m, tile_n, split_k=split_k, device=device
        )


def quack_w4a16_awq(
    x: torch.Tensor,
    blob: torch.Tensor,
    sf: torch.Tensor,
    n: int,
    split_k_ok: bool = True,
) -> torch.Tensor:
    """(M, K) bf16 @ int4awq weights -> (M, n) bf16."""
    from quack.gemm_w4 import gemm_w4a16

    m = x.shape[0]
    if m == 0:  # 0 rows kill the process in quack's launcher
        return x.new_empty(0, n)
    n_full = blob.shape[0] * 64
    num_sms = _num_sms(x.device.index)
    bufs = None
    if m <= 16 and split_k_ok and _quack_has_split_k_buffers():
        tile_m, tile_n, split_k = _pick_decode_config(n_full, x.shape[1], num_sms)
        bufs = _split_k_buffers.get((x.device.index, n_full, tile_m, tile_n, split_k))
        if split_k > 1 and bufs is None:
            # no prepared buffers (shape not seen at load): keep the 0.6.5-tuned rule
            tile_m, tile_n, split_k = _pick_config(m, n, x.shape[1], num_sms)
    else:
        tile_m, tile_n, split_k = _pick_config(m, n, x.shape[1], num_sms)
    if not split_k_ok:
        split_k = 1
    kwargs = {} if bufs is None or split_k == 1 else {"split_k_buffers": bufs}
    out = gemm_w4a16(
        x,
        blob,
        sf,
        wformat="int4awq",
        tile_m=tile_m,
        tile_n=tile_n,
        split_k=split_k,
        **kwargs,
    )
    return out if out.shape[1] == n else out[:, :n]
