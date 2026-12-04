"""Skinny block-FP8 GEMM for decode-sized batches on Blackwell (CuTe DSL).

At 1-4 tokens the block-FP8 linears are latency-bound. A CUDA-core kernel in
which each CTA owns 1-2 output columns and streams the weight once beats the
tensor-core GEMMs there (DeepGEMM, FlashInfer TRT-LLM). It runs only at the
token counts a measured per-shape plan lists; the kernel is the one from
vLLM's skinny block-FP8 GEMM (same author).
"""

from __future__ import annotations

from typing import Any

import msgspec
import torch


class SkinnyFp8BlockGemmConfig(msgspec.Struct, frozen=True):
    num_rows: int
    block_size: int
    outputs_per_block: int
    static_k: int


C = SkinnyFp8BlockGemmConfig

# B200 (SM100), Qwen3.6-35B-A3B TP1 local shapes. Comment: speedup of the best
# block_size / outputs_per_block over FlashInfer TRT-LLM (CUDA graph, cold L2).
_PLANS: dict[tuple[int, int], dict[tuple[int, int], dict[int, C]]] = {
    (10, 0): {
        (2048, 4096): {
            1: C(1, 256, 2, 4096),  # 2.91x
            2: C(2, 128, 2, 4096),  # 2.40x
            4: C(4, 64, 2, 4096),  # 1.60x
        },
        (1024, 2048): {
            1: C(1, 128, 2, 2048),  # 3.18x
            2: C(2, 64, 2, 2048),  # 2.90x
            4: C(4, 128, 2, 2048),  # 2.26x
        },
        (2048, 512): {
            1: C(1, 32, 2, 512),  # 1.38x
            2: C(2, 32, 2, 512),  # 1.34x
            4: C(4, 32, 2, 512),  # 1.21x
        },
        # TP2 shapes. Comment: speedup over the default DeepGEMM linear,
        # BF16 activation quant included (CUDA graph, cold L2).
        (6144, 2048): {
            1: C(1, 128, 4, 2048),  # 1.40x
            2: C(2, 64, 4, 2048),  # 1.21x
        },
        (4608, 2048): {
            1: C(1, 128, 4, 2048),  # 1.55x
            2: C(2, 64, 4, 2048),  # 1.37x
        },
        (2048, 2048): {
            1: C(1, 64, 4, 2048),  # 1.92x
            2: C(2, 64, 4, 2048),  # 1.76x
            4: C(4, 64, 4, 2048),  # 1.45x
        },
        (512, 2048): {
            1: C(1, 128, 4, 2048),  # 2.33x
            2: C(2, 128, 2, 2048),  # 2.25x
            4: C(4, 128, 2, 2048),  # 1.98x
        },
        # Qwen3-32B TP1 and TP2 shapes: only 1-2 tokens win at this width.
        (5120, 8192): {
            1: C(1, 128, 2, 8192),  # 1.43x
        },
        (5120, 25600): {
            1: C(1, 64, 2, 25600),  # 1.29x
        },
        (5120, 5120): {
            1: C(1, 64, 2, 5120),  # 1.43x
            2: C(2, 64, 2, 5120),  # 1.16x
        },
        (5120, 4096): {
            1: C(1, 128, 2, 4096),  # 1.39x
            2: C(2, 128, 4, 4096),  # 1.18x
        },
        (5120, 12800): {
            1: C(1, 32, 1, 12800),  # 1.32x
        },
    },
    # B300 (SM103), same shapes. Comment: speedup over the default DeepGEMM
    # linear, BF16 activation quant included (CUDA graph, cold L2).
    (10, 3): {
        (2048, 4096): {
            1: C(1, 64, 4, 4096),  # 2.21x
            2: C(2, 128, 2, 4096),  # 1.87x
            4: C(4, 64, 4, 4096),  # 1.40x
        },
        (1024, 2048): {
            1: C(1, 128, 4, 2048),  # 2.36x
            2: C(2, 128, 2, 2048),  # 2.17x
            4: C(4, 128, 2, 2048),  # 1.79x
        },
        (2048, 512): {
            1: C(1, 32, 4, 512),  # 1.74x
            2: C(2, 32, 4, 512),  # 1.73x
            4: C(4, 32, 4, 512),  # 1.57x
        },
    },
}

_compiled: dict[C, Any] = {}
_block_scales: dict[int, torch.Tensor] = {}


def get_skinny_fp8_block_gemm_config(m: int, n: int, k: int) -> C | None:
    plans = _PLANS.get(torch.cuda.get_device_capability())
    if not plans:
        return None
    plan = plans.get((n, k))
    return None if plan is None else plan.get(m)


def _compile(config: C) -> None:
    import cutlass
    import cutlass.cute as cute
    from quack.compile_utils import make_fake_tensor

    from ._cutedsl_skinny_fp8_block_gemm import CuteSkinnyFp8BlockGemm

    m, k = config.num_rows, config.static_k
    n = cute.sym_int(divisibility=128)
    kernel = CuteSkinnyFp8BlockGemm(
        out_type=cutlass.BFloat16,
        num_rows=m,
        block_size=config.block_size,
        outputs_per_block=config.outputs_per_block,
        static_k=k,
        use_pdl=True,
    )
    _compiled[config] = cute.compile(
        kernel,
        make_fake_tensor(cutlass.Float8E4M3FN, (m, k), divisibility=16),
        make_fake_tensor(cutlass.Float32, (m, k // 128), leading_dim=0),
        make_fake_tensor(cutlass.Float8E4M3FN, (n, k), divisibility=16),
        make_fake_tensor(cutlass.Float32, (cute.sym_int(), k // 128)),
        make_fake_tensor(cutlass.BFloat16, (m, n), divisibility=1),
        _stream(),
        options="--enable-tvm-ffi --ptxas-options -maxrregcount=128",
    )


def _stream():
    from cuda.bindings.driver import CUstream

    return CUstream(torch.cuda.current_stream().cuda_stream)


def block_scales_from_deepgemm_ue8m0(
    weight: torch.Tensor, packed_scale: torch.Tensor
) -> torch.Tensor:
    """(N // 128, K // 128) FP32 block scales of a weight whose scales DeepGEMM
    holds as per-row UE8M0 exponents packed four per int32 (MN-major). Cached per
    weight; first built during warmup, before CUDA graph capture."""
    key = weight.data_ptr()
    scales = _block_scales.get(key)
    if scales is None:
        n, k = weight.shape
        exps = torch.stack(
            [(packed_scale >> (8 * i)) & 0xFF for i in range(4)], dim=-1
        ).reshape(packed_scale.shape[0], -1)[:, : k // 128]
        scales = torch.exp2(exps[::128].float() - 127.0).contiguous()
        _block_scales[key] = scales
    return scales


def skinny_fp8_block_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    config: C,
) -> torch.Tensor:
    """`(a * a_scale) @ (b * b_scale).T` in bf16. a: (M, K) fp8; a_scale:
    (M, K // 128) fp32 column-major; b: (N, K) fp8; b_scale: (N // 128,
    K // 128) fp32."""
    if config not in _compiled:
        _compile(config)
    out = torch.empty((a.shape[0], b.shape[0]), dtype=torch.bfloat16, device=a.device)
    _compiled[config](a, a_scale, b, b_scale, out, _stream())
    return out
