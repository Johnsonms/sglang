"""SM100 NVFP4 dense MLP front half through one QuACK GEMM.

With the SiLU+FP4 fusion on, an NVFP4 ``Qwen2MLP`` runs gate_up as FlashInfer ``mm_fp4``
(bf16 out), then ``silu_and_mul_scaled_nvfp4_experts_quantize``, then a scale re-layout,
and hands ``(fp4, scale)`` to ``down_proj``. Here one QuACK ``gemm_act`` applies SwiGLU to
the fp32 accumulator and writes the NVFP4 down_proj input and its scales in the epilogue.

The only extra memory is a copy of the gate_up weight scales in the row order that
``concat_layout=("B",)`` needs (N*K/16 bytes per layer), built at weight load time.
"""

from __future__ import annotations

from typing import Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_utils.forward_batch import peek_forward_batch
from sglang.srt.runtime_context import get_forward
from sglang.srt.utils import print_info_once


def maybe_enable_quack_nvfp4_gated(mlp: torch.nn.Module) -> None:
    """Call after maybe_enable_silu_fp4_quant_fusion: reuses its down_proj opt-in."""
    if not (
        envs.SGLANG_USE_QUACK_NVFP4_GATED_GEMM.get()
        and mlp._enable_silu_fp4_quant_fusion
    ):
        return
    from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4LinearMethod
    from sglang.srt.utils import get_device_capability

    # compressed-tensors NVFP4 keeps its scales elsewhere; not wired here.
    if not isinstance(mlp.gate_up_proj.quant_method, ModelOptFp4LinearMethod):
        return
    backend = get_fp4_gemm_runner_backend()
    # trtllm shuffles the weight rows; the QuACK operand needs the plain layout.
    if not (
        backend.is_flashinfer_cutedsl()
        or backend.is_flashinfer_cutlass()
        or backend.is_flashinfer_cudnn()
    ):
        return
    if get_device_capability()[0] != 10:
        return
    # concat_layout=("B",) interleaves gate/up in 128-row blocks.
    if mlp.gate_up_proj.output_size_per_partition % 256 != 0:
        return
    impl = envs.SGLANG_NVFP4_GATED_GEMM_IMPL.get()
    # sglang_fused: gated like quack, keeps both weight copies.
    # sglang_fused_all: every batch (decode too), frees the unfused weight, as DeepSeek does.
    if impl not in ("quack", "sglang_fused", "sglang_fused_all"):
        raise ValueError(f"Unknown SGLANG_NVFP4_GATED_GEMM_IMPL={impl!r}")
    mlp._quack_nvfp4_gated_min_tokens = (
        envs.SGLANG_QUACK_NVFP4_GATED_GEMM_MIN_TOKENS.get()
    )
    mlp._nvfp4_gated_impl = impl
    # Read by ModelOptFp4LinearMethod.process_weights_after_loading.
    if impl == "quack":
        mlp.gate_up_proj._interleave_for_quack_gated = True
    else:
        mlp.gate_up_proj._interleave_for_swiglu_fusion = True
        mlp.gate_up_proj._keep_unfused_weight = impl == "sglang_fused"
    print_info_once(
        f"Enabled NVFP4 gated GEMM ({impl}) for dense MLP prefill, "
        f"min_tokens={mlp._quack_nvfp4_gated_min_tokens}."
    )


def build_quack_gated_weight_scale(layer: torch.nn.Module) -> torch.Tensor:
    """gate_up scales re-ordered for ``concat_layout=("B",)``, as (n/128, k/64, 32, 4, 4)."""
    from quack.blockscaled import interleave_gated_scale

    n, k_bytes = layer.weight.shape
    sf = layer.weight_scale_interleaved.view(torch.uint8).reshape(n // 128, -1, 32, 4, 4)
    return interleave_gated_scale(sf, n, 2 * k_bytes // 16)


def _is_prefill_forward() -> bool:
    # Same mechanism as DualGemm's QuACK prefill gate: the prefill graph runner publishes
    # its batch around capture and replay, so capture records this path; decode capture
    # publishes none and records today's path.
    from sglang.srt.model_executor.forward_mode import ForwardMode

    forward_batch = peek_forward_batch() or get_forward().forward_batch
    if forward_batch is None:
        return False
    # DP attention may relabel a padded decode batch as extend; those rows are decode.
    return forward_batch.logical_forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)


def can_run_quack_nvfp4_gated(mlp: torch.nn.Module, x: torch.Tensor) -> bool:
    if mlp._quack_nvfp4_gated_min_tokens is None:
        return False
    if x.dim() != 2 or x.dtype != torch.bfloat16:
        return False
    if mlp._nvfp4_gated_impl == "sglang_fused_all":
        return True  # the unfused weight is gone; no fallback exists
    if x.shape[0] < mlp._quack_nvfp4_gated_min_tokens:
        return False
    if torch.compiler.is_compiling() or not _is_prefill_forward():
        return False
    gate_up = mlp.gate_up_proj
    return (
        not get_forward().sp_active
        and not hasattr(mlp.down_proj, "base_layer")  # LoRA reads the activation
        and gate_up.weights_padding_cols == 0
        and gate_up.output_size_per_partition == gate_up.weight.shape[0]
    )


def _weight_operand(mlp: torch.nn.Module):
    # Views only: weight and weight_scale_quack_gated are final after weight loading.
    from quack.blockscaled.operand import BlockScaledOperand

    gate_up = mlp.gate_up_proj
    return BlockScaledOperand.from_parts(
        gate_up.weight.view(torch.float4_e2m1fn_x2),
        gate_up.weight_scale_quack_gated,
        "nvfp4",
    ).mT


def quack_nvfp4_gated(
    mlp: torch.nn.Module, x: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(fp4 uint8 [M, I/2], swizzled scale uint8 [ceil(M/128)*128, I/16])``,
    the tuple ``down_proj`` accepts when ``_accepts_prequantized_fp4`` is set."""
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.gemm_interface import gemm_act

    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

    gate_up = mlp.gate_up_proj
    if mlp._down_input_scale_inv_1d is None:
        mlp._down_input_scale_inv_1d = mlp.down_proj.input_scale_inv.reshape(1)
    if mlp._nvfp4_gated_impl != "quack":
        return _sglang_fused(mlp, x)
    m = x.shape[0]
    x_fp4, x_sf = fp4_quantize(x, gate_up.input_scale_inv)
    # FlashInfer's swizzled scale is QuACK's (rm, rk, 32, 4, 4) layout, flattened.
    a = BlockScaledOperand(
        qdata=x_fp4.view(torch.float4_e2m1fn_x2),
        scale=x_sf.view(torch.uint8).reshape(-(-m // 128), -1, 32, 4, 4),
        format="nvfp4",
    )
    _, h = gemm_act(
        a,
        _weight_operand(mlp),
        activation="swiglu",
        alpha=gate_up.alpha,
        store_preact=False,
        postact_dtype="nvfp4",
        postact_sfd_norm_const=mlp._down_input_scale_inv_1d,
        concat_layout=("B",),
        tuned=False,
    )
    rows = h.scale.shape[0] * 128
    return h.qdata.view(torch.uint8), h.scale.view(torch.uint8).reshape(rows, -1)


def _sglang_fused(mlp: torch.nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # Called as DeepseekV2MLP calls it for NVFP4 shared experts.
    from sglang.kernels.ops.gemm.nvfp4_gemm_swiglu_nvfp4_quant import (
        nvfp4_gemm_swiglu_nvfp4_quant,
    )
    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

    gate_up = mlp.gate_up_proj
    x_fp4, x_scale = fp4_quantize(x, gate_up.input_scale_inv, enable_pdl=True)
    out_fp4, out_scale = nvfp4_gemm_swiglu_nvfp4_quant(
        x_fp4,
        x_scale,
        gate_up.weight_swiglu_interleaved,
        gate_up.weight_scale_swiglu_interleaved,
        gate_up.alpha,
        mlp._down_input_scale_inv_1d,
        enable_pdl=True,
    )
    return out_fp4, out_scale
