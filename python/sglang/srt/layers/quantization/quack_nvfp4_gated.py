"""SM100 NVFP4 dense MLP front half through one QuACK GEMM.

With the SiLU+FP4 fusion on, an NVFP4 ``Qwen2MLP`` runs gate_up as FlashInfer ``mm_fp4``
(bf16 out), then ``silu_and_mul_scaled_nvfp4_experts_quantize``, then a scale re-layout,
and hands ``(fp4, scale)`` to ``down_proj``. Here one QuACK ``gemm_act`` applies SwiGLU to
the fp32 accumulator and writes the NVFP4 down_proj input and its scales in the epilogue.

The only extra memory is a copy of the gate_up weight scales in the row order that
``concat_layout=("B",)`` needs (N*K/16 bytes per layer), built once on first use.
"""

from __future__ import annotations

from typing import Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_forward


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
    mlp._quack_nvfp4_gated_min_tokens = (
        envs.SGLANG_QUACK_NVFP4_GATED_GEMM_MIN_TOKENS.get()
    )


def can_run_quack_nvfp4_gated(mlp: torch.nn.Module, x: torch.Tensor, forward_batch) -> bool:
    if mlp._quack_nvfp4_gated_min_tokens is None:
        return False
    if forward_batch is None or x.dim() != 2 or x.dtype != torch.bfloat16:
        return False
    if x.shape[0] < mlp._quack_nvfp4_gated_min_tokens:
        return False
    mode = forward_batch.forward_mode
    if not (mode.is_extend() or mode.is_mixed()):
        return False
    if torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling():
        return False
    gate_up = mlp.gate_up_proj
    return (
        not get_forward().sp_active
        and not hasattr(mlp.down_proj, "base_layer")  # LoRA reads the activation
        and gate_up.weights_padding_cols == 0
        and gate_up.output_size_per_partition == gate_up.weight.shape[0]
        # concat_layout=("B",) interleaves gate/up in 128-row blocks.
        and gate_up.weight.shape[0] % 256 == 0
    )


def _weight_operand(mlp: torch.nn.Module):
    # Final only after weight loading, hence lazy.
    if mlp._quack_nvfp4_gated_weight is None:
        from quack.blockscaled import interleave_gated_scale
        from quack.blockscaled.operand import BlockScaledOperand

        gate_up = mlp.gate_up_proj
        n, k_bytes = gate_up.weight.shape
        sf = gate_up.weight_scale_interleaved.view(torch.uint8)
        sf = sf.reshape(n // 128, -1, 32, 4, 4)
        mlp._quack_nvfp4_gated_weight = BlockScaledOperand.from_parts(
            gate_up.weight.view(torch.float4_e2m1fn_x2),
            interleave_gated_scale(sf, n, 2 * k_bytes // 16),
            "nvfp4",
        ).mT
    return mlp._quack_nvfp4_gated_weight


def quack_nvfp4_gated(
    mlp: torch.nn.Module, x: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(fp4 uint8 [M, I/2], swizzled scale uint8 [ceil(M/128)*128, I/16])``,
    the tuple ``down_proj`` accepts when ``_accepts_prequantized_fp4`` is set."""
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.gemm_interface import gemm_act

    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

    gate_up = mlp.gate_up_proj
    m = x.shape[0]
    x_fp4, x_sf = fp4_quantize(x, gate_up.input_scale_inv)
    # FlashInfer's swizzled scale is QuACK's (rm, rk, 32, 4, 4) layout, flattened.
    a = BlockScaledOperand(
        qdata=x_fp4.view(torch.float4_e2m1fn_x2),
        scale=x_sf.view(torch.uint8).reshape(-(-m // 128), -1, 32, 4, 4),
        format="nvfp4",
    )
    if mlp._down_input_scale_inv_1d is None:
        mlp._down_input_scale_inv_1d = mlp.down_proj.input_scale_inv.reshape(1)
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
