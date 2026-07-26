# SPDX-License-Identifier: Apache-2.0
# [mxfp3-patch] PrismaQuant spark-improvements MXFP3 packed-3-bit serving.
"""compressed-tensors W3A16 MXFP3 dense Linear scheme (Tier-1 / Tier-2).

Loads PrismaQuant ``mxfp3-e2m0-pack-quantized`` checkpoints: p3_uint4 packed
bytes (``weight_packed``, uint8, 10 fp3 codes per uint32 word along the input
dim) plus uint8 E8M0 group scales (``weight_scale``, group_size 32).

- **Tier-1 (default)**: dequantize to the compute dtype once at load; BF16
  residency + BF16 GEMM. No special hardware beyond BF16.
- **Tier-2 (``PRISMAQUANT_MXFP3_TIER2=1``)**: keep the fp3 weights resident
  (p3_uint4, ~3.25 bpp) and dequantize inline in a Triton GEMM. The p3_uint4
  layout streams at ~86% of peak DRAM bandwidth (the spike), so unlike MXFP6
  there is no codes8 widening — the compact 3-bpp packing IS the fast load.

GPU-UNPROVEN: ``exportable_to_vllm=False`` in the registry until the Tier-2
kernels are GPU-validated. The dense Tier-2 Linear GEMM
(``mxfp3_linear_triton``) is a thin analog of the MoE kernel and is wired
here for completeness, but only the MoE Tier-2 path has a CPU-twin pin today.
"""
import os
from collections.abc import Callable
from fractions import Fraction

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_scheme import (  # noqa: E501
    CompressedTensorsScheme,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp3_dequant import (  # noqa: E501
    BYTES_PER_WORD,
    CODES_PER_WORD,
    FP3_VARIANTS,
    OCP_MX_BLOCK_SIZE,
    dequant_mxfp3,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)

__all__ = ["CompressedTensorsW3A16Mxfp3"]


def _packed_bytes_for_k(k: int) -> int:
    return ((k + CODES_PER_WORD - 1) // CODES_PER_WORD) * BYTES_PER_WORD


class CompressedTensorsW3A16Mxfp3(CompressedTensorsScheme):
    """W3A16 MXFP3: fp3 p3_uint4 packed weights, E8M0 scales, BF16 dequant."""

    def __init__(self, variant: str):
        if variant not in FP3_VARIANTS:
            raise ValueError(
                f"unsupported MXFP3 element variant {variant!r}; expected "
                f"one of {sorted(FP3_VARIANTS)}"
            )
        self.variant = variant
        # 10 codes (30 bits) span 4 bytes (one uint32 word).
        self.packed_factor = Fraction(CODES_PER_WORD, BYTES_PER_WORD)
        self.tier2 = os.environ.get("PRISMAQUANT_MXFP3_TIER2", "0") == "1"
        # Tier-2 kernel choice: CUTE DSL decode-in-register warp-MMA GEMM
        # (parity-proven vs dequant_mxfp3 + Triton; 4x packed-read bandwidth
        # at decode, >=1.3x at prefill on GB10). bf16-only; falls back to the
        # Triton kernel per-call for other activation dtypes.
        self.cutedsl = (
            self.tier2
            and os.environ.get("PRISMAQUANT_MXFP3_CUTEDSL", "0") == "1"
        )

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        if input_size_per_partition % OCP_MX_BLOCK_SIZE != 0:
            raise ValueError(
                f"MXFP3 requires input_size_per_partition divisible by "
                f"{OCP_MX_BLOCK_SIZE}, got {input_size_per_partition}"
            )
        output_size_per_partition = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.params_dtype = params_dtype

        weight_packed = PackedvLLMParameter(
            data=torch.empty(
                output_size_per_partition,
                _packed_bytes_for_k(input_size_per_partition),
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=self.packed_factor,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_packed", weight_packed)

        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // OCP_MX_BLOCK_SIZE,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.tier2:
            # Keep fp3 weights resident (p3_uint4 already coalesces, no
            # codes8 widening). Pin contiguity for the wide word load.
            if layer.weight_packed.stride(-1) != 1:
                layer.weight_packed = torch.nn.Parameter(
                    layer.weight_packed.data.contiguous(), requires_grad=False
                )
            return

        weight = dequant_mxfp3(
            layer.weight_packed.data,
            layer.weight_scale.data,
            self.variant,
            layer.params_dtype,
            k=layer.input_size_per_partition,
        )
        del layer.weight_packed
        del layer.weight_scale
        layer.weight = torch.nn.Parameter(weight, requires_grad=False)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.tier2:
            if self.cutedsl and x.dtype == torch.bfloat16:
                from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp3_linear_cutedsl import (  # noqa: E501
                    fused_mxfp3_linear_cutedsl,
                )

                return fused_mxfp3_linear_cutedsl(
                    x,
                    layer.weight_packed,
                    layer.weight_scale,
                    self.variant,
                    k=layer.input_size_per_partition,
                    bias=bias,
                )
            from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp3_linear_triton import (  # noqa: E501
                fused_mxfp3_linear,
            )

            return fused_mxfp3_linear(
                x,
                layer.weight_packed,
                layer.weight_scale,
                self.variant,
                k=layer.input_size_per_partition,
                bias=bias,
            )
        return F.linear(x, layer.weight, bias)
