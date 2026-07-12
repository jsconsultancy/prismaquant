# SPDX-License-Identifier: Apache-2.0
# [mxfp2-patch] PrismaQuant spark-improvements MXFP2 packed-2-bit serving.
"""compressed-tensors W2A16 MXFP2 dense Linear scheme (Tier-1 / Tier-2).

Loads PrismaQuant ``mxfp2-e1m1-pack-quantized`` checkpoints: p2_uint4 packed
bytes (``weight_packed``, uint8, 16 fp2 codes per uint32 word along the input
dim) plus uint8 E8M0 group scales (``weight_scale``, group_size 32).

- **Tier-1 (default)**: dequantize to the compute dtype once at load; BF16
  residency + BF16 GEMM. No special hardware beyond BF16.
- **Tier-2 (``PRISMAQUANT_MXFP2_TIER2=1``)**: keep the fp2 weights resident
  (p2_uint4, ~2.25 bpp) and dequantize inline in a Triton GEMM. The p2_uint4
  layout (16 codes/uint32, 2*16 == 32 fills the word exactly, no straddle) is
  the p3_uint4 coalescing property one width down, so the compact 2-bpp
  packing IS the fast load.

GPU-UNPROVEN: ``exportable_to_vllm=False`` in the registry until the Tier-2
kernels are GPU-validated. The dense Tier-2 Linear GEMM
(``mxfp2_linear_triton``) is a thin analog of the MoE kernel and is wired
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
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp2_dequant import (  # noqa: E501
    BYTES_PER_WORD,
    CODES_PER_WORD,
    FP2_VARIANTS,
    OCP_MX_BLOCK_SIZE,
    dequant_mxfp2,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)

__all__ = ["CompressedTensorsW2A16Mxfp2"]


def _packed_bytes_for_k(k: int) -> int:
    return ((k + CODES_PER_WORD - 1) // CODES_PER_WORD) * BYTES_PER_WORD


class CompressedTensorsW2A16Mxfp2(CompressedTensorsScheme):
    """W2A16 MXFP2: fp2 p2_uint4 packed weights, E8M0 scales, BF16 dequant."""

    def __init__(self, variant: str):
        if variant not in FP2_VARIANTS:
            raise ValueError(
                f"unsupported MXFP2 element variant {variant!r}; expected "
                f"one of {sorted(FP2_VARIANTS)}"
            )
        self.variant = variant
        # 16 codes (32 bits) span 4 bytes (one uint32 word).
        self.packed_factor = Fraction(CODES_PER_WORD, BYTES_PER_WORD)
        self.tier2 = os.environ.get("PRISMAQUANT_MXFP2_TIER2", "0") == "1"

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
                f"MXFP2 requires input_size_per_partition divisible by "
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
            # Keep fp2 weights resident (p2_uint4 already coalesces, no
            # codes8 widening). Pin contiguity for the wide word load.
            if layer.weight_packed.stride(-1) != 1:
                layer.weight_packed = torch.nn.Parameter(
                    layer.weight_packed.data.contiguous(), requires_grad=False
                )
            return

        weight = dequant_mxfp2(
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
            from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp2_linear_triton import (  # noqa: E501
                fused_mxfp2_linear,
            )

            return fused_mxfp2_linear(
                x,
                layer.weight_packed,
                layer.weight_scale,
                self.variant,
                k=layer.input_size_per_partition,
                bias=bias,
            )
        return F.linear(x, layer.weight, bias)
