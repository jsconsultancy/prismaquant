# SPDX-License-Identifier: Apache-2.0
# [bin1-patch] PrismaQuant spark-improvements BIN1 packed-1-bit serving.
"""compressed-tensors W1A16 BIN1 dense Linear scheme (Tier-1 / Tier-2).

Loads PrismaQuant ``bin1-sign-pack-quantized`` checkpoints: bin1 packed bytes
(``weight_packed``, uint8, 8 sign-bit codes per byte LSB-first along the input
dim) plus a CONTINUOUS fp16 group magnitude (``weight_scale``, group_size 32).

UNLIKE the MXFP{2,3} paths the scale is a plain fp16 float (the group mean|w|,
BitNet-b1's L2-optimal magnitude), NOT a uint8 E8M0 byte — so the decode is a
plain multiply, no exp2.

- **Tier-1 (default)**: dequantize to the compute dtype once at load; BF16
  residency + BF16 GEMM.
- **Tier-2 (``PRISMAQUANT_BIN1_TIER2=1``)**: keep the 1-bit weights resident
  (~1.5 bpp) and dequantize inline in a Triton GEMM.

GPU-UNPROVEN: ``exportable_to_vllm=False`` in the registry until the Tier-2
kernels are GPU-validated AND the quality gate passes (1-bit is the most
aggressive tier; only the most robust / REAP-eligible experts should carry it).
"""
import os
from collections.abc import Callable
from fractions import Fraction

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_scheme import (  # noqa: E501
    CompressedTensorsScheme,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.bin1_dequant import (  # noqa: E501
    CODES_PER_BYTE,
    OCP_MX_BLOCK_SIZE,
    dequant_bin1,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)

__all__ = ["CompressedTensorsW1A16Bin1"]


def _packed_bytes_for_k(k: int) -> int:
    return (k + CODES_PER_BYTE - 1) // CODES_PER_BYTE


class CompressedTensorsW1A16Bin1(CompressedTensorsScheme):
    """W1A16 BIN1: sign-bit packed weights, continuous fp16 scale, BF16 dequant."""

    def __init__(self, variant: str = "bin1"):
        if variant != "bin1":
            raise ValueError(
                f"unsupported BIN1 element variant {variant!r}; expected 'bin1'"
            )
        self.variant = variant
        # 8 codes span 1 byte.
        self.packed_factor = Fraction(CODES_PER_BYTE, 1)
        self.tier2 = os.environ.get("PRISMAQUANT_BIN1_TIER2", "0") == "1"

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
                f"BIN1 requires input_size_per_partition divisible by "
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

        # Continuous fp16 group magnitude (NOT uint8 E8M0).
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // OCP_MX_BLOCK_SIZE,
                dtype=torch.float16,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.tier2:
            if layer.weight_packed.stride(-1) != 1:
                layer.weight_packed = torch.nn.Parameter(
                    layer.weight_packed.data.contiguous(), requires_grad=False
                )
            return

        weight = dequant_bin1(
            layer.weight_packed.data,
            layer.weight_scale.data,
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
            from vllm.model_executor.layers.quantization.compressed_tensors.schemes.bin1_linear_triton import (  # noqa: E501
                fused_bin1_linear,
            )

            return fused_bin1_linear(
                x,
                layer.weight_packed,
                layer.weight_scale,
                k=layer.input_size_per_partition,
                bias=bias,
            )
        return F.linear(x, layer.weight, bias)
