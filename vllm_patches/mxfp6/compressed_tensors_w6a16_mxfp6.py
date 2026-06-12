# SPDX-License-Identifier: Apache-2.0
# [mxfp6-patch] PrismaQuant spark-improvements MXFP6 Tier-1 bridge.
"""compressed-tensors W6A16 MXFP6 scheme (Tier-1 dequant bridge).

Loads PrismaQuant ``mxfp6-e3m2-pack-quantized`` / ``mxfp6-e2m3-pack-quantized``
checkpoints: quark ``Pack_fp6`` packed bytes (``weight_packed``, uint8,
4 fp6 codes per 3 bytes along the input dim) plus uint8 E8M0 group scales
(``weight_scale``, group_size 32). Weights are dequantized ONCE to the model
compute dtype in ``process_weights_after_loading``; GEMM runs in BF16.

RESEARCH-SERVING ONLY: memory residency and throughput equal the BF16 model.
This bridge exists to validate MXFP6 quality through the real serving stack;
a CUTLASS fp6 GEMM is pending upstream. Do not make it a production default.
"""
from collections.abc import Callable
from fractions import Fraction

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_scheme import (  # noqa: E501
    CompressedTensorsScheme,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
    FP6_VARIANTS,
    OCP_MX_BLOCK_SIZE,
    dequant_mxfp6,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)

__all__ = ["CompressedTensorsW6A16Mxfp6"]


class CompressedTensorsW6A16Mxfp6(CompressedTensorsScheme):
    """W6A16 MXFP6: fp6 packed weights, E8M0 scales, BF16 dequant GEMM."""

    def __init__(self, variant: str):
        if variant not in FP6_VARIANTS:
            raise ValueError(
                f"unsupported MXFP6 element variant {variant!r}; expected "
                f"one of {sorted(FP6_VARIANTS)}"
            )
        self.variant = variant
        # quark convention: 8 codes span 6 bytes (== 4 codes per 3 bytes).
        self.packed_factor = Fraction(8, 6)

    @classmethod
    def get_min_capability(cls) -> int:
        # Dequant->BF16 GEMM has no special hardware requirement beyond BF16.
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
                f"MXFP6 requires input_size_per_partition divisible by "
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
                input_size_per_partition * 3 // 4,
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
        weight = dequant_mxfp6(
            layer.weight_packed.data,
            layer.weight_scale.data,
            self.variant,
            layer.params_dtype,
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
        return F.linear(x, layer.weight, bias)
