# SPDX-License-Identifier: Apache-2.0
# [mxfp6-patch] PrismaQuant spark-improvements MXFP6 Tier-1 bridge.
"""compressed-tensors W6A16 MXFP6 dense Linear scheme (Tier-1 / Tier-2).

Loads PrismaQuant ``mxfp6-e3m2-pack-quantized`` / ``mxfp6-e2m3-pack-quantized``
checkpoints: quark ``Pack_fp6`` packed bytes (``weight_packed``, uint8,
4 fp6 codes per 3 bytes along the input dim) plus uint8 E8M0 group scales
(``weight_scale``, group_size 32).

- **Tier-1 (default)**: dequantize to the compute dtype once at load; BF16
  residency + BF16 GEMM.
- **Tier-2 (``PRISMAQUANT_MXFP6_TIER2=1``)**: keep the fp6 weights resident
  (codes8, one byte/code, coalesced load) and dequantize inline in a Triton
  GEMM (``mxfp6_linear_triton``). This is the dense-model analogue of the
  FusedMoE Tier-2 path, so dense models (e.g. Qwen3.6-27B) get the same
  packed-residency + inline-dequant serving as MoE models. Bit-identical
  weight math to Tier-1.

The on-disk layout is selected by the compressed-tensors ``format`` string:

- ``mxfp6-{e3m2,e2m3}-pack-quantized`` — quark ``Pack_fp6`` (4 codes / 3
  bytes, straddling). Tier-1 quality path; Tier-2 must widen to ``codes8``
  (8 bpp) to read coalesced, defeating the size win.
- ``mxfp6-{e3m2,e2m3}-p6uint4-pack-quantized`` — the COALESCED p6_uint4 layout
  (5 codes / uint32 word, ``[N, ceil(K/5)*4]`` bytes, non-straddling). Tier-2
  reads flat uint32 words and unpacks inline (6.4 bpp AND coalesced), so the
  dense W6A16 packed path is finally a real size+bandwidth win, not a Tier-1
  fallback (docs/gb10-lowbit-sparse-optimization.md §2). p6_uint4 is the
  preferred packed/Tier-2 layout; the quark layout stays the Tier-1 fallback.
"""
import os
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
    P6_BYTES_PER_WORD,
    P6_CODES_PER_WORD,
    dequant_mxfp6,
    dequant_mxfp6_p6uint4,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)

__all__ = ["CompressedTensorsW6A16Mxfp6"]


def _p6uint4_bytes_for_k(k: int) -> int:
    return ((k + P6_CODES_PER_WORD - 1) // P6_CODES_PER_WORD) * P6_BYTES_PER_WORD


class CompressedTensorsW6A16Mxfp6(CompressedTensorsScheme):
    """W6A16 MXFP6: fp6 packed weights, E8M0 scales, BF16 dequant GEMM.

    ``p6uint4`` selects the on-disk weight layout: False = quark ``Pack_fp6``
    (4 codes / 3 bytes), True = the coalesced p6_uint4 layout (5 codes / uint32
    word). p6_uint4 is the preferred packed/Tier-2 path; quark stays the Tier-1
    quality-validation fallback.
    """

    def __init__(self, variant: str, p6uint4: bool = False):
        if variant not in FP6_VARIANTS:
            raise ValueError(
                f"unsupported MXFP6 element variant {variant!r}; expected "
                f"one of {sorted(FP6_VARIANTS)}"
            )
        self.variant = variant
        self.p6uint4 = p6uint4
        if p6uint4:
            # 10 codes (60 bits) span 8 bytes (two uint32 words); == 5/4.
            self.packed_factor = Fraction(P6_CODES_PER_WORD, P6_BYTES_PER_WORD)
        else:
            # quark convention: 8 codes span 6 bytes (== 4 codes per 3 bytes).
            self.packed_factor = Fraction(8, 6)
        self.tier2 = os.environ.get("PRISMAQUANT_MXFP6_TIER2", "0") == "1"
        # codes8 is the fast Tier-2 load layout for the QUARK layout unless the
        # compact gather is forced (shared knob with the MoE path). The
        # p6_uint4 layout is already coalesced, so it never widens to codes8.
        self.codes8 = (
            self.tier2
            and not p6uint4
            and (os.environ.get("PRISMAQUANT_MXFP6_TIER2_COMPACT", "0") != "1")
        )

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

        if self.p6uint4:
            packed_cols = _p6uint4_bytes_for_k(input_size_per_partition)
        else:
            packed_cols = input_size_per_partition * 3 // 4
        weight_packed = PackedvLLMParameter(
            data=torch.empty(
                output_size_per_partition,
                packed_cols,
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
            # Keep fp6 weights resident; the Triton GEMM dequants inline. The
            # p6_uint4 layout is already coalesced (no codes8 widening); the
            # quark layout widens to codes8 by default to read coalesced.
            if self.codes8:
                from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
                    repack_fp6_to_codes,
                )

                codes = repack_fp6_to_codes(layer.weight_packed.data)
                layer.weight_packed = torch.nn.Parameter(
                    codes, requires_grad=False
                )
            # weight_packed (p6_uint4 / codes8 / compact) + weight_scale stay
            # resident; the kernel reads them directly. Pin contiguity.
            if layer.weight_packed.stride(-1) != 1:
                layer.weight_packed = torch.nn.Parameter(
                    layer.weight_packed.data.contiguous(), requires_grad=False
                )
            return

        if self.p6uint4:
            weight = dequant_mxfp6_p6uint4(
                layer.weight_packed.data,
                layer.weight_scale.data,
                self.variant,
                layer.params_dtype,
                k=layer.input_size_per_partition,
            )
        else:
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
        if self.tier2:
            if self.p6uint4:
                from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_linear_triton import (  # noqa: E501
                    fused_mxfp6_linear_p6uint4,
                )

                return fused_mxfp6_linear_p6uint4(
                    x,
                    layer.weight_packed,
                    layer.weight_scale,
                    self.variant,
                    k=layer.input_size_per_partition,
                    bias=bias,
                )
            from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_linear_triton import (  # noqa: E501
                fused_mxfp6_linear,
            )

            return fused_mxfp6_linear(
                x,
                layer.weight_packed,
                layer.weight_scale,
                self.variant,
                bias=bias,
            )
        return F.linear(x, layer.weight, bias)
