# SPDX-License-Identifier: Apache-2.0
# [mxfp6-patch] PrismaQuant spark-improvements MXFP6 Tier-1 bridge (MoE).
"""compressed-tensors W6A16 MXFP6 FusedMoE method (Tier-1 dequant bridge).

Loads PrismaQuant packed-expert MXFP6 tensors — quark ``Pack_fp6`` bytes
(``w13_weight_packed`` ``[E, 2I, H*3/4]`` / ``w2_weight_packed``
``[E, H, I*3/4]``, uint8) plus uint8 E8M0 group-32 scales — dequantizes the
experts ONCE to the model compute dtype, then behaves exactly like
``UnquantizedFusedMoEMethod`` (which this class subclasses): kernel
selection, quant config, apply paths are all inherited unchanged.

RESEARCH-SERVING ONLY: expert residency and throughput equal the BF16
model. TP > 1 sharding of the packed ``w2`` input dim is untested.
"""
import torch

from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
    FP6_VARIANTS,
    OCP_MX_BLOCK_SIZE,
    dequant_mxfp6,
)
from vllm.model_executor.utils import set_weight_attrs

__all__ = ["CompressedTensorsW6A16Mxfp6MoEMethod"]


class CompressedTensorsW6A16Mxfp6MoEMethod(UnquantizedFusedMoEMethod):
    """MXFP6 packed experts -> load-time dequant -> unquantized MoE."""

    def __init__(self, moe: FusedMoEConfig, variant: str):
        if variant not in FP6_VARIANTS:
            raise ValueError(
                f"unsupported MXFP6 element variant {variant!r}; expected "
                f"one of {sorted(FP6_VARIANTS)}"
            )
        super().__init__(moe)
        self.variant = variant

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if hidden_size % OCP_MX_BLOCK_SIZE != 0:
            raise ValueError(
                f"MXFP6 MoE requires hidden_size divisible by "
                f"{OCP_MX_BLOCK_SIZE}, got {hidden_size}"
            )
        if intermediate_size_per_partition % OCP_MX_BLOCK_SIZE != 0:
            raise ValueError(
                f"MXFP6 MoE requires intermediate_size_per_partition "
                f"divisible by {OCP_MX_BLOCK_SIZE}, got "
                f"{intermediate_size_per_partition}"
            )
        layer.num_experts = num_experts
        layer.params_dtype = params_dtype
        w13_num_shards = 2 if self.moe.is_act_and_mul else 1

        w13_weight_packed = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size * 3 // 4,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_packed", w13_weight_packed)
        set_weight_attrs(w13_weight_packed, extra_weight_attrs)

        w2_weight_packed = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition * 3 // 4,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_packed", w2_weight_packed)
        set_weight_attrs(w2_weight_packed, extra_weight_attrs)

        w13_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size // OCP_MX_BLOCK_SIZE,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.GROUP.value}
        )
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)

        w2_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // OCP_MX_BLOCK_SIZE,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w13 = dequant_mxfp6(
            layer.w13_weight_packed.data,
            layer.w13_weight_scale.data,
            self.variant,
            layer.params_dtype,
        )
        w2 = dequant_mxfp6(
            layer.w2_weight_packed.data,
            layer.w2_weight_scale.data,
            self.variant,
            layer.params_dtype,
        )
        del layer.w13_weight_packed
        del layer.w13_weight_scale
        del layer.w2_weight_packed
        del layer.w2_weight_scale
        layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        # From here the layer is indistinguishable from a BF16 checkpoint
        # load; the parent owns kernel setup and all apply paths.
        super().process_weights_after_loading(layer)
