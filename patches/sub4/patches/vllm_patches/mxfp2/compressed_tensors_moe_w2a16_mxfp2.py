# SPDX-License-Identifier: Apache-2.0
# [mxfp2-patch] PrismaQuant spark-improvements MXFP2 serving bridge (MoE).
"""compressed-tensors W2A16 MXFP2 FusedMoE method (Tier-1 + Tier-2).

Loads PrismaQuant packed-expert MXFP2 tensors — p2_uint4 bytes
(``w13_weight_packed`` ``[E, 2I, cdiv(H,16)*4]`` / ``w2_weight_packed``
``[E, H, cdiv(I,16)*4]``, uint8) plus uint8 E8M0 group-32 scales — and serves
them one of two ways:

- **Tier-1 (default)**: dequantize the experts ONCE to the model compute
  dtype at load, then behave exactly like ``UnquantizedFusedMoEMethod``.
- **Tier-2 (``PRISMAQUANT_MXFP2_TIER2=1``)**: keep the packed bytes + E8M0
  scales resident and run the Triton inline-dequant fused-MoE kernels
  (``mxfp2_fused_moe_triton``). ~2.25 bpp expert residency (the lowest of the
  MX serve paths); the MoE GEMMs read 2-bit weights via the p2_uint4
  coalesced word load (16 codes/uint32, no straddle). The dequant math is
  bit-identical to Tier-1's (same 4-entry e1m1 codebook * power-of-two scale).

Tier-2 leaves ``moe_kernel`` None so the FusedMoE layer treats this method
like vLLM's ``CompressedTensorsWNA16MoEMethod`` (functional ``apply`` path);
``maybe_make_prepare_finalize`` / ``is_monolithic`` are pinned accordingly
(same contract as the MXFP3 Tier-2 method).

GPU-UNPROVEN: ``exportable_to_vllm=False`` in the registry until the Tier-2
kernels are GPU-validated. TP > 1 sharding of the packed ``w2`` input dim is
untested. RTN-only 2-bit collapses without a rotation (QuIP#-lite Hadamard);
the export-side rotation hook is the quality lever (see
``prismaquant/hadamard_rotation.py``).
"""
import os

import torch

from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp2_dequant import (  # noqa: E501
    BYTES_PER_WORD,
    CODES_PER_WORD,
    FP2_VARIANTS,
    OCP_MX_BLOCK_SIZE,
    dequant_mxfp2,
)
from vllm.model_executor.utils import set_weight_attrs

__all__ = ["CompressedTensorsW2A16Mxfp2MoEMethod"]

_TIER2_ENV = "PRISMAQUANT_MXFP2_TIER2"


def _tier2_enabled() -> bool:
    return os.environ.get(_TIER2_ENV, "0") == "1"


def _packed_bytes_for_k(k: int) -> int:
    return ((k + CODES_PER_WORD - 1) // CODES_PER_WORD) * BYTES_PER_WORD


class CompressedTensorsW2A16Mxfp2MoEMethod(UnquantizedFusedMoEMethod):
    """MXFP2 packed experts: Tier-1 load-time dequant or Tier-2 packed serve."""

    def __init__(self, moe: FusedMoEConfig, variant: str):
        if variant not in FP2_VARIANTS:
            raise ValueError(
                f"unsupported MXFP2 element variant {variant!r}; expected "
                f"one of {sorted(FP2_VARIANTS)}"
            )
        super().__init__(moe)
        self.variant = variant
        self.tier2 = _tier2_enabled()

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
                f"MXFP2 MoE requires hidden_size divisible by "
                f"{OCP_MX_BLOCK_SIZE}, got {hidden_size}"
            )
        if intermediate_size_per_partition % OCP_MX_BLOCK_SIZE != 0:
            raise ValueError(
                f"MXFP2 MoE requires intermediate_size_per_partition "
                f"divisible by {OCP_MX_BLOCK_SIZE}, got "
                f"{intermediate_size_per_partition}"
            )
        layer.num_experts = num_experts
        layer.params_dtype = params_dtype
        # Logical reduction dims for the two GEMMs (needed to drop the
        # p2_uint4 final-word padding at dequant time).
        layer.mxfp2_w13_k = hidden_size
        layer.mxfp2_w2_k = intermediate_size_per_partition
        w13_num_shards = 2 if self.moe.is_act_and_mul else 1

        w13_weight_packed = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                _packed_bytes_for_k(hidden_size),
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
                _packed_bytes_for_k(intermediate_size_per_partition),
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
        if self.tier2:
            # Tier-2: experts stay packed. No parent kernel setup — apply()
            # below runs the Triton inline-dequant path directly. The packed
            # params keep their storage addresses (CUDA-graph safe).
            for name in (
                "w13_weight_packed",
                "w13_weight_scale",
                "w2_weight_packed",
                "w2_weight_scale",
            ):
                param = getattr(layer, name)
                if param.stride(-1) != 1:
                    raise ValueError(
                        f"MXFP2 Tier-2 requires {name} contiguous along its "
                        f"last dim, got strides {param.stride()}"
                    )
            return

        w13 = dequant_mxfp2(
            layer.w13_weight_packed.data,
            layer.w13_weight_scale.data,
            self.variant,
            layer.params_dtype,
            k=layer.mxfp2_w13_k,
        )
        w2 = dequant_mxfp2(
            layer.w2_weight_packed.data,
            layer.w2_weight_scale.data,
            self.variant,
            layer.params_dtype,
            k=layer.mxfp2_w2_k,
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

    # --- Tier-2 layer-protocol pins (same as the MXFP3 Tier-2 method) ----
    def maybe_make_prepare_finalize(self, routing_tables=None):
        if self.tier2:
            return FusedMoEMethodBase.maybe_make_prepare_finalize(
                self, routing_tables
            )
        return super().maybe_make_prepare_finalize(routing_tables)

    @property
    def is_monolithic(self) -> bool:
        if self.tier2:
            return False
        return super().is_monolithic

    def select_gemm_impl(self, prepare_finalize, layer):
        if self.tier2:
            raise NotImplementedError(
                "MXFP2 Tier-2 does not support DP/EP all2all prepare-finalize "
                "(single-GPU serving only)"
            )
        return super().select_gemm_impl(prepare_finalize, layer)

    def apply_monolithic(self, layer, x, router_logits, input_ids=None):
        if self.tier2:
            raise RuntimeError(
                "MXFP2 Tier-2 is not a monolithic MoE method; apply() with "
                "precomputed topk is the only supported path"
            )
        return super().apply_monolithic(layer, x, router_logits, input_ids)

    def apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.tier2:
            return super().apply(
                layer,
                x,
                topk_weights,
                topk_ids,
                shared_experts,
                shared_experts_input,
            )
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp2_fused_moe_triton import (  # noqa: E501
            fused_experts_mxfp2,
        )

        return fused_experts_mxfp2(
            x,
            layer.w13_weight_packed,
            layer.w2_weight_packed,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            variant=self.variant,
            activation=layer.activation,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
        )
