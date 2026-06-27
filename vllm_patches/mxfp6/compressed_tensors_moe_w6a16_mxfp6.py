# SPDX-License-Identifier: Apache-2.0
# [mxfp6-patch] PrismaQuant spark-improvements MXFP6 serving bridge (MoE).
"""compressed-tensors W6A16 MXFP6 FusedMoE method (Tier-1 + Tier-2).

Loads PrismaQuant packed-expert MXFP6 tensors — quark ``Pack_fp6`` bytes
(``w13_weight_packed`` ``[E, 2I, H*3/4]`` / ``w2_weight_packed``
``[E, H, I*3/4]``, uint8) plus uint8 E8M0 group-32 scales — and serves them
one of two ways:

- **Tier-1 (default)**: dequantize the experts ONCE to the model compute
  dtype at load, then behave exactly like ``UnquantizedFusedMoEMethod``
  (which this class subclasses). Memory residency and throughput equal the
  BF16 model.
- **Tier-2 (``PRISMAQUANT_MXFP6_TIER2=1``)**: keep the packed bytes + E8M0
  scales resident on the GPU and run the Triton inline-dequant fused-MoE
  kernels (``mxfp6_fused_moe_triton``). ~6.5 bpp expert residency; the MoE
  GEMMs read 6-bit weights. The dequant math is bit-identical to Tier-1's
  (same exact power-of-two scaling), so output quality is unchanged up to
  GEMM accumulation order.

Tier-2 deliberately does NOT build the parent's unquantized moe_kernel
(there are no BF16 expert weights to hand it); with ``moe_kernel is None``
the FusedMoE layer treats this method like vLLM's own
``CompressedTensorsWNA16MoEMethod`` (functional ``apply`` path), which is
why ``maybe_make_prepare_finalize`` / ``is_monolithic`` are pinned below.

RESEARCH-SERVING NOTE: TP > 1 sharding of the packed ``w2`` input dim is
untested in both tiers.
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
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
    FP6_VARIANTS,
    OCP_MX_BLOCK_SIZE,
    P6_BYTES_PER_WORD,
    P6_CODES_PER_WORD,
    dequant_mxfp6,
    dequant_mxfp6_p6uint4,
)
from vllm.model_executor.utils import set_weight_attrs

__all__ = ["CompressedTensorsW6A16Mxfp6MoEMethod"]


def _p6uint4_bytes_for_k(k: int) -> int:
    return ((k + P6_CODES_PER_WORD - 1) // P6_CODES_PER_WORD) * P6_BYTES_PER_WORD

_TIER2_ENV = "PRISMAQUANT_MXFP6_TIER2"
_TIER3_ENV = "PRISMAQUANT_MXFP6_TIER3"
_TIER3_MIN_TOKENS_ENV = "PRISMAQUANT_MXFP6_TIER3_MIN_TOKENS"
# Tier-2 serves codes8 (one byte/code, 8.25 bpp, coalesced load) by default;
# the GB10 diagnostic (2026-06-13) measured the compact 3-byte gather at 6%
# of DRAM bandwidth vs 104% for the contiguous codes8 load. Force the
# compact 6.25-bpp gather only when memory-constrained.
_TIER2_COMPACT_ENV = "PRISMAQUANT_MXFP6_TIER2_COMPACT"


def _tier2_enabled() -> bool:
    return os.environ.get(_TIER2_ENV, "0") == "1"


def _tier2_codes8() -> bool:
    return os.environ.get(_TIER2_COMPACT_ENV, "0") != "1"


def _tier3_enabled() -> bool:
    return os.environ.get(_TIER3_ENV, "0") == "1"


class CompressedTensorsW6A16Mxfp6MoEMethod(UnquantizedFusedMoEMethod):
    """MXFP6 packed experts: Tier-1 load-time dequant or Tier-2 packed serve."""

    def __init__(self, moe: FusedMoEConfig, variant: str, p6uint4: bool = False):
        if variant not in FP6_VARIANTS:
            raise ValueError(
                f"unsupported MXFP6 element variant {variant!r}; expected "
                f"one of {sorted(FP6_VARIANTS)}"
            )
        super().__init__(moe)
        self.variant = variant
        # p6_uint4: the COALESCED packed layout (5 codes / uint32 word,
        # non-straddling). This is the preferred Tier-2 layout — it is 6.4 bpp
        # AND coalesced, so it never needs the codes8 widening that the quark
        # layout requires for a coalesced read. The quark layout stays the
        # Tier-1 quality path + the Tier-3 (CUTLASS reads quark bytes) path.
        self.p6uint4 = p6uint4
        # Tier-3 (native W6A8 grouped GEMM) keeps Tier-2 as the small-batch
        # path, so enabling Tier-3 implies the Tier-2 wiring.
        self.tier3 = _tier3_enabled()
        self.tier2 = _tier2_enabled() or self.tier3
        if p6uint4 and self.tier3:
            # Tier-3's CUTLASS grouped GEMM consumes the quark Pack_fp6 subbyte
            # layout, not p6_uint4. Pick one packed representation per artifact.
            raise ValueError(
                "MXFP6 p6_uint4 layout is incompatible with Tier-3 (the "
                "CUTLASS path reads quark Pack_fp6 bytes); export the "
                "quark-layout artifact for Tier-3 or unset "
                f"{_TIER3_ENV}"
            )
        # Tier-2 B-operand layout: codes8 (one byte/code, coalesced load,
        # 1.4-1.84x faster kernel) unless the compact gather is forced.
        # codes8 and Tier-3 are NON-OVERLAPPING serving modes: codes8 is the
        # decode-optimized path (codes replace the packed bytes); Tier-3 is
        # the prefill-optimized path (CUTLASS reads the quark-packed bytes,
        # Tier-2 decode uses the compact gather). Keeping both representations
        # resident would ~double the fp6 footprint, so codes8 is disabled
        # whenever Tier-3 is on — pick the mode that fits the workload.
        # codes8 is a QUARK-layout fast-load trick; p6_uint4 is already
        # coalesced, so codes8 never applies there.
        self.codes8 = (
            self.tier2 and not self.tier3 and not p6uint4 and _tier2_codes8()
        )
        # Below this token count the Tier-2 Triton path wins: the grouped
        # GEMM pads every active expert to 128 rows, so with E=256/top_k=8
        # the padding swamps real work until ~64 real rows per expert
        # (M ~ 2048). Measured 2026-06-13: threshold 256 cost -7.7% conc-4
        # TPS on p506mix; M1 spike shows ~4x over Tier-2 at 16k-token
        # chunks. Also keeps every CUDA-graph-captured batch (<=256) on the
        # bit-exact W6A16 path.
        self.tier3_min_tokens = int(
            os.environ.get(_TIER3_MIN_TOKENS_ENV, "2048")
        )
        if self.tier3:
            if variant != "fp6_e2m3":
                raise ValueError(
                    "MXFP6 Tier-3 is only instantiated for fp6_e2m3 (the "
                    f"shipped artifact variant); got {variant!r}. Unset "
                    f"{_TIER3_ENV} or use Tier-2."
                )
            try:
                import prismaquant_mxfp6_tier3  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    f"{_TIER3_ENV}=1 but the prismaquant_mxfp6_tier3 "
                    "extension is not installed (sm_121a build; see "
                    "vllm_patches/mxfp6/tier3/)"
                ) from exc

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
        # Logical reduction dims for the two GEMMs (needed to drop the
        # p6_uint4 final-word padding at dequant time, and as the kernel's
        # logical K).
        layer.mxfp6_w13_k = hidden_size
        layer.mxfp6_w2_k = intermediate_size_per_partition
        w13_num_shards = 2 if self.moe.is_act_and_mul else 1

        if self.p6uint4:
            w13_packed_cols = _p6uint4_bytes_for_k(hidden_size)
            w2_packed_cols = _p6uint4_bytes_for_k(intermediate_size_per_partition)
        else:
            w13_packed_cols = hidden_size * 3 // 4
            w2_packed_cols = intermediate_size_per_partition * 3 // 4

        w13_weight_packed = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                w13_packed_cols,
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
                w2_packed_cols,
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
                        f"MXFP6 Tier-2 requires {name} contiguous along its "
                        f"last dim, got strides {param.stride()}"
                    )
            if self.tier3:
                # Tier-3 reads the SAME packed fp6 bytes (quark Pack_fp6 ==
                # CUTLASS dense 6-bit subbyte packing); only the E8M0 weight
                # scales need the Sm1xx 128x4 swizzle, precomputed here.
                from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_tier3_moe import (  # noqa: E501
                    swizzle_sf_128x4,
                )

                for nk_name, packed in (
                    ("w13", layer.w13_weight_packed),
                    ("w2", layer.w2_weight_packed),
                ):
                    n_dim = packed.size(1)
                    k_dim = packed.size(2) * 4 // 3
                    if n_dim % 128 != 0 or k_dim % 128 != 0:
                        raise ValueError(
                            f"MXFP6 Tier-3 requires {nk_name} N/K multiples "
                            f"of 128, got N={n_dim} K={k_dim}; unset "
                            f"{_TIER3_ENV} for this artifact"
                        )
                w13_sfb = torch.stack([
                    swizzle_sf_128x4(layer.w13_weight_scale.data[e])
                    for e in range(layer.w13_weight_scale.size(0))
                ]).contiguous()
                w2_sfb = torch.stack([
                    swizzle_sf_128x4(layer.w2_weight_scale.data[e])
                    for e in range(layer.w2_weight_scale.size(0))
                ]).contiguous()
                layer.register_buffer("w13_sfb_tier3", w13_sfb)
                layer.register_buffer("w2_sfb_tier3", w2_sfb)

            if self.codes8:
                # codes8 = one uint8 per fp6 code (coalesced kernel load,
                # 16x faster than the 3-byte gather on the GB10). codes8 is
                # disabled under Tier-3 (see __init__), so the codes simply
                # replace the packed bytes for the Tier-2 decode path.
                from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
                    repack_fp6_to_codes,
                )

                layer.w13_weight_packed = torch.nn.Parameter(
                    repack_fp6_to_codes(layer.w13_weight_packed.data),
                    requires_grad=False,
                )
                layer.w2_weight_packed = torch.nn.Parameter(
                    repack_fp6_to_codes(layer.w2_weight_packed.data),
                    requires_grad=False,
                )
            return

        if self.p6uint4:
            w13 = dequant_mxfp6_p6uint4(
                layer.w13_weight_packed.data,
                layer.w13_weight_scale.data,
                self.variant,
                layer.params_dtype,
                k=layer.mxfp6_w13_k,
            )
            w2 = dequant_mxfp6_p6uint4(
                layer.w2_weight_packed.data,
                layer.w2_weight_scale.data,
                self.variant,
                layer.params_dtype,
                k=layer.mxfp6_w2_k,
            )
        else:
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

    # --- Tier-2 layer-protocol pins -------------------------------------
    # With moe_kernel left None, FusedMoE.maybe_init_modular_kernel falls
    # through to maybe_make_prepare_finalize (the parent raises there) and
    # is_monolithic falls through to the parent's experts_cls heuristic
    # (whose backend pick assumed BF16 weights). Pin both to the plain
    # functional-apply contract that vLLM's WNA16 MoE method uses.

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
                "MXFP6 Tier-2 does not support DP/EP all2all prepare-finalize "
                "(single-GPU serving only)"
            )
        return super().select_gemm_impl(prepare_finalize, layer)

    def apply_monolithic(self, layer, x, router_logits, input_ids=None):
        if self.tier2:
            raise RuntimeError(
                "MXFP6 Tier-2 is not a monolithic MoE method; apply() with "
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
        # Shared experts are handled by the MoE runner for methods without
        # an internal modular kernel (same contract as vLLM's WNA16 method).
        if (
            self.tier3
            and x.size(0) > self.tier3_min_tokens
            and layer.expert_map is None
        ):
            from vllm.model_executor.layers.fused_moe.activation import (
                MoEActivation,
            )
            from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_tier3_moe import (  # noqa: E501
                fused_experts_mxfp6_tier3,
            )

            if layer.activation == MoEActivation.SILU:
                if not getattr(self, "_tier3_dispatched", False):
                    self._tier3_dispatched = True
                    print(
                        "[mxfp6-patch] TIER3 grouped W6A8 path active "
                        f"(M={x.size(0)} > {self.tier3_min_tokens})",
                        flush=True,
                    )
                return fused_experts_mxfp6_tier3(
                    x,
                    layer.w13_weight_packed,
                    layer.w2_weight_packed,
                    layer.w13_sfb_tier3,
                    layer.w2_sfb_tier3,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    apply_router_weight_on_input=(
                        layer.apply_router_weight_on_input
                    ),
                )
            # Non-silu activations fall through to the Tier-2 kernel.

        if self.p6uint4:
            # Coalesced packed path: experts stay in the p6_uint4 layout, the
            # kernel reads uint32 words and unpacks 5 fp6 codes inline. 6.4 bpp
            # AND coalesced — the actual MXFP6 perf fix for MoE experts.
            from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_fused_moe_triton import (  # noqa: E501
                fused_experts_mxfp6_p6uint4,
            )

            return fused_experts_mxfp6_p6uint4(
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

        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_fused_moe_triton import (  # noqa: E501
            fused_experts_mxfp6,
        )

        # w{13,2}_weight_packed hold codes8 (codes8 mode) or quark-packed
        # bytes (compact / Tier-3 decode); fused_experts_mxfp6 auto-detects
        # the layout from the last-dim size.
        return fused_experts_mxfp6(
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
