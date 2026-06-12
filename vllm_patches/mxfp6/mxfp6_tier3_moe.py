# SPDX-License-Identifier: Apache-2.0
# [mxfp6-patch] PrismaQuant MXFP6 Tier-3 MoE orchestration (W6A8 native).
"""Fused MoE over packed MXFP6 experts via SM121 block-scaled tensor cores.

Per forward: permute tokens into per-expert contiguous blocks padded to 128
rows, quantize activations to MXFP8 (e4m3 + ue8m0 group-32, swizzled scale
layout), run the CUTLASS grouped mixed GEMM (``prismaquant_mxfp6_tier3``
extension; B operand = the SAME quark-packed fp6 bytes Tier-2 serves —
quark ``Pack_fp6`` is bit-identical to CUTLASS's dense 6-bit subbyte
packing), gated activation, second grouped GEMM, then weighted unpermute.

W6A8 CONTRACT: unlike Tier-1/Tier-2 (bit-identical W6A16 math), the
activations are quantized to MXFP8 before each expert GEMM. Quality must be
gated by the serve battery (tools/MTP) before this path is preferred.

Module-level imports are torch-only so the CPU suite can pin the pure-torch
helpers (scale swizzle, permutation/offset math); vllm and the CUDA
extension are imported lazily inside the serving entry point.

Row-padding trick: per-expert M is padded to a multiple of 128 so the
globally swizzled SFA splits at group boundaries. Padding rows are never
written (stale memory) — every consumer is row-local (group-32 quant,
GEMM rows, gated activation) and the final unpermute gathers only real
rows, so garbage (even NaN) cannot reach the output.
"""
import torch

__all__ = ["fused_experts_mxfp6_tier3", "swizzle_sf_128x4", "tier3_routing"]

SF_GROUP = 32
ROW_ALIGN = 128


def swizzle_sf_128x4(sf: torch.Tensor) -> torch.Tensor:
    """Row-major ``[R, K/32]`` ue8m0 scales -> CUTLASS Sm1xx SF layout.

    Equivalent to vLLM's ``swizzle_mxfp8_scale`` (F8_128x4): tiles of 128
    rows x 4 scale-columns stored as ``[r%32][(r//32)%4][k%4]`` with K-tiles
    fastest, M-tiles outermost. Kept torch-only here so the CPU suite can
    pin it against an index-formula reference.
    """
    R, cols = sf.shape
    num_r_tiles = (R + ROW_ALIGN - 1) // ROW_ALIGN
    num_k_tiles = (cols + 3) // 4
    padded = torch.zeros(
        (num_r_tiles * ROW_ALIGN, num_k_tiles * 4), dtype=sf.dtype,
        device=sf.device,
    )
    padded[:R, :cols] = sf
    tiled = padded.view(num_r_tiles, 4, 32, num_k_tiles, 4)
    return tiled.transpose(1, 3).contiguous().view(-1)


def tier3_routing(
    topk_ids: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Per-expert padded routing for the grouped GEMM.

    Returns (all device tensors; no host sync):
    - perm [M*topk]: pair indices sorted by expert (stable, so token order
      is preserved within an expert);
    - dest_sorted [M*topk]: destination row in the permuted activation for
      sorted position ``i`` — experts contiguous, every expert block
      starting at a multiple of ROW_ALIGN;
    - dest_row [M*topk]: the same map in pair order (for the unpermute
      gather);
    - offsets [E+1] (int64): padded per-expert row offsets;
    - m_pad_max (python int): host-computable allocation bound.
    """
    M, top_k = topk_ids.shape
    flat = topk_ids.reshape(-1).to(torch.int64)
    counts = torch.bincount(flat, minlength=num_experts)
    padded = ((counts + (ROW_ALIGN - 1)) // ROW_ALIGN) * ROW_ALIGN
    offsets = torch.zeros(
        num_experts + 1, dtype=torch.int64, device=topk_ids.device
    )
    torch.cumsum(padded, 0, out=offsets[1:])

    perm = torch.argsort(flat, stable=True)  # pairs grouped by expert
    sorted_experts = flat[perm]
    unpadded_start = torch.zeros_like(counts)
    torch.cumsum(counts[:-1], 0, out=unpadded_start[1:])
    rank = (
        torch.arange(flat.numel(), device=flat.device)
        - unpadded_start[sorted_experts]
    )
    dest_sorted = offsets[sorted_experts] + rank

    dest_row = torch.empty_like(dest_sorted)
    dest_row[perm] = dest_sorted

    n_pairs = M * top_k
    m_pad_max = n_pairs + min(num_experts, n_pairs) * (ROW_ALIGN - 1)
    m_pad_max = ((m_pad_max + ROW_ALIGN - 1) // ROW_ALIGN) * ROW_ALIGN
    return perm, dest_sorted, dest_row, offsets, m_pad_max


def fused_experts_mxfp6_tier3(
    hidden_states: torch.Tensor,
    w13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    w13_sfb: torch.Tensor,
    w2_sfb: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    apply_router_weight_on_input: bool = False,
) -> torch.Tensor:
    """Grouped W6A8 MoE forward (silu-gated experts).

    ``w13_sfb`` / ``w2_sfb`` are the load-time swizzled E8M0 weight scales
    (``swizzle_sf_128x4`` per expert, stacked [E, -1]).
    """
    import prismaquant_mxfp6_tier3 as ext
    from vllm.model_executor.layers.fused_moe.activation import (
        MoEActivation,
        apply_moe_activation,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    M, K = hidden_states.shape
    E, N1, _ = w13_packed.shape  # N1 = 2I
    inter = w2_packed.size(2) * 4 // 3
    assert N1 == 2 * inter, "tier3 requires gated (act_and_mul) experts"

    perm, dest_sorted, dest_row, offsets, m_pad_max = tier3_routing(
        topk_ids, E
    )

    # Permuted activations (padding rows intentionally left unwritten).
    a1 = torch.empty(
        m_pad_max, K, dtype=hidden_states.dtype, device=hidden_states.device
    )
    top_k = topk_ids.size(1)
    src = hidden_states.index_select(
        0, torch.div(perm, top_k, rounding_mode="floor")
    )
    a1.index_copy_(0, dest_sorted, src)

    a1_q, sfa1 = mxfp8_e4m3_quantize(a1, is_sf_swizzled_layout=True)
    d1 = torch.empty(
        m_pad_max, N1, dtype=torch.bfloat16, device=hidden_states.device
    )
    argbuf = torch.empty(
        ext.group_arg_buffer_bytes(E), dtype=torch.uint8,
        device=hidden_states.device,
    )
    ws = torch.empty(
        max(ext.gemm_workspace_bytes(E), 16), dtype=torch.uint8,
        device=hidden_states.device,
    )
    ext.grouped_gemm_mxfp8_mxfp6_e2m3(
        a1_q, sfa1, w13_packed, w13_sfb, offsets, d1, argbuf, ws
    )

    if apply_router_weight_on_input:
        # Match Tier-2/vLLM MUL_ROUTED_WEIGHT semantics: the routed weight
        # multiplies the GEMM1 OUTPUT (not the pre-quantization input).
        w_sorted = topk_weights.reshape(-1).index_select(0, perm).to(
            torch.float32
        )
        rows = d1.index_select(0, dest_sorted).to(torch.float32)
        d1.index_copy_(
            0, dest_sorted, (rows * w_sorted.unsqueeze(-1)).to(d1.dtype)
        )

    a2 = torch.empty(
        m_pad_max, inter, dtype=torch.bfloat16, device=hidden_states.device
    )
    apply_moe_activation(MoEActivation.SILU, a2, d1)

    a2_q, sfa2 = mxfp8_e4m3_quantize(a2, is_sf_swizzled_layout=True)
    d2 = torch.empty(
        m_pad_max, K, dtype=torch.bfloat16, device=hidden_states.device
    )
    ext.grouped_gemm_mxfp8_mxfp6_e2m3(
        a2_q, sfa2, w2_packed, w2_sfb, offsets, d2, argbuf, ws
    )

    gathered = d2.index_select(0, dest_row).view(M, -1, K).to(torch.float32)
    if apply_router_weight_on_input:
        out = gathered.sum(dim=1)
    else:
        out = (gathered * topk_weights.unsqueeze(-1).to(torch.float32)).sum(
            dim=1
        )
    return out.to(hidden_states.dtype)
