"""NVFP4 2:4-structured-sparse export/render codec (GB10 sm_121a).

Structured 2:4 sparsity on NVFP4 weights: in every contiguous group of 4
elements along K (the reduction/input dim) keep the 2 largest-magnitude and
zero the other 2, then NVFP4-quantize the survivors. On GB10 the native
`mxf4nvf4` sparse MMA (`mma.sp::ordered_metadata ... block_scale`,
m16n8k128) runs at ~1 PFLOP vs ~511 TFLOPS dense (2x).

Honest bit/byte accounting (NVFP4 group-16, fp8 scale):
  dense  NVFP4 = 4.0 (weight) + 0.5 (fp8 scale/16) = ~4.5 bpp
  2:4    NVFP4 = 2.0 (half the weights) + 1.0 (2:4 index meta, 4b/group-of-4)
                 + 0.5 (scale) = ~3.5 bpp
So the *decode* (DRAM-bandwidth-bound) win is the weight+meta byte ratio
~3.0/4.0 -> ~1.25-1.3x, and the *prefill* (compute) win is the 2x sparse MMA.
50% structured pruning is lossy for PTQ, so the allocator should assign this
ONLY to the least-sensitive Linears (KL-guarded), dense NVFP4/FP8/BF16 else.

This module is the EXPORT/render reference (CPU, GPU-independent):
  * nvfp4_2of4_qdq()      -> dequant view for allocator render-cost + KL
  * prune_2of4()          -> structural mask
  * pack/unpack_2of4_metadata() -> reference 2:4 index layout (the GPU
                                   mma.sp kernel pins the exact bit order)
The sparse serving kernel + on-disk weight packing are GPU-side (deferred to
the DGX; build with -gencode=arch=compute_121a,code=sm_121a, CUDA 13).
"""
from __future__ import annotations

import torch

# fp4_e2m1 element grid (matches format_registry._e2m1_codebook).
_FP4_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_MAX = 6.0


def _fp4_codebook(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    signed = sorted({0.0, *_FP4_E2M1_POS, *[-v for v in _FP4_E2M1_POS[1:]]})
    return torch.tensor(signed, device=device, dtype=dtype)


def prune_2of4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the 2 largest-|.| of each contiguous group of 4 along the last dim.

    Returns ``(pruned, mask)`` where ``mask`` is a bool tensor (True == kept)
    shaped like ``w``. The last dim must be divisible by 4.
    """
    k = int(w.shape[-1])
    if k % 4 != 0:
        raise ValueError(f"2:4 sparsity needs last dim % 4 == 0, got {k}")
    lead = w.shape[:-1]
    g = w.reshape(*lead, k // 4, 4)
    keep_idx = g.abs().topk(2, dim=-1).indices                # (..., k/4, 2)
    mask_g = torch.zeros_like(g, dtype=torch.bool)
    mask_g.scatter_(-1, keep_idx, True)
    pruned = torch.where(mask_g, g, torch.zeros_like(g))
    return pruned.reshape(*lead, k), mask_g.reshape(*lead, k)


def _nvfp4_rtn(w: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """Per-group-16 NVFP4 RTN (max-abs fp8-continuous scale, round to fp4 grid).

    Structural zeros map to the 0 codebook entry and stay zero, so a
    2:4-pruned input keeps its zeros exactly.
    """
    k = int(w.shape[-1])
    lead = w.shape[:-1]
    cb = _fp4_codebook(w.device)
    if 0 < group_size < k:
        g = w.reshape(-1, k // group_size, group_size).float()
    else:
        g = w.reshape(-1, 1, k).float()
    max_abs = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = max_abs / _FP4_MAX
    x = g / scale
    idx = torch.bucketize(x.contiguous(), cb)
    lo = cb[(idx - 1).clamp_min(0)]
    hi = cb[idx.clamp_max(cb.numel() - 1)]
    q = torch.where((hi - x).abs() < (x - lo).abs(), hi, lo)
    return (q * scale).reshape(*lead, k).to(w.dtype)


def nvfp4_2of4_qdq(w: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """2:4-prune along K then NVFP4-RTN the survivors.

    Returns the dequant view the allocator render-cost / validated-frontier KL
    consume to score a Linear at this format. ``quantize_dequantize`` for the
    ``NVFP4_2of4`` FormatSpec.
    """
    pruned, _ = prune_2of4(w)
    return _nvfp4_rtn(pruned, group_size)


def pack_2of4_metadata(mask: torch.Tensor) -> torch.Tensor:
    """Reference 2:4 index metadata: per group-of-4, the two kept positions as
    2x2-bit (4 bits/group, 2 groups/byte, low group in the low nibble).

    Mirrors the sparse-MMA ``mma.sp::ordered_metadata`` index encoding; the GPU
    kernel pins the exact warp/lane bit order, so this is the export-side
    reference twin (and the byte size the allocator should budget).
    """
    k = int(mask.shape[-1])
    if k % 4 != 0:
        raise ValueError("2:4 metadata needs last dim % 4 == 0")
    lead = mask.shape[:-1]
    mg = mask.reshape(-1, k // 4, 4).to(torch.int64)
    idx = mg.topk(2, dim=-1).indices                          # two kept positions
    idx, _ = torch.sort(idx, dim=-1)                          # ascending i<j
    nib = (idx[..., 0] & 0x3) | ((idx[..., 1] & 0x3) << 2)    # (G, k/4) 4b/group
    ng = nib.shape[-1]
    if ng % 2 != 0:
        nib = torch.cat(
            (nib, torch.zeros((nib.shape[0], 1), dtype=nib.dtype, device=nib.device)),
            dim=-1,
        )
    pair = nib.reshape(nib.shape[0], -1, 2)
    packed = (pair[..., 0] & 0xF) | ((pair[..., 1] & 0xF) << 4)
    return packed.to(torch.uint8).reshape(*lead, packed.shape[-1])


def unpack_2of4_metadata(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of :func:`pack_2of4_metadata` -> bool mask ``(..., k)``."""
    lead = packed.shape[:-1]
    p = packed.reshape(-1, packed.shape[-1]).to(torch.int64)
    n0 = p & 0xF
    n1 = (p >> 4) & 0xF
    nib = torch.stack((n0, n1), dim=-1).reshape(p.shape[0], -1)[:, : k // 4]
    i = (nib & 0x3).unsqueeze(-1)
    j = ((nib >> 2) & 0x3).unsqueeze(-1)
    mg = torch.zeros((p.shape[0], k // 4, 4), dtype=torch.bool, device=packed.device)
    mg.scatter_(-1, i, True)
    mg.scatter_(-1, j, True)
    return mg.reshape(*lead, k)
