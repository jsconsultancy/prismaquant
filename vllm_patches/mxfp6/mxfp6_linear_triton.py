# SPDX-License-Identifier: Apache-2.0
# [mxfp6-patch] PrismaQuant MXFP6 Tier-2 dense Linear (Triton inline dequant).
"""Dense W6A16 MXFP6 Linear via a Triton GEMM with inline fp6 dequant.

The FusedMoE Tier-2 kernels cover models whose fp6 weights land in experts
(Qwopus3.6-35B-A3B). DENSE models (e.g. Qwen3.6-27B dense) put fp6 in plain
``Linear`` layers; this is their Tier-2 path: ``Y = X @ dequant(W)^T``, with
W kept resident as one uint8 per 6-bit code (codes8, coalesced load — the
GB10 diagnostic measured the 3-byte gather at 6% of DRAM bandwidth vs 104%
for a contiguous load) and decoded inline in the GEMM K-loop. The decode is
bit-identical to the Tier-1 reference (``mxfp6_dequant.dequant_mxfp6``).

W is [N, K] (output x input), row-major (K contiguous). codes8 stores the
6-bit code in the low bits of each uint8; the compact quark Pack_fp6 layout
(3 bytes / 4 codes) is also accepted via the same two-byte gather the MoE
kernel uses, selected by ``CODES8``.
"""
import torch

from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
    FP6_VARIANTS,
    OCP_MX_BLOCK_SIZE,
    P6_BYTES_PER_WORD,
    P6_CODES_PER_WORD,
)
from vllm.triton_utils import tl, triton

__all__ = ["fused_mxfp6_linear", "fused_mxfp6_linear_p6uint4"]

# Triton 3.x cannot read a plain module global inside a @triton.jit body; wrap
# the codes-per-word constant with tl.constexpr(...) so the p6_uint4 kernel
# index math can use it. (The `: tl.constexpr` annotation form is unsupported.)
try:
    _P6_CODES_PER_WORD = tl.constexpr(P6_CODES_PER_WORD)
except TypeError:  # Triton disabled at import (no GPU) — unused there
    _P6_CODES_PER_WORD = P6_CODES_PER_WORD


@triton.jit
def mxfp6_linear_kernel(
    a_ptr, b_ptr, c_ptr, b_scale_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    stride_bsn, stride_bsk,
    group_size: tl.constexpr,
    MANT_BITS: tl.constexpr,
    EXP_BIAS: tl.constexpr,
    CODES8: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Y[M,N] = X[M,K] @ decode(B[N,K])^T.

    B is codes8 [N, K] uint8 (CODES8) or quark-packed [N, K*3/4] uint8.
    b_scale is uint8 E8M0 [N, K/group_size].
    """
    tl.static_assert(BLOCK_SIZE_K % 4 == 0)
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak

    # B tile is [BLOCK_K, BLOCK_N] (k rows, n cols) for tl.dot(a, b).
    if CODES8:
        b_code_ptrs = (
            b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
        )
        b_lo_ptrs = b_code_ptrs
        b_hi_ptrs = b_code_ptrs
    else:
        byte_lo = (offs_k * 3) // 4
        byte_hi = tl.minimum(byte_lo + 1, (offs_k // 4) * 3 + 2)
        code_shift = (offs_k * 6) % 8
        b_lo_ptrs = b_ptr + offs_n[None, :] * stride_bn + byte_lo[:, None] * stride_bk
        b_hi_ptrs = b_ptr + offs_n[None, :] * stride_bn + byte_hi[:, None] * stride_bk
        b_code_ptrs = b_lo_ptrs

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_start = k * BLOCK_SIZE_K
        k_mask = offs_k < (K - k_start)
        a = tl.load(
            a_ptrs, mask=offs_k[None, :] < (K - k_start), other=0.0
        )
        if CODES8:
            code = tl.load(
                b_code_ptrs, mask=k_mask[:, None], other=0
            ).to(tl.int32) & 0x3F
        else:
            b_lo = tl.load(b_lo_ptrs, mask=k_mask[:, None], other=0)
            b_hi = tl.load(b_hi_ptrs, mask=k_mask[:, None], other=0)
            code = (
                (b_lo.to(tl.int32) | (b_hi.to(tl.int32) << 8))
                >> code_shift[:, None]
            ) & 0x3F

        b_scale_ptrs = (
            b_scale_ptr
            + offs_n[None, :] * stride_bsn
            + ((k_start + offs_k[:, None]) // group_size) * stride_bsk
        )
        scale_exp = tl.load(b_scale_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)
        exp_field = (code >> MANT_BITS) & ((1 << (5 - MANT_BITS)) - 1)
        mant = code & ((1 << MANT_BITS) - 1)
        mant = tl.where(exp_field == 0, mant, mant | (1 << MANT_BITS))
        mant = tl.where((code >> 5) == 1, -mant, mant)
        pow2 = tl.maximum(exp_field, 1) - (EXP_BIAS + MANT_BITS) + scale_exp - 127
        b = (mant.to(tl.float32) * tl.exp2(pow2.to(tl.float32))).to(compute_type)

        accumulator = tl.dot(a, b, acc=accumulator)

        a_ptrs += BLOCK_SIZE_K * stride_ak
        if CODES8:
            b_code_ptrs += BLOCK_SIZE_K * stride_bk
        else:
            b_lo_ptrs += (BLOCK_SIZE_K * 3 // 4) * stride_bk
            b_hi_ptrs += (BLOCK_SIZE_K * 3 // 4) * stride_bk

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator.to(compute_type), mask=c_mask)


_COMPUTE_TYPES = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}


def _linear_config(M: int) -> dict:
    if M <= 16:
        return {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}
    if M <= 128:
        return {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8, "num_warps": 4, "num_stages": 3}
    return {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8, "num_warps": 8, "num_stages": 3}


def fused_mxfp6_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    variant: str,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense W6A16 Linear: ``Y = X @ dequant(weight)^T (+ bias)``.

    ``weight``: codes8 [N, K] uint8 OR quark-packed [N, K*3/4] uint8 (layout
    auto-detected). ``weight_scale``: uint8 E8M0 [N, K/32].
    """
    if variant not in FP6_VARIANTS:
        raise ValueError(f"unknown fp6 variant {variant!r}")
    if x.dtype not in _COMPUTE_TYPES:
        raise ValueError(f"unsupported activation dtype {x.dtype}")
    lead = x.shape[:-1]
    K = x.shape[-1]
    x2d = x.reshape(-1, K)
    M = x2d.shape[0]
    N = weight.shape[0]
    codes8 = weight.shape[1] == K
    if not codes8 and weight.shape[1] != K * 3 // 4:
        raise ValueError(
            f"weight last dim {weight.shape[1]} inconsistent with K={K}"
        )
    if weight_scale.shape[1] != K // OCP_MX_BLOCK_SIZE:
        raise ValueError(
            f"scale shape {tuple(weight_scale.shape)} inconsistent with K={K}"
        )
    e_bits, m_bits = FP6_VARIANTS[variant]
    bias_exp = (1 << (e_bits - 1)) - 1
    compute_type = getattr(tl, _COMPUTE_TYPES[x.dtype])

    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    cfg = _linear_config(M)
    grid = lambda META: (  # noqa: E731
        triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    mxfp6_linear_kernel[grid](
        x2d, weight, y, weight_scale,
        M, N, K,
        x2d.stride(0), x2d.stride(1),
        weight.stride(0), weight.stride(1),
        y.stride(0), y.stride(1),
        weight_scale.stride(0), weight_scale.stride(1),
        group_size=OCP_MX_BLOCK_SIZE,
        MANT_BITS=m_bits, EXP_BIAS=bias_exp, CODES8=codes8,
        compute_type=compute_type, **cfg,
    )
    if bias is not None:
        y += bias
    return y.reshape(*lead, N)


# ---------------------------------------------------------------------------
# p6_uint4 coalesced dense Linear (the perf fix).
#
# Reads the B operand as plain uint32 WORDS (stride_bk counts words), unpacks 5
# fp6 codes per word inline with ``(word >> (6j)) & 0x3F``. Codes never straddle
# a 32-bit boundary, so this is a coalesced word load + shift+mask — no byte
# gather, no codes8 widening: 6.4 bpp resident AND coalesced. This is the
# dense-Linear analog of ``mxfp3_linear_triton`` and the dense W6A16 path that
# was previously stuck at Tier-1 (the codes8 fallback defeated the size win, so
# the dense packed path was effectively unused). Decode is bit-identical to the
# Tier-1 reference (``mxfp6_dequant.dequant_mxfp6``).
# ---------------------------------------------------------------------------
@triton.jit
def mxfp6_linear_kernel_p6uint4(
    a_ptr, b_ptr, c_ptr, b_scale_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    stride_bsn, stride_bsk,
    group_size: tl.constexpr,
    MANT_BITS: tl.constexpr,
    EXP_BIAS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Y[M,N] = X[M,K] @ decode(B[N,K])^T, B in p6_uint4.

    B is p6_uint4 [N, cdiv(K,5)] viewed as uint32 words (stride_bk counts
    words). b_scale is uint8 E8M0 [N, K/group_size]. BLOCK_SIZE_K is a power of
    two (tl.arange) and need NOT be a multiple of P6_CODES_PER_WORD: the word
    index and bit shift are derived from the absolute k position each iteration
    (codes never straddle a word boundary, that property is per-element).
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak

    # B tile is [BLOCK_K, BLOCK_N] (k rows, n cols) for tl.dot(a, b). The word
    # index / bit shift are computed from the ABSOLUTE k inside the loop, so any
    # power-of-two BLOCK_SIZE_K is valid (codes never straddle a word boundary).
    b_base = b_ptr + offs_n[None, :] * stride_bn

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_start = k * BLOCK_SIZE_K
        k_mask = offs_k < (K - k_start)
        a = tl.load(a_ptrs, mask=offs_k[None, :] < (K - k_start), other=0.0)

        abs_k = k_start + offs_k
        word_idx = abs_k // _P6_CODES_PER_WORD
        code_shift = (abs_k % _P6_CODES_PER_WORD) * 6
        b_word_ptrs = b_base + word_idx[:, None] * stride_bk
        # Wide coalesced uint32 word load, then in-register 6-bit unpack.
        word = tl.load(b_word_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)
        code = (word >> code_shift[:, None]) & 0x3F

        b_scale_ptrs = (
            b_scale_ptr
            + offs_n[None, :] * stride_bsn
            + ((k_start + offs_k[:, None]) // group_size) * stride_bsk
        )
        scale_exp = tl.load(b_scale_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)
        exp_field = (code >> MANT_BITS) & ((1 << (5 - MANT_BITS)) - 1)
        mant = code & ((1 << MANT_BITS) - 1)
        mant = tl.where(exp_field == 0, mant, mant | (1 << MANT_BITS))
        mant = tl.where((code >> 5) == 1, -mant, mant)
        pow2 = tl.maximum(exp_field, 1) - (EXP_BIAS + MANT_BITS) + scale_exp - 127
        b = (mant.to(tl.float32) * tl.exp2(pow2.to(tl.float32))).to(compute_type)

        accumulator = tl.dot(a, b, acc=accumulator)

        a_ptrs += BLOCK_SIZE_K * stride_ak

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator.to(compute_type), mask=c_mask)


def fused_mxfp6_linear_p6uint4(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    variant: str,
    k: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense W6A16 Linear (coalesced p6_uint4): ``Y = X @ dequant(weight)^T``.

    ``weight``: p6_uint4 [N, cdiv(k,5)*4] uint8. ``weight_scale``: uint8 E8M0
    [N, k/32]. ``k``: the logical reduction dim (fp6 code count). The compact
    6.4-bpp packing IS the fast coalesced load — no codes8 widening.
    """
    if variant not in FP6_VARIANTS:
        raise ValueError(f"unknown fp6 variant {variant!r}")
    if x.dtype not in _COMPUTE_TYPES:
        raise ValueError(f"unsupported activation dtype {x.dtype}")
    lead = x.shape[:-1]
    K = x.shape[-1]
    if K != k:
        raise ValueError(f"activation K={K} disagrees with declared k={k}")
    words_per_k = (k + P6_CODES_PER_WORD - 1) // P6_CODES_PER_WORD
    x2d = x.reshape(-1, K)
    M = x2d.shape[0]
    N = weight.shape[0]
    if weight.shape[1] != words_per_k * P6_BYTES_PER_WORD:
        raise ValueError(
            f"weight last dim {weight.shape[1]} inconsistent with k={k} "
            f"(expected {words_per_k * P6_BYTES_PER_WORD} bytes)"
        )
    if weight_scale.shape[1] != k // OCP_MX_BLOCK_SIZE:
        raise ValueError(
            f"scale shape {tuple(weight_scale.shape)} inconsistent with k={k}"
        )
    assert weight.dtype == torch.uint8 and weight.is_contiguous()
    e_bits, m_bits = FP6_VARIANTS[variant]
    bias_exp = (1 << (e_bits - 1)) - 1
    compute_type = getattr(tl, _COMPUTE_TYPES[x.dtype])

    # uint8 bytes -> uint32 words for the wide coalesced load.
    weight_words = weight.view(torch.int32).reshape(N, words_per_k)

    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    cfg = _linear_config(M)
    grid = lambda META: (  # noqa: E731
        triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    mxfp6_linear_kernel_p6uint4[grid](
        x2d, weight_words, y, weight_scale,
        M, N, K,
        x2d.stride(0), x2d.stride(1),
        weight_words.stride(0), weight_words.stride(1),
        y.stride(0), y.stride(1),
        weight_scale.stride(0), weight_scale.stride(1),
        group_size=OCP_MX_BLOCK_SIZE,
        MANT_BITS=m_bits, EXP_BIAS=bias_exp,
        compute_type=compute_type, **cfg,
    )
    if bias is not None:
        y += bias
    return y.reshape(*lead, N)
