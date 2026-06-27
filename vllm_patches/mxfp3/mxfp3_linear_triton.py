# SPDX-License-Identifier: Apache-2.0
# [mxfp3-patch] PrismaQuant MXFP3 Tier-2 dense Linear (Triton inline dequant).
"""Dense W3A16 MXFP3 Linear via a Triton GEMM with inline fp3 dequant.

DENSE models put fp3 weights in plain ``Linear`` layers; this is their
Tier-2 path: ``Y = X @ dequant(W)^T (+ bias)``, with W kept resident in the
p3_uint4 layout (uint8 bytes viewed as uint32 words, 10 codes per word) and
decoded inline in the GEMM K-loop. The decode is bit-identical to the Tier-1
reference (``mxfp3_dequant.dequant_mxfp3``).

W is [N, K] (output x input). Codes never straddle a 32-bit word boundary,
so the B operand is a plain coalesced uint32 word load + shift+mask — the
spike's 128-bit p3_uint4 read widened.
"""
import torch

from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp3_dequant import (  # noqa: E501
    BYTES_PER_WORD,
    CODES_PER_WORD,
    FP3_VARIANTS,
    OCP_MX_BLOCK_SIZE,
)
from vllm.triton_utils import tl, triton

__all__ = ["fused_mxfp3_linear"]

# Triton 3.x cannot read a plain module global inside a @triton.jit body; wrap
# the codes-per-word constant with tl.constexpr(...) so the kernel index math
# can use it. (The `: tl.constexpr` annotation form is explicitly unsupported.)
try:
    _CODES_PER_WORD = tl.constexpr(CODES_PER_WORD)
except TypeError:  # Triton disabled at import (no GPU, e.g. image verify-import) — unused there
    _CODES_PER_WORD = CODES_PER_WORD


@triton.jit
def mxfp3_linear_kernel(
    a_ptr, b_ptr, c_ptr, b_scale_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    stride_bsn, stride_bsk,
    group_size: tl.constexpr,
    EXP_BITS: tl.constexpr,
    EXP_BIAS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Y[M,N] = X[M,K] @ decode(B[N,K])^T.

    B is p3_uint4 [N, cdiv(K,10)] viewed as uint32 words (stride_bk counts
    words). b_scale is uint8 E8M0 [N, K/group_size]. BLOCK_SIZE_K is a power of
    two (tl.arange) and need NOT be a multiple of CODES_PER_WORD: the word index
    and bit shift are derived from the absolute k position each iteration.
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
        word_idx = abs_k // _CODES_PER_WORD
        code_shift = (abs_k % _CODES_PER_WORD) * 3
        b_word_ptrs = b_base + word_idx[:, None] * stride_bk
        word = tl.load(b_word_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)
        code = (word >> code_shift[:, None]) & 0x7

        b_scale_ptrs = (
            b_scale_ptr
            + offs_n[None, :] * stride_bsn
            + ((k_start + offs_k[:, None]) // group_size) * stride_bsk
        )
        scale_exp = tl.load(b_scale_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)
        sign = tl.where((code >> EXP_BITS) == 1, -1.0, 1.0)
        exp_field = code & ((1 << EXP_BITS) - 1)
        pow2 = exp_field - EXP_BIAS + scale_exp - 127
        b = tl.where(
            exp_field == 0,
            tl.zeros_like(sign),
            sign * tl.exp2(pow2.to(tl.float32)),
        ).to(compute_type)

        accumulator = tl.dot(a, b, acc=accumulator)

        a_ptrs += BLOCK_SIZE_K * stride_ak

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
    # BLOCK_SIZE_K is a power of two (tl.arange); the p3_uint4 word/bit index is
    # computed from absolute k in the kernel, so no multiple-of-10 constraint.
    if M <= 16:
        return {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}
    if M <= 128:
        return {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8, "num_warps": 4, "num_stages": 3}
    return {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8, "num_warps": 8, "num_stages": 3}


def fused_mxfp3_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    variant: str,
    k: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense W3A16 Linear: ``Y = X @ dequant(weight)^T (+ bias)``.

    ``weight``: p3_uint4 [N, cdiv(k,10)*4] uint8. ``weight_scale``: uint8
    E8M0 [N, k/32]. ``k``: the logical reduction dim (fp3 code count).
    """
    if variant not in FP3_VARIANTS:
        raise ValueError(f"unknown fp3 variant {variant!r}")
    if x.dtype not in _COMPUTE_TYPES:
        raise ValueError(f"unsupported activation dtype {x.dtype}")
    lead = x.shape[:-1]
    K = x.shape[-1]
    if K != k:
        raise ValueError(f"activation K={K} disagrees with declared k={k}")
    words_per_k = (k + CODES_PER_WORD - 1) // CODES_PER_WORD
    x2d = x.reshape(-1, K)
    M = x2d.shape[0]
    N = weight.shape[0]
    if weight.shape[1] != words_per_k * BYTES_PER_WORD:
        raise ValueError(
            f"weight last dim {weight.shape[1]} inconsistent with k={k} "
            f"(expected {words_per_k * BYTES_PER_WORD} bytes)"
        )
    if weight_scale.shape[1] != k // OCP_MX_BLOCK_SIZE:
        raise ValueError(
            f"scale shape {tuple(weight_scale.shape)} inconsistent with k={k}"
        )
    assert weight.dtype == torch.uint8 and weight.is_contiguous()
    e_bits, m_bits = FP3_VARIANTS[variant]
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
    mxfp3_linear_kernel[grid](
        x2d, weight_words, y, weight_scale,
        M, N, K,
        x2d.stride(0), x2d.stride(1),
        weight_words.stride(0), weight_words.stride(1),
        y.stride(0), y.stride(1),
        weight_scale.stride(0), weight_scale.stride(1),
        group_size=OCP_MX_BLOCK_SIZE,
        EXP_BITS=e_bits, EXP_BIAS=bias_exp,
        compute_type=compute_type, **cfg,
    )
    if bias is not None:
        y += bias
    return y.reshape(*lead, N)
