# SPDX-License-Identifier: Apache-2.0
# [bin1-patch] PrismaQuant BIN1 (1-bit) Tier-2 dense Linear (Triton inline dequant).
"""Dense W1A16 BIN1 Linear via a Triton GEMM with inline 1-bit dequant.

DENSE models put binary weights in plain ``Linear`` layers; this is their
Tier-2 path: ``Y = X @ dequant(W)^T (+ bias)``, with W kept resident as the
bin1 byte stream (8 codes/byte, LSB-first) and a CONTINUOUS fp16 per-group
scale, decoded inline in the GEMM K-loop. The decode is bit-identical to the
Tier-1 reference (``bin1_dequant.dequant_bin1``).

W is [N, K] (output x input). The bin1 byte stream is contiguous, so the B
operand is a plain coalesced uint8 byte load + shift+mask. The element decode
is the BitNet-b1 sign bit fused with the group magnitude::

    value = (2 * bit - 1) * group_scale          # bit = (byte >> (k%8)) & 1

UNLIKE the MXFP{2,3,6} kernels, the scale is a float (group mean|w|), loaded as
fp32 and multiplied directly — no E8M0 exp2.
"""
import torch

from vllm.model_executor.layers.quantization.compressed_tensors.schemes.bin1_dequant import (  # noqa: E501
    CODES_PER_BYTE,
    OCP_MX_BLOCK_SIZE,
)
from vllm.triton_utils import tl, triton

__all__ = ["fused_bin1_linear"]

try:
    _CODES_PER_BYTE = tl.constexpr(CODES_PER_BYTE)
except TypeError:  # Triton disabled at import (no GPU)
    _CODES_PER_BYTE = CODES_PER_BYTE


@triton.jit
def bin1_linear_kernel(
    a_ptr, b_ptr, c_ptr, b_scale_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    stride_bsn, stride_bsk,
    group_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Y[M,N] = X[M,K] @ decode(B[N,K])^T.

    B is the bin1 byte stream [N, cdiv(K,8)] (stride_bk counts bytes).
    b_scale is a FLOAT [N, K/group_size] (group magnitude). BLOCK_SIZE_K is a
    power of two and need NOT be a multiple of CODES_PER_BYTE: the byte index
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
    b_base = b_ptr + offs_n[None, :] * stride_bn

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_start = k * BLOCK_SIZE_K
        k_mask = offs_k < (K - k_start)
        a = tl.load(a_ptrs, mask=offs_k[None, :] < (K - k_start), other=0.0)

        abs_k = k_start + offs_k
        byte_idx = abs_k // _CODES_PER_BYTE
        bit_shift = abs_k % _CODES_PER_BYTE
        b_byte_ptrs = b_base + byte_idx[:, None] * stride_bk
        byte = tl.load(b_byte_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)
        bit = (byte >> bit_shift[:, None]) & 0x1

        b_scale_ptrs = (
            b_scale_ptr
            + offs_n[None, :] * stride_bsn
            + ((k_start + offs_k[:, None]) // group_size) * stride_bsk
        )
        scale = tl.load(b_scale_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
        # BitNet-b1 sign-bit decode fused with the continuous group magnitude.
        b = ((2.0 * bit.to(tl.float32) - 1.0) * scale).to(compute_type)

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
    if M <= 16:
        return {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}
    if M <= 128:
        return {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8, "num_warps": 4, "num_stages": 3}
    return {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8, "num_warps": 8, "num_stages": 3}


def fused_bin1_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    k: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense W1A16 Linear: ``Y = X @ dequant(weight)^T (+ bias)``.

    ``weight``: bin1 bytes [N, cdiv(k,8)] uint8. ``weight_scale``: float
    [N, k/32] (group magnitude). ``k``: the logical reduction dim (bit count).
    """
    if x.dtype not in _COMPUTE_TYPES:
        raise ValueError(f"unsupported activation dtype {x.dtype}")
    lead = x.shape[:-1]
    K = x.shape[-1]
    if K != k:
        raise ValueError(f"activation K={K} disagrees with declared k={k}")
    bytes_per_k = (k + CODES_PER_BYTE - 1) // CODES_PER_BYTE
    x2d = x.reshape(-1, K)
    M = x2d.shape[0]
    N = weight.shape[0]
    if weight.shape[1] != bytes_per_k:
        raise ValueError(
            f"weight last dim {weight.shape[1]} inconsistent with k={k} "
            f"(expected {bytes_per_k} bytes)"
        )
    if weight_scale.shape[1] != k // OCP_MX_BLOCK_SIZE:
        raise ValueError(
            f"scale shape {tuple(weight_scale.shape)} inconsistent with k={k}"
        )
    assert weight.dtype == torch.uint8 and weight.is_contiguous()
    compute_type = getattr(tl, _COMPUTE_TYPES[x.dtype])

    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    # scale stays float; Triton loads it as fp32. Keep contiguous.
    weight_scale = weight_scale.contiguous()
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    cfg = _linear_config(M)
    grid = lambda META: (  # noqa: E731
        triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    bin1_linear_kernel[grid](
        x2d, weight, y, weight_scale,
        M, N, K,
        x2d.stride(0), x2d.stride(1),
        weight.stride(0), weight.stride(1),
        y.stride(0), y.stride(1),
        weight_scale.stride(0), weight_scale.stride(1),
        group_size=OCP_MX_BLOCK_SIZE,
        compute_type=compute_type, **cfg,
    )
    if bias is not None:
        y += bias
    return y.reshape(*lead, N)
