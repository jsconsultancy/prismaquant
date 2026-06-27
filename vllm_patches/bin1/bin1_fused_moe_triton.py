# SPDX-License-Identifier: Apache-2.0
# [bin1-patch] PrismaQuant spark-improvements BIN1 (1-bit) Tier-2 serving kernels.
"""Triton fused-MoE kernels with inline BIN1 (1-bit) dequant (Tier-2).

Keeps binary expert weights PACKED in GPU memory (uint8 byte stream, 8 codes
per byte LSB-first along K, CONTINUOUS fp16 group-32 scales) and decodes the B
operand inside the GEMM K-loop. Expert residency for the bin1 share is ~1.5 bpp
(1 weight + 16/32 fp16 scale) — the lowest of any serve path. The byte stream
is contiguous, so the B load is plain coalesced bytes (no word-straddle issue).

Decode (BitNet-b1 sign bit) fused with the continuous group magnitude::

    bit = (byte >> (k % 8)) & 1
    value = (2 * bit - 1) * group_scale          # bit 0 -> -scale, bit 1 -> +scale

UNLIKE the MXFP{2,3,6} kernels, the scale is a float (group mean|w|), loaded as
fp32 and multiplied directly — no E8M0 exp2. All intermediates are normal fp32,
so the result is bit-identical to the Tier-1 reference (``dequant_bin1``).

Kernel structure is the BIN1 analog of ``mxfp3_fused_moe_triton`` (itself
adapted from vLLM's ``fused_moe_kernel_gptq_awq``): same token/expert
bookkeeping, same SPLIT_K reduction, only the B-operand unpack/decode changed
(byte stream + float scale instead of uint32 words + E8M0 byte).
"""
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.bin1_dequant import (  # noqa: E501
    CODES_PER_BYTE,
    OCP_MX_BLOCK_SIZE,
)
from vllm.triton_utils import tl, triton

__all__ = ["fused_experts_bin1"]

try:
    _CODES_PER_BYTE = tl.constexpr(CODES_PER_BYTE)
except TypeError:  # Triton disabled at import (no GPU) — unused there
    _CODES_PER_BYTE = CODES_PER_BYTE


@triton.jit
def _write_zeros_to_output(
    c_ptr,
    stride_cm,
    stride_cn,
    pid_n,
    N,
    offs_token,
    token_mask,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    compute_type: tl.constexpr,
):
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def fused_moe_kernel_bin1(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsk,
    stride_bsn,
    group_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Fused-MoE GEMM with inline BIN1 (1-bit) B-operand dequant.

    A: activations (*, K) in compute dtype. B: bin1 byte stream
    [E, N, cdiv(K,8)] (stride_bk counts bytes). b_scale: FLOAT
    [E, N, K/group_size] (group magnitude). C: output (M_padded, top_k, N).
    Token/expert bookkeeping is identical to ``fused_moe_kernel_mxfp3``.
    """
    tl.static_assert(not (MUL_ROUTED_WEIGHT and (SPLIT_K > 1)))

    pid = tl.program_id(axis=0)
    pid_k = tl.program_id(axis=1)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        if pid_k == 0:
            _write_zeros_to_output(
                c_ptr,
                stride_cm,
                stride_cn,
                pid_n,
                N,
                offs_token,
                token_mask,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                compute_type,
            )
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am
        + (pid_k * BLOCK_SIZE_K + offs_k[None, :]) * stride_ak
    )

    b_base = b_ptr + off_experts * stride_be + offs_bn[None, :] * stride_bn

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    k_block = pid_k
    n_k_blocks = tl.cdiv(K, BLOCK_SIZE_K)
    for _ in range(0, tl.cdiv(n_k_blocks - pid_k, SPLIT_K)):
        k_start = k_block * BLOCK_SIZE_K
        k_remaining = K - k_start
        k_mask = offs_k < k_remaining

        a = tl.load(
            a_ptrs,
            mask=token_mask[:, None] & (offs_k[None, :] < k_remaining),
            other=0.0,
        )
        # Absolute k for each lane -> bin1 byte index + intra-byte bit shift.
        # byte = abs_k // 8, code occupies bit (abs_k % 8).
        abs_k = k_start + offs_k
        byte_idx = abs_k // _CODES_PER_BYTE
        bit_shift = abs_k % _CODES_PER_BYTE
        b_byte_ptrs = b_base + byte_idx[:, None] * stride_bk
        byte = tl.load(b_byte_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)
        bit = (byte >> bit_shift[:, None]) & 0x1

        b_scale_ptrs = (
            b_scale_ptr
            + off_experts * stride_bse
            + offs_bn[None, :] * stride_bsn
            + ((offs_k[:, None] + k_start) // group_size) * stride_bsk
        )
        scale = tl.load(b_scale_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)

        # BitNet-b1 sign-bit decode fused with the continuous group magnitude.
        # Masked-out lanes (bit 0 -> -scale, but a == 0) contribute 0 via the
        # masked `a` load, exactly as the fp3 kernel relies on.
        b = ((2.0 * bit.to(tl.float32) - 1.0) * scale).to(compute_type)

        accumulator = tl.dot(a, b, acc=accumulator)

        k_block += SPLIT_K
        a_ptrs += SPLIT_K * BLOCK_SIZE_K * stride_ak

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    if SPLIT_K == 1:
        if MUL_ROUTED_WEIGHT:
            moe_weight = tl.load(
                topk_weights_ptr + offs_token, mask=token_mask, other=0
            )
            accumulator = accumulator * moe_weight[:, None]
        tl.store(c_ptrs, accumulator.to(compute_type), mask=c_mask)
    else:
        tl.atomic_add(c_ptrs, accumulator, mask=c_mask)


def _bin1_moe_config(M: int, split_k_ok: bool = False) -> dict[str, int]:
    """Block config inheriting the GB10-swept ``_mxfp3_moe_config`` tiers
    (2026-06-27). The kernel access pattern is the same shape as mxfp3 (only the
    unpack width + scale dtype changed: 8 1-bit codes/byte + fp16 scale), so the
    bandwidth->compute transition near M~2048 and the wide-BK128 single-pass
    read for the DRAM-bound range transfer. A bin1-specific re-sweep is a cheap
    follow-up. group_size (32) must divide BLOCK_SIZE_K so the scale gather is a
    single load per tile.
    """
    if M > 2048:
        # Compute-bound prefill: BM128/BK32/nw4 (mxfp3 sweep best at M=4096).
        return {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8, "SPLIT_K": 1, "num_warps": 4, "num_stages": 3,
        }
    if M > 256:
        # DRAM-bound mid range: wide BK128 single-pass read.
        return {
            "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8, "SPLIT_K": 1, "num_warps": 4, "num_stages": 3,
        }
    if split_k_ok:
        # Decode GEMM1: UNLIKE the uint32-word formats, bin1's B load is a
        # cheap contiguous BYTE stream, so the wide-BK128 single-pass that won
        # for mxfp3 REGRESSES here (24 GB/s) -- the byte load is so light that
        # SPLIT_K parallelism wins instead. Measured: this SPLIT_K tile hits
        # 45.4 GB/s = 101% of the 45 GB/s read ceiling (vs 24 GB/s for BK128).
        split_k = 4 if M <= 4 else 2
        return {
            "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1, "SPLIT_K": split_k, "num_warps": 4,
            "num_stages": 3,
        }
    return {
        "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 1, "SPLIT_K": 1, "num_warps": 4, "num_stages": 3,
    }


def invoke_fused_moe_bin1_kernel(
    A: torch.Tensor,
    B_packed: torch.Tensor,
    C: torch.Tensor,
    B_scale: torch.Tensor,
    topk_weights: torch.Tensor | None,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, int],
    compute_type,
) -> None:
    K = A.size(1)
    N = B_packed.size(1)
    bytes_per_row = (K + CODES_PER_BYTE - 1) // CODES_PER_BYTE
    if B_packed.size(2) != bytes_per_row:
        raise ValueError(
            f"bin1 B last dim {B_packed.size(2)} inconsistent with K={K} "
            f"(expected {bytes_per_row} bytes)"
        )
    if B_scale.size(2) != K // OCP_MX_BLOCK_SIZE:
        raise ValueError(
            f"bin1 scale shape {tuple(B_scale.shape)} inconsistent with K={K}"
        )
    assert topk_weights is not None or not mul_routed_weight
    assert sorted_token_ids.stride(0) == 1
    assert B_packed.dtype == torch.uint8 and B_packed.is_contiguous()

    # B stays a uint8 byte stream (no uint32 view): the kernel indexes bytes.
    cfg = dict(config)
    split_k = cfg.pop("SPLIT_K", 1)
    if mul_routed_weight and split_k > 1:
        split_k = 1

    num_tokens = A.size(0) * top_k
    EM = sorted_token_ids.size(0)
    if A.size(0) < cfg["BLOCK_SIZE_M"]:
        EM = min(EM, A.size(0) * top_k * cfg["BLOCK_SIZE_M"])
    grid = lambda META: (  # noqa: E731
        triton.cdiv(EM, META["BLOCK_SIZE_M"])
        * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        split_k,
    )

    if split_k > 1:
        c_kernel = torch.zeros_like(C, dtype=torch.float32)
    else:
        c_kernel = C

    fused_moe_kernel_bin1[grid](
        A,
        B_packed,
        c_kernel,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        B_packed.stride(0),
        B_packed.stride(2),
        B_packed.stride(1),
        c_kernel.stride(1),
        c_kernel.stride(2),
        B_scale.stride(0),
        B_scale.stride(2),
        B_scale.stride(1),
        group_size=OCP_MX_BLOCK_SIZE,
        SPLIT_K=split_k,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        **cfg,
    )
    if split_k > 1:
        C.copy_(c_kernel.to(C.dtype))


_COMPUTE_TYPES = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}


def fused_experts_bin1(
    hidden_states: torch.Tensor,
    w13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: MoEActivation | str = MoEActivation.SILU,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    config_override: dict | None = None,
) -> torch.Tensor:
    """Fused MoE over bin1-packed binary experts (W1A16, inline dequant).

    Orchestration mirrors ``fused_experts_mxfp3``: align tokens to expert
    blocks, GEMM1 (w13), gated activation, GEMM2 (w2), weighted sum over top_k.
    Scales are CONTINUOUS floats (group magnitude), not E8M0 bytes.
    """
    if isinstance(activation, str):
        activation = MoEActivation.from_str(activation)
    for name, t in (
        ("w13_packed", w13_packed),
        ("w2_packed", w2_packed),
    ):
        if t.dtype != torch.uint8:
            raise ValueError(f"{name} must be uint8, got {t.dtype}")
        if t.stride(-1) != 1:
            raise ValueError(f"{name} must be contiguous along its last dim")
    for name, t in (("w13_scale", w13_scale), ("w2_scale", w2_scale)):
        if not torch.is_floating_point(t):
            raise ValueError(f"{name} must be a float tensor (group magnitude)")
    if hidden_states.dtype not in _COMPUTE_TYPES:
        raise ValueError(f"unsupported activation dtype {hidden_states.dtype}")
    assert hidden_states.is_contiguous(), "hidden_states must be contiguous"
    assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"

    num_tokens, K = hidden_states.size()
    E, N, _ = w13_packed.size()
    bytes_per_k = (K + CODES_PER_BYTE - 1) // CODES_PER_BYTE
    assert w13_packed.size(2) == bytes_per_k, (
        f"hidden size mismatch: K={K} vs w13 packed {w13_packed.size(2)} bytes"
    )
    if global_num_experts == -1:
        global_num_experts = E
    top_k_num = topk_ids.size(1)
    M = num_tokens

    if config_override is not None:
        config_g1 = dict(config_override)
        config_g2 = dict(config_override)
    else:
        config_g1 = _bin1_moe_config(M, split_k_ok=True)
        config_g2 = _bin1_moe_config(M, split_k_ok=False)
    assert config_g1["BLOCK_SIZE_M"] == config_g2["BLOCK_SIZE_M"]
    compute_type = getattr(tl, _COMPUTE_TYPES[hidden_states.dtype])

    cache13 = torch.empty(
        M * top_k_num * max(N, K),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    intermediate_cache1 = cache13[: M * top_k_num * N].view(M, top_k_num, N)
    intermediate_cache3 = cache13[: M * top_k_num * K].view(M, top_k_num, K)
    act_out_dim = N // 2 if activation.is_gated else N
    intermediate_cache2 = torch.empty(
        (M * top_k_num, act_out_dim),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    out_hidden_states = torch.empty_like(hidden_states)

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids,
        config_g1["BLOCK_SIZE_M"],
        global_num_experts,
        expert_map,
        ignore_invalid_experts=True,
    )

    invoke_fused_moe_bin1_kernel(
        hidden_states,
        w13_packed,
        intermediate_cache1,
        w13_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight=apply_router_weight_on_input,
        top_k=top_k_num,
        config=config_g1,
        compute_type=compute_type,
    )

    apply_moe_activation(
        activation, intermediate_cache2, intermediate_cache1.view(-1, N)
    )

    if expert_map is not None:
        intermediate_cache3.zero_()

    invoke_fused_moe_bin1_kernel(
        intermediate_cache2,
        w2_packed,
        intermediate_cache3,
        w2_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight=not apply_router_weight_on_input,
        top_k=1,
        config=config_g2,
        compute_type=compute_type,
    )

    ops.moe_sum(intermediate_cache3, out_hidden_states)

    return out_hidden_states
