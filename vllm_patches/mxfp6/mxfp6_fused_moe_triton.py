# SPDX-License-Identifier: Apache-2.0
# [mxfp6-patch] PrismaQuant spark-improvements MXFP6 Tier-2 serving kernels.
"""Triton fused-MoE kernels with inline MXFP6 dequant (Tier-2).

Keeps quark ``Pack_fp6`` expert weights PACKED in GPU memory (uint8, 4 fp6
codes per 3 bytes along K, uint8 E8M0 group-32 scales) and decodes the
B operand inside the GEMM K-loop. Residency for the fp6 share is therefore
~6.5 bpp (6.25 weight + 0.25 scale) instead of Tier-1's 16 bpp BF16, and
the MoE GEMMs read 6-bit weights from DRAM, which is the win on these
bandwidth-bound shapes.

Kernel structure is adapted from vLLM's ``fused_moe_kernel_gptq_awq``
(the int4/int8 W-A16 group-scale MoE kernel) with the B-operand unpack
replaced by the fp6 byte gather:

- code ``k`` occupies bits ``[6k, 6k+6)`` of its 3-byte little-endian
  triple, so ``byte_lo = (3k)//4``, ``shift = (6k) % 8``, and a second
  byte (clamped inside the triple so the tensor tail is never over-read)
  covers the codes that straddle a byte boundary;
- the fp6 minifloat decode (quark semantics: subnormals at ``e == 0``,
  no inf/nan codes) is fused with the E8M0 group scale into one exact
  power-of-two scaling: ``value = sign * mant * 2**(max(e,1) - bias -
  m_bits + scale_byte - 127)``. All intermediates are normal fp32, so
  the result is bit-identical to the Tier-1 reference dequant
  (``mxfp6_dequant.dequant_mxfp6``) ahead of the dot product.

The pure-torch ``dequant_mxfp6_bytegather`` twin of this index/decode math
lives in ``mxfp6_dequant.py`` and is pinned against the reference dequant
by the CPU suite; GPU kernel-vs-reference parity is exercised by
``tools/dgx_ops/mxfp6/tier2_gpu_check.py`` in the derived image.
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
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
    FP6_VARIANTS,
    OCP_MX_BLOCK_SIZE,
    P6_BYTES_PER_WORD,
    P6_CODES_PER_WORD,
)
from vllm.triton_utils import tl, triton

__all__ = ["fused_experts_mxfp6", "fused_experts_mxfp6_p6uint4"]

# Triton 3.x forbids reading a plain module global from inside a @triton.jit
# function; wrap the p6_uint4 codes-per-word constant with tl.constexpr(...)
# (the call form, NOT a `: tl.constexpr` annotation) so the kernel index math
# can use it. Pinned to the dequant P6_CODES_PER_WORD value.
try:
    _P6_CODES_PER_WORD = tl.constexpr(P6_CODES_PER_WORD)
except TypeError:  # Triton disabled at import (no GPU) — unused there
    _P6_CODES_PER_WORD = P6_CODES_PER_WORD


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
def fused_moe_kernel_mxfp6(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions. K is the LOGICAL reduction dim (fp6 codes per
    # B row); the packed byte row is K * 3 // 4 long.
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    # Strides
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
    # fp6 element variant (e3m2: MANT_BITS=2/EXP_BIAS=3; e2m3: 3/1)
    MANT_BITS: tl.constexpr,
    EXP_BIAS: tl.constexpr,
    # B-operand layout: CODES8 => one uint8 code per element [E, N, K]
    # (coalesced load); else quark Pack_fp6 3-byte/4-code [E, N, K*3/4]
    # (compact, but a scattered two-byte gather — 16x slower load, GB10
    # 2026-06-13).
    CODES8: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Fused-MoE GEMM with inline MXFP6 B-operand dequant.

    A: activations (*, K) in compute dtype. B: packed fp6 expert stack
    [E, N, K*3/4] uint8. b_scale: uint8 E8M0 [E, N, K/group_size].
    C: output (M_padded, top_k, N). Token/expert bookkeeping is identical
    to vLLM's ``fused_moe_kernel_gptq_awq``.

    SPLIT_K > 1 partitions the K reduction across grid axis 1 (each program
    takes a strided slice of K) and atomic-adds its fp32 partial into C —
    the GB10 autotune (2026-06-13) showed this recovers 2.77x at M=1 / 1.5x
    at M=4 on the long-K w13 GEMM, where the single-K-slice grid left SMs
    idle. SPLIT_K>1 requires an fp32 C and is incompatible with
    MUL_ROUTED_WEIGHT (the routed weight must scale the FULL reduction, not
    a partial); the caller enforces both.
    """
    # The packed-byte pointer advance per K iteration must be integral and
    # the intra-block byte-offset pattern stationary.
    tl.static_assert(BLOCK_SIZE_K % 4 == 0)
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
        # Expert not on this rank: write back zeros (only the first K-split
        # writes, so SPLIT_K partials do not double-zero).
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
    if CODES8:
        # One uint8 per code, contiguous along K: coalesced load.
        b_code_ptrs = b_base + (pid_k * BLOCK_SIZE_K + offs_k[:, None]) * stride_bk
        b_lo_ptrs = b_code_ptrs  # unused; keep names defined for the trace
        b_hi_ptrs = b_code_ptrs
    else:
        # quark Pack_fp6 byte gather: only codes with k % 4 in {1, 2}
        # straddle a byte boundary; byte_hi is clamped inside the 3-byte
        # triple, so the duplicate byte is harmless (its bits are
        # shifted/masked away) and the last byte is never over-read.
        byte_lo = (offs_k * 3) // 4
        byte_hi = tl.minimum(byte_lo + 1, (offs_k // 4) * 3 + 2)
        code_shift = (offs_k * 6) % 8
        b_lo_ptrs = b_base + (pid_k * (BLOCK_SIZE_K * 3 // 4) + byte_lo[:, None]) * stride_bk
        b_hi_ptrs = b_base + (pid_k * (BLOCK_SIZE_K * 3 // 4) + byte_hi[:, None]) * stride_bk
        b_code_ptrs = b_lo_ptrs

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
            + off_experts * stride_bse
            + offs_bn[None, :] * stride_bsn
            + ((offs_k[:, None] + k_start) // group_size) * stride_bsk
        )
        scale_exp = tl.load(b_scale_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)

        # fp6 minifloat decode fused with the E8M0 group scale. Masked-out
        # lanes decode to exactly 0.0 (code 0 -> mant 0).
        exp_field = (code >> MANT_BITS) & ((1 << (5 - MANT_BITS)) - 1)
        mant = code & ((1 << MANT_BITS) - 1)
        mant = tl.where(exp_field == 0, mant, mant | (1 << MANT_BITS))
        mant = tl.where((code >> 5) == 1, -mant, mant)
        pow2 = (
            tl.maximum(exp_field, 1) - (EXP_BIAS + MANT_BITS) + scale_exp - 127
        )
        b = (mant.to(tl.float32) * tl.exp2(pow2.to(tl.float32))).to(compute_type)

        accumulator = tl.dot(a, b, acc=accumulator)

        k_block += SPLIT_K
        a_ptrs += SPLIT_K * BLOCK_SIZE_K * stride_ak
        if CODES8:
            b_code_ptrs += SPLIT_K * BLOCK_SIZE_K * stride_bk
        else:
            b_lo_ptrs += SPLIT_K * (BLOCK_SIZE_K * 3 // 4) * stride_bk
            b_hi_ptrs += SPLIT_K * (BLOCK_SIZE_K * 3 // 4) * stride_bk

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
        # fp32 C, partial reductions combined across K-splits.
        tl.atomic_add(c_ptrs, accumulator, mask=c_mask)


def _mxfp6_moe_config(M: int, split_k_ok: bool = False) -> dict[str, int]:
    """Block config, swept on GB10 at the Qwopus3.6-35B-A3B shapes
    (E=256, H=2048, I=512, top_k=8; tools/dgx_ops/mxfp6/
    tier2_config_sweep.py + tier2_autotune_splitk.py, 2026-06-13).

    M is the pre-top_k token count. With many experts and top_k=8 the
    per-expert token counts stay small, so moe_align_block_size pads each
    expert to BLOCK_SIZE_M — a 16-row M tile wastes far less padding than
    64 for every decode batch. Large prefill chunks flip compute-bound and
    want the fat 128x64x64 tile with grouped L2 reuse (-18% at M=16384).

    ``split_k_ok``: the caller (GEMM1, no routed weight) permits SPLIT_K>1.
    The roofline showed decode-M leaves SMs idle on long-K GEMMs; the
    autotune found SPLIT_K with the BN32/BK64 tile recovers 2.77x at M=1 /
    1.5x at M=4 / 1.12x at M>=8. SPLIT_K writes via fp32 atomics (caller
    allocates the fp32 buffer). When split-K is not allowed (w2 / routed),
    the prior BN64/BK32 SPLIT_K=1 tile is kept.
    """
    if M > 4096:
        return {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8, "SPLIT_K": 1, "num_warps": 8, "num_stages": 3,
        }
    if M > 256:
        return {
            "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 1, "SPLIT_K": 1, "num_warps": 4, "num_stages": 3,
        }
    if split_k_ok:
        # Decode/low-conc winners (long-K GEMM1): the BN32/BK64 tile that
        # regressed at SPLIT_K=1 wins decisively once split.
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


def invoke_fused_moe_mxfp6_kernel(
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
    variant: str,
    codes8: bool = False,
) -> None:
    e_bits, m_bits = FP6_VARIANTS[variant]
    bias = (1 << (e_bits - 1)) - 1
    K = A.size(1)
    N = B_packed.size(1)
    expected_bk = K if codes8 else K * 3 // 4
    if B_packed.size(2) != expected_bk:
        raise ValueError(
            f"fp6 B last dim {B_packed.size(2)} inconsistent with K={K} "
            f"(codes8={codes8}, expected {expected_bk})"
        )
    if B_scale.size(2) != K // OCP_MX_BLOCK_SIZE:
        raise ValueError(
            f"fp6 scale shape {tuple(B_scale.shape)} inconsistent with K={K}"
        )
    assert topk_weights is not None or not mul_routed_weight
    assert sorted_token_ids.stride(0) == 1

    cfg = dict(config)
    split_k = cfg.pop("SPLIT_K", 1)
    # The routed weight scales the full reduction, so it cannot ride a
    # partial K-split; fall back to a single split when it is applied.
    if mul_routed_weight and split_k > 1:
        split_k = 1

    num_tokens = A.size(0) * top_k
    EM = sorted_token_ids.size(0)
    if A.size(0) < cfg["BLOCK_SIZE_M"]:
        # Small-batch: top_k ids of a token are unique, so the number of
        # populated blocks is bounded by A.size(0) * top_k.
        EM = min(EM, A.size(0) * top_k * cfg["BLOCK_SIZE_M"])
    grid = lambda META: (  # noqa: E731
        triton.cdiv(EM, META["BLOCK_SIZE_M"])
        * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        split_k,
    )

    # SPLIT_K>1 atomic-accumulates into an fp32 buffer; zero it, then cast
    # the reduced result into the caller's compute-dtype C.
    if split_k > 1:
        c_kernel = torch.zeros_like(C, dtype=torch.float32)
    else:
        c_kernel = C

    fused_moe_kernel_mxfp6[grid](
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
        MANT_BITS=m_bits,
        EXP_BIAS=bias,
        CODES8=codes8,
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


def fused_experts_mxfp6(
    hidden_states: torch.Tensor,
    w13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    variant: str,
    activation: MoEActivation | str = MoEActivation.SILU,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    config_override: dict | None = None,
) -> torch.Tensor:
    """Fused MoE over packed MXFP6 experts (W6A16, inline dequant).

    Orchestration mirrors vLLM's ``fused_experts_impl``: align tokens to
    expert blocks, GEMM1 (w13), gated activation, GEMM2 (w2), weighted sum
    over top_k. Activations stay in the model compute dtype throughout.
    """
    if isinstance(activation, str):
        activation = MoEActivation.from_str(activation)
    if variant not in FP6_VARIANTS:
        raise ValueError(
            f"unknown fp6 variant {variant!r}; expected one of "
            f"{sorted(FP6_VARIANTS)}"
        )
    for name, t in (
        ("w13_packed", w13_packed),
        ("w2_packed", w2_packed),
        ("w13_scale", w13_scale),
        ("w2_scale", w2_scale),
    ):
        if t.dtype != torch.uint8:
            raise ValueError(f"{name} must be uint8, got {t.dtype}")
        if t.stride(-1) != 1:
            raise ValueError(f"{name} must be contiguous along its last dim")
    if hidden_states.dtype not in _COMPUTE_TYPES:
        raise ValueError(f"unsupported activation dtype {hidden_states.dtype}")
    assert hidden_states.is_contiguous(), "hidden_states must be contiguous"
    # B layout auto-detected: codes8 [E, N, K] (one byte/code, fast coalesced
    # load) vs quark-packed [E, N, K*3/4] (compact). w13/w2 share a layout.
    K = hidden_states.size(1)
    codes8 = w13_packed.size(2) == K
    if not codes8:
        assert w13_packed.size(2) == K * 3 // 4, (
            f"hidden size mismatch: {K} vs packed {w13_packed.size(2)} bytes"
        )
    assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"

    num_tokens, K = hidden_states.size()
    E, N, _ = w13_packed.size()
    if global_num_experts == -1:
        global_num_experts = E
    top_k_num = topk_ids.size(1)
    M = num_tokens

    # config_override is a tuning hook (tier2_config_sweep.py); serving uses
    # the M-keyed heuristic. GEMM1 (w13, long K, no routed weight) may use
    # SPLIT_K; GEMM2 (w2, short K + routed weight) keeps SPLIT_K=1. Both
    # configs share BLOCK_SIZE_M so one moe_align serves both launches.
    if config_override is not None:
        config_g1 = dict(config_override)
        config_g2 = dict(config_override)
    else:
        config_g1 = _mxfp6_moe_config(M, split_k_ok=True)
        config_g2 = _mxfp6_moe_config(M, split_k_ok=False)
    assert config_g1["BLOCK_SIZE_M"] == config_g2["BLOCK_SIZE_M"]
    compute_type = getattr(tl, _COMPUTE_TYPES[hidden_states.dtype])

    # cache1 and cache3 can share storage: cache1 is consumed by the
    # activation before cache3 is written.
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

    invoke_fused_moe_mxfp6_kernel(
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
        variant=variant,
        codes8=codes8,
    )

    apply_moe_activation(
        activation, intermediate_cache2, intermediate_cache1.view(-1, N)
    )

    if expert_map is not None:
        intermediate_cache3.zero_()

    invoke_fused_moe_mxfp6_kernel(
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
        variant=variant,
        codes8=codes8,
    )

    ops.moe_sum(intermediate_cache3, out_hidden_states)

    return out_hidden_states


# ===========================================================================
# p6_uint4 coalesced fused-MoE (the perf fix; docs/gb10-lowbit-sparse-
# optimization.md §2).
#
# Keeps fp6 expert weights PACKED in the p6_uint4 layout (uint8, 5 codes per
# uint32 word along K, uint8 E8M0 group-32 scales) and decodes the B operand
# inside the GEMM K-loop. Unlike the quark-packed kernel above (4 codes / 3
# bytes, a SCATTERED two-byte gather that the GB10 measured at 6% of DRAM
# bandwidth and that forced the 8-bpp codes8 widening), here codes NEVER
# straddle a 32-bit boundary: word ``k // 5`` holds code ``k`` in bits
# ``[6*(k%5), +6)``, top 2 bits padding. So the B operand is a plain coalesced
# uint32 word load + shift+mask — 6.4 bpp resident AND coalesced (the exact
# coalescing property p3_uint4 proved at ~86% peak bandwidth, one width up).
#
# The fp6 decode (quark semantics, fused E8M0 scale, one exact power-of-two
# scaling) is byte-identical to the quark kernel's; only the unpack differs, so
# the result is bit-identical to the Tier-1 reference dequant. The pure-torch
# ``dequant_mxfp6_p6uint4`` twin of this index/decode math lives in
# ``mxfp6_dequant.py`` and is pinned against the reference dequant by the CPU
# suite; GPU kernel-vs-reference parity is exercised in the derived image.
# Kernel structure is the p6_uint4 analog of ``fused_moe_kernel_mxfp6``
# (== the MXFP3 p3_uint4 kernel with the fp6 minifloat decode).
# ===========================================================================
@triton.jit
def fused_moe_kernel_mxfp6_p6uint4(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # K is the LOGICAL reduction dim (fp6 codes per B row); the packed
    # uint32-word row is cdiv(K, 5) words long. B is viewed as uint32 words
    # (stride_bk counts WORDS, not bytes).
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    # Strides (B strides are in uint32 words)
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
    # fp6 element variant (e3m2: MANT_BITS=2/EXP_BIAS=3; e2m3: 3/1)
    MANT_BITS: tl.constexpr,
    EXP_BIAS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Fused-MoE GEMM with inline MXFP6 (p6_uint4) B-operand dequant.

    A: activations (*, K) in compute dtype. B: packed fp6 expert stack
    [E, N, cdiv(K,5)] viewed as uint32 words. b_scale: uint8 E8M0
    [E, N, K/group_size]. C: output (M_padded, top_k, N). Token/expert
    bookkeeping + SPLIT_K reduction are identical to ``fused_moe_kernel_mxfp6``.

    BLOCK_SIZE_K is a power of two (required by ``tl.arange``); it need NOT be a
    multiple of P6_CODES_PER_WORD. The word index and bit shift are computed
    from the ABSOLUTE k position each iteration, so the p6_uint4 decode is
    correct for any tile size (codes never straddle a word, per-element).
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

    # p6_uint4 base pointer for this (expert, n) tile. Codes never straddle a
    # word boundary, so the word index / bit shift for each lane are derived
    # from the ABSOLUTE k position inside the loop (below) -- valid for any
    # BLOCK_SIZE_K, no multiple-of-5 tile constraint needed.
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
        # Absolute k for each lane -> p6_uint4 word index + intra-word bit
        # shift. word = abs_k // 5, code occupies bits [6*(abs_k%5), +6).
        abs_k = k_start + offs_k
        word_idx = abs_k // _P6_CODES_PER_WORD
        code_shift = (abs_k % _P6_CODES_PER_WORD) * 6
        b_word_ptrs = b_base + word_idx[:, None] * stride_bk
        # Wide coalesced uint32 word load, then in-register 6-bit unpack.
        # Masked-out lanes read word 0 -> code 0 -> decodes to exactly 0.0.
        word = tl.load(b_word_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)
        code = (word >> code_shift[:, None]) & 0x3F

        b_scale_ptrs = (
            b_scale_ptr
            + off_experts * stride_bse
            + offs_bn[None, :] * stride_bsn
            + ((offs_k[:, None] + k_start) // group_size) * stride_bsk
        )
        scale_exp = tl.load(b_scale_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)

        # fp6 minifloat decode fused with the E8M0 group scale (quark
        # semantics, identical math to the byte-gather kernel). code 0 ->
        # mant 0 -> exactly 0.0, so masked-out lanes contribute nothing.
        exp_field = (code >> MANT_BITS) & ((1 << (5 - MANT_BITS)) - 1)
        mant = code & ((1 << MANT_BITS) - 1)
        mant = tl.where(exp_field == 0, mant, mant | (1 << MANT_BITS))
        mant = tl.where((code >> 5) == 1, -mant, mant)
        pow2 = (
            tl.maximum(exp_field, 1) - (EXP_BIAS + MANT_BITS) + scale_exp - 127
        )
        b = (mant.to(tl.float32) * tl.exp2(pow2.to(tl.float32))).to(compute_type)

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


def invoke_fused_moe_mxfp6_p6uint4_kernel(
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
    variant: str,
) -> None:
    e_bits, m_bits = FP6_VARIANTS[variant]
    bias = (1 << (e_bits - 1)) - 1
    K = A.size(1)
    N = B_packed.size(1)
    # B_packed is a uint8 tensor [E, N, cdiv(K,5)*4]; view it as uint32 words
    # [E, N, cdiv(K,5)] for the wide coalesced load.
    words_per_row = (K + P6_CODES_PER_WORD - 1) // P6_CODES_PER_WORD
    expected_bytes = words_per_row * P6_BYTES_PER_WORD
    if B_packed.size(2) != expected_bytes:
        raise ValueError(
            f"fp6 p6_uint4 B last dim {B_packed.size(2)} inconsistent with "
            f"K={K} (expected {expected_bytes} bytes = {words_per_row} words)"
        )
    if B_scale.size(2) != K // OCP_MX_BLOCK_SIZE:
        raise ValueError(
            f"fp6 scale shape {tuple(B_scale.shape)} inconsistent with K={K}"
        )
    assert topk_weights is not None or not mul_routed_weight
    assert sorted_token_ids.stride(0) == 1
    assert B_packed.dtype == torch.uint8 and B_packed.is_contiguous()

    E = B_packed.size(0)
    B_words = B_packed.view(torch.int32).reshape(E, N, words_per_row)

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

    fused_moe_kernel_mxfp6_p6uint4[grid](
        A,
        B_words,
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
        B_words.stride(0),
        B_words.stride(2),
        B_words.stride(1),
        c_kernel.stride(1),
        c_kernel.stride(2),
        B_scale.stride(0),
        B_scale.stride(2),
        B_scale.stride(1),
        group_size=OCP_MX_BLOCK_SIZE,
        MANT_BITS=m_bits,
        EXP_BIAS=bias,
        SPLIT_K=split_k,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        **cfg,
    )
    if split_k > 1:
        C.copy_(c_kernel.to(C.dtype))


def fused_experts_mxfp6_p6uint4(
    hidden_states: torch.Tensor,
    w13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    variant: str,
    activation: MoEActivation | str = MoEActivation.SILU,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    config_override: dict | None = None,
) -> torch.Tensor:
    """Fused MoE over p6_uint4-packed MXFP6 experts (W6A16, coalesced dequant).

    The coalesced analog of :func:`fused_experts_mxfp6`: same orchestration
    (align tokens -> GEMM1 -> gated activation -> GEMM2 -> weighted sum), but
    the B operand is read as uint32 words (5 fp6 codes/word, non-straddling)
    instead of the quark two-byte gather. ~6.4 bpp expert residency, coalesced.
    """
    if isinstance(activation, str):
        activation = MoEActivation.from_str(activation)
    if variant not in FP6_VARIANTS:
        raise ValueError(
            f"unknown fp6 variant {variant!r}; expected one of "
            f"{sorted(FP6_VARIANTS)}"
        )
    for name, t in (
        ("w13_packed", w13_packed),
        ("w2_packed", w2_packed),
        ("w13_scale", w13_scale),
        ("w2_scale", w2_scale),
    ):
        if t.dtype != torch.uint8:
            raise ValueError(f"{name} must be uint8, got {t.dtype}")
        if t.stride(-1) != 1:
            raise ValueError(f"{name} must be contiguous along its last dim")
    if hidden_states.dtype not in _COMPUTE_TYPES:
        raise ValueError(f"unsupported activation dtype {hidden_states.dtype}")
    assert hidden_states.is_contiguous(), "hidden_states must be contiguous"
    assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"

    num_tokens, K = hidden_states.size()
    E, N, _ = w13_packed.size()
    words_per_k = (K + P6_CODES_PER_WORD - 1) // P6_CODES_PER_WORD
    assert w13_packed.size(2) == words_per_k * P6_BYTES_PER_WORD, (
        f"hidden size mismatch: K={K} vs w13 packed {w13_packed.size(2)} bytes"
    )
    if global_num_experts == -1:
        global_num_experts = E
    top_k_num = topk_ids.size(1)
    M = num_tokens

    # Reuse the quark kernel's M-keyed block heuristic: the GEMM shapes and
    # bandwidth profile are identical (only the B unpack changed), and SPLIT_K
    # applies the same way. GB10 autotuning may refine these later.
    if config_override is not None:
        config_g1 = dict(config_override)
        config_g2 = dict(config_override)
    else:
        config_g1 = _mxfp6_moe_config(M, split_k_ok=True)
        config_g2 = _mxfp6_moe_config(M, split_k_ok=False)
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

    invoke_fused_moe_mxfp6_p6uint4_kernel(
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
        variant=variant,
    )

    apply_moe_activation(
        activation, intermediate_cache2, intermediate_cache1.view(-1, N)
    )

    if expert_map is not None:
        intermediate_cache3.zero_()

    invoke_fused_moe_mxfp6_p6uint4_kernel(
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
        variant=variant,
    )

    ops.moe_sum(intermediate_cache3, out_hidden_states)

    return out_hidden_states
