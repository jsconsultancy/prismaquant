# SPDX-License-Identifier: Apache-2.0
# [mxfp3-patch] PrismaQuant spark-improvements MXFP3 Tier-2 serving kernels.
"""Triton fused-MoE kernels with inline MXFP3 dequant (Tier-2, p3_uint4).

Keeps fp3_e2m0 expert weights PACKED in GPU memory (uint8, 10 codes per
uint32 word along K, uint8 E8M0 group-32 scales) and decodes the B operand
inside the GEMM K-loop. Expert residency for the fp3 share is ~3.25 bpp
(3 weight + 0.25 scale) vs MXFP6's ~6.5 bpp and NVFP4's ~4.5 bpp, and the
spike proved the p3_uint4 layout streams at ~86% of peak DRAM bandwidth
(~1.35x NVFP4 weights/sec) — the win on these bandwidth-bound shapes.

Why no byte gather (unlike the MXFP6 kernel)
============================================
In the p3_uint4 layout codes NEVER straddle a 32-bit boundary: word
``k // 10`` holds code ``k`` in bits ``[3*(k%10), 3*(k%10)+3)``, top 2 bits
padding. So the B operand is read as plain uint32 words (the spike's
128-bit ``uint4`` load is the compiler widening four consecutive such word
loads) and every code is a single shift+mask — no second clamped byte, no
scattered two-byte gather. This is exactly the coalescing property that the
MXFP6 path could only get by expanding to 8-bpp ``codes8``; p3_uint4 keeps
the 3-bpp packing AND the coalesced load.

Decode (fp3_e2m0, bias=1, no mantissa, no inf/nan) fused with the E8M0
group scale into one exact power-of-two scaling::

    value = (e == 0) ? 0 : sign * 2**(e - EXP_BIAS + scale_byte - 127)

All intermediates are normal fp32, so the result is bit-identical to the
Tier-1 reference dequant (``mxfp3_dequant.dequant_mxfp3``) ahead of the dot.

The pure-torch ``dequant_mxfp3_inreg`` twin of this index/decode math lives
in ``mxfp3_dequant.py`` and is pinned against the reference dequant by the
CPU suite; GPU kernel-vs-reference parity is exercised in the derived image.

Kernel structure is the MXFP3 analog of ``mxfp6_fused_moe_triton`` (itself
adapted from vLLM's ``fused_moe_kernel_gptq_awq``): same token/expert
bookkeeping, same SPLIT_K reduction, only the B-operand unpack changed.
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
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp3_dequant import (  # noqa: E501
    BYTES_PER_WORD,
    CODES_PER_WORD,
    FP3_VARIANTS,
    OCP_MX_BLOCK_SIZE,
)
from vllm.triton_utils import tl, triton

__all__ = ["fused_experts_mxfp3"]

# Triton 3.x forbids reading a plain module global from inside a @triton.jit
# function; the codes-per-word constant must be wrapped with tl.constexpr(...)
# (the call form, NOT a `: tl.constexpr` annotation) to be readable in the
# kernel body (index math). Pinned to the dequant CODES_PER_WORD value.
try:
    _CODES_PER_WORD = tl.constexpr(CODES_PER_WORD)
except TypeError:  # Triton disabled at import (no GPU, e.g. image verify-import) — unused there
    _CODES_PER_WORD = CODES_PER_WORD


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
def fused_moe_kernel_mxfp3(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions. K is the LOGICAL reduction dim (fp3 codes per B
    # row); the packed uint32-word row is cdiv(K, 10) words long and the
    # packed byte row is cdiv(K, 10) * 4 bytes long. B is viewed as uint32
    # words (stride_bk counts WORDS, not bytes).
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
    # fp3 element variant (e2m0: EXP_BITS=2, EXP_BIAS=1, no mantissa)
    EXP_BITS: tl.constexpr,
    EXP_BIAS: tl.constexpr,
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
    """Fused-MoE GEMM with inline MXFP3 (p3_uint4) B-operand dequant.

    A: activations (*, K) in compute dtype. B: packed fp3 expert stack
    [E, N, cdiv(K,10)] viewed as uint32 words. b_scale: uint8 E8M0
    [E, N, K/group_size]. C: output (M_padded, top_k, N). Token/expert
    bookkeeping is identical to ``fused_moe_kernel_mxfp6``.

    BLOCK_SIZE_K is a power of two (required by ``tl.arange``); it need NOT be a
    multiple of CODES_PER_WORD. The word index and bit shift are computed from
    the ABSOLUTE k position each iteration, so the p3_uint4 decode is correct for
    any tile size (codes never straddle a word, that property is per-element).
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

    # p3_uint4 base pointer for this (expert, n) tile. Codes never straddle a
    # word boundary, so the word index and bit shift for each lane are derived
    # from the ABSOLUTE k position inside the loop (below) -- valid for any
    # BLOCK_SIZE_K, no multiple-of-10 tile constraint needed.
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
        # Absolute k for each lane -> p3_uint4 word index + intra-word bit
        # shift. word = abs_k // 10, code occupies bits [3*(abs_k%10), +3).
        abs_k = k_start + offs_k
        word_idx = abs_k // _CODES_PER_WORD
        code_shift = (abs_k % _CODES_PER_WORD) * 3
        b_word_ptrs = b_base + word_idx[:, None] * stride_bk
        # Wide uint32 word load (the spike's 128-bit p3_uint4 read), then
        # in-register 3-bit unpack. Masked-out lanes read word 0 -> code 0.
        word = tl.load(b_word_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)
        code = (word >> code_shift[:, None]) & 0x7

        b_scale_ptrs = (
            b_scale_ptr
            + off_experts * stride_bse
            + offs_bn[None, :] * stride_bsn
            + ((offs_k[:, None] + k_start) // group_size) * stride_bsk
        )
        scale_exp = tl.load(b_scale_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)

        # fp3_e2m0 decode fused with the E8M0 group scale. e == 0 (codes 0
        # and 4) decode to exactly 0.0; masked-out lanes (code 0) likewise.
        sign = tl.where((code >> EXP_BITS) == 1, -1.0, 1.0)
        exp_field = code & ((1 << EXP_BITS) - 1)
        pow2 = exp_field - EXP_BIAS + scale_exp - 127
        b = tl.where(
            exp_field == 0,
            tl.zeros_like(sign),
            sign * tl.exp2(pow2.to(tl.float32)),
        ).to(compute_type)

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


def _mxfp3_moe_config(M: int, split_k_ok: bool = False) -> dict[str, int]:
    """Block config, GB10-swept on the Qwopus3.6-35B-A3B GEMM1 shapes
    (E=256, H=2048, I=512, top_k=8; tools/dgx_ops/mxfp3/gpu_bench_sweep.py +
    gpu_sweep_large.py, 2026-06-27).

    BLOCK_SIZE_K is a power of two (required by ``tl.arange``); it does NOT need
    to be a multiple of CODES_PER_WORD because the kernel derives the p3_uint4
    word index / bit shift from the absolute k position per element. group_size
    (32) must still divide BLOCK_SIZE_K so the E8M0 scale gather is a single
    load per tile.

    Swept regimes (best of full BM/BN/BK/SPLIT_K/num_warps grids). There is a
    real bandwidth->compute transition near M~2048: at/below it the GEMM is
    DRAM-bound and wants the WIDE BK128 single-pass read of the long K=2048
    (~29 GB/s ~= the 44.8 GB/s pure-read ceiling, only ~7-13% of the bf16
    roofline); above it the GEMM goes compute-bound and wants BM128/BK32:
      - decode M<=256 (split_k_ok): BN32/BK128/SPLIT_K=1. 29.2 GB/s = 65% of
        the read ceiling; beat the prior BK64+SPLIT_K=4 default 248 vs 354 us
        (+43%). SPLIT_K=1 also drops the fp32 atomic-add buffer.
      - mid 256<M<=2048: BM64/BN32/BK128/nw4 (same wide-read, bandwidth-bound;
        M=512 7.89 ms @ 29.4 GB/s, M=1024 8.32 ms @ 27.8 GB/s -- vs the prior
        BN64/BK32 mid-tile ~10.3 ms, +25%).
      - prefill M>2048: BM128/BN64/BK32/nw4 is compute-bound (28% of the bf16
        tensor-core roofline; only ~5% of nominal BW) -- the inline exp2 dequant
        per element is the ALU cost, NOT a bandwidth wall. M=4096 15.6 ms vs the
        prior BK64/nw8 default 17.5 ms (+12%).
    """
    if M > 2048:
        # Prefill is compute/ALU-bound (28% bf16 roofline); the narrow BK32
        # tile with nw4 minimizes the per-element exp2 dequant overhead.
        return {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8, "SPLIT_K": 1, "num_warps": 4, "num_stages": 3,
        }
    if M > 256:
        # Mid range is still DRAM-bound: the wide BK128 single-pass read wins
        # (matches the decode tile, scaled to BM64). ~29 GB/s ~= read ceiling.
        return {
            "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8, "SPLIT_K": 1, "num_warps": 4, "num_stages": 3,
        }
    if split_k_ok:
        # Decode GEMM1 (long K, no routed weight): the wide BK128 single-pass
        # read beat split-K decisively in the GB10 sweep (29.2 GB/s, 65% of the
        # pure-read ceiling). SPLIT_K=1 also avoids the fp32 atomic-add buffer.
        return {
            "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 1, "SPLIT_K": 1, "num_warps": 4,
            "num_stages": 3,
        }
    # Decode GEMM2 / routed (split-K disallowed): wide BK128 single-pass too.
    return {
        "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1, "SPLIT_K": 1, "num_warps": 4, "num_stages": 3,
    }


def invoke_fused_moe_mxfp3_kernel(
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
    e_bits, m_bits = FP3_VARIANTS[variant]
    bias = (1 << (e_bits - 1)) - 1
    K = A.size(1)
    N = B_packed.size(1)
    # B_packed is a uint8 tensor [E, N, cdiv(K,10)*4]; view it as uint32
    # words [E, N, cdiv(K,10)] for the wide coalesced load.
    words_per_row = (K + CODES_PER_WORD - 1) // CODES_PER_WORD
    expected_bytes = words_per_row * BYTES_PER_WORD
    if B_packed.size(2) != expected_bytes:
        raise ValueError(
            f"fp3 B last dim {B_packed.size(2)} inconsistent with K={K} "
            f"(expected {expected_bytes} bytes = {words_per_row} words)"
        )
    if B_scale.size(2) != K // OCP_MX_BLOCK_SIZE:
        raise ValueError(
            f"fp3 scale shape {tuple(B_scale.shape)} inconsistent with K={K}"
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

    fused_moe_kernel_mxfp3[grid](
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
        EXP_BITS=e_bits,
        EXP_BIAS=bias,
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


def fused_experts_mxfp3(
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
    """Fused MoE over p3_uint4-packed MXFP3 experts (W3A16, inline dequant).

    Orchestration mirrors ``fused_experts_mxfp6`` / vLLM's
    ``fused_experts_impl``: align tokens to expert blocks, GEMM1 (w13),
    gated activation, GEMM2 (w2), weighted sum over top_k. Activations stay
    in the model compute dtype throughout.
    """
    if isinstance(activation, str):
        activation = MoEActivation.from_str(activation)
    if variant not in FP3_VARIANTS:
        raise ValueError(
            f"unknown fp3 variant {variant!r}; expected one of "
            f"{sorted(FP3_VARIANTS)}"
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
    words_per_k = (K + CODES_PER_WORD - 1) // CODES_PER_WORD
    assert w13_packed.size(2) == words_per_k * BYTES_PER_WORD, (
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
        config_g1 = _mxfp3_moe_config(M, split_k_ok=True)
        config_g2 = _mxfp3_moe_config(M, split_k_ok=False)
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

    invoke_fused_moe_mxfp3_kernel(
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

    invoke_fused_moe_mxfp3_kernel(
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
