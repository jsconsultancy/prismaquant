"""Autotune sweep for the Tier-2 fp6 MoE GEMM, including a split-K variant.

Maps the achievable decode/throughput ceiling empirically before any
production kernel change (per the 2026-06-13 roofline: the current kernel
runs at 15-22% of DRAM bandwidth single-stream, ~62-65% at M>=8). Sweeps
SPLIT_K x block tiles x warps x stages at the real Qwopus3.6-35B expert
shapes (w13 N=1024 K=2048, w2 N=2048 K=512) across M in {1,4,8,16,32,64},
verifies every timed config against a torch reference (invalid configs are
discarded, not ranked), and reports the best achievable aggregate
bandwidth + winning config per (shape, M) vs the shipped heuristic.

Self-contained kernel (does not touch the production
mxfp6_fused_moe_triton): one expert per token (active = min(M, E)), fp32
output, atomic-add accumulation when SPLIT_K > 1. Isolates GEMM1-style
matmul perf (no routed-weight / moe_sum), which is what the tuning targets.

Run in the derived image with GPUs + fork at /repo.
"""
import sys
import torch

sys.path.insert(0, "/repo")
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
    dequant_mxfp6,
)
from vllm.triton_utils import tl, triton
from prismaquant.export_native_compressed import quantize_dequantize_mxfp6_packed

assert torch.cuda.is_available()
DEV = torch.device("cuda")


@triton.jit
def _moe_fp6_splitk_kernel(
    a_ptr, b_ptr, c_ptr, b_scale_ptr,
    sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_padded_ptr,
    N: tl.constexpr, K: tl.constexpr, EM, num_valid_tokens,
    stride_am, stride_ak, stride_be, stride_bk, stride_bn,
    stride_cm, stride_cn, stride_bse, stride_bsk, stride_bsn,
    group_size: tl.constexpr, MANT_BITS: tl.constexpr, EXP_BIAS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr, top_k: tl.constexpr, compute_type: tl.constexpr,
):
    tl.static_assert(BLOCK_SIZE_K % 4 == 0)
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
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am
        + (pid_k * BLOCK_SIZE_K + offs_k[None, :]) * stride_ak
    )
    byte_lo = (offs_k * 3) // 4
    byte_hi = tl.minimum(byte_lo + 1, (offs_k // 4) * 3 + 2)
    code_shift = (offs_k * 6) % 8
    b_base = b_ptr + off_experts * stride_be + offs_bn[None, :] * stride_bn
    b_lo_ptrs = b_base + (pid_k * (BLOCK_SIZE_K * 3 // 4) + byte_lo[:, None]) * stride_bk
    b_hi_ptrs = b_base + (pid_k * (BLOCK_SIZE_K * 3 // 4) + byte_hi[:, None]) * stride_bk

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    k_block = pid_k
    n_k_blocks = tl.cdiv(K, BLOCK_SIZE_K)
    for _ in range(0, tl.cdiv(n_k_blocks - pid_k, SPLIT_K)):
        k_start = k_block * BLOCK_SIZE_K
        k_mask = offs_k < (K - k_start)
        a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k_start),
                    other=0.0)
        b_lo = tl.load(b_lo_ptrs, mask=k_mask[:, None], other=0)
        b_hi = tl.load(b_hi_ptrs, mask=k_mask[:, None], other=0)
        code = ((b_lo.to(tl.int32) | (b_hi.to(tl.int32) << 8)) >> code_shift[:, None]) & 0x3F
        b_scale_ptrs = (b_scale_ptr + off_experts * stride_bse
                        + offs_bn[None, :] * stride_bsn
                        + ((k_start + offs_k[:, None]) // group_size) * stride_bsk)
        scale_exp = tl.load(b_scale_ptrs, mask=k_mask[:, None], other=0).to(tl.int32)
        exp_field = (code >> MANT_BITS) & ((1 << (5 - MANT_BITS)) - 1)
        mant = code & ((1 << MANT_BITS) - 1)
        mant = tl.where(exp_field == 0, mant, mant | (1 << MANT_BITS))
        mant = tl.where((code >> 5) == 1, -mant, mant)
        pow2 = tl.maximum(exp_field, 1) - (EXP_BIAS + MANT_BITS) + scale_exp - 127
        b = (mant.to(tl.float32) * tl.exp2(pow2.to(tl.float32))).to(compute_type)
        accumulator = tl.dot(a, b, acc=accumulator)
        k_block += SPLIT_K
        a_ptrs += SPLIT_K * BLOCK_SIZE_K * stride_ak
        b_lo_ptrs += SPLIT_K * (BLOCK_SIZE_K * 3 // 4) * stride_bk
        b_hi_ptrs += SPLIT_K * (BLOCK_SIZE_K * 3 // 4) * stride_bk

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    if SPLIT_K == 1:
        tl.store(c_ptrs, accumulator, mask=c_mask)
    else:
        tl.atomic_add(c_ptrs, accumulator, mask=c_mask)


# (BM, BN, BK, warps, stages)
TILES = [
    (16, 32, 64, 4, 3), (16, 64, 32, 4, 3), (16, 64, 64, 4, 4),
    (16, 128, 64, 4, 4), (32, 64, 64, 4, 3), (32, 128, 64, 8, 3),
    (64, 64, 32, 4, 3), (64, 64, 64, 8, 3), (64, 128, 64, 8, 3),
    (64, 128, 64, 8, 4),
]
SPLIT_KS = [1, 2, 4, 8]
M_VALUES = [1, 4, 8, 16, 32, 64]
SHAPES = [(1024, 2048, "w13"), (2048, 512, "w2")]


def measured_peak_gbs():
    n = 1 << 28
    a = torch.empty(n, dtype=torch.float32, device=DEV)
    b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(20):
        b.copy_(a)
    e.record(); torch.cuda.synchronize()
    return 2 * n * 4 / (s.elapsed_time(e) / 20 * 1e6)


def run_cfg(A, wp, ws, dqT, sids, eids, npp, M, N, K, cfg, ref):
    bm, bn, bk, warps, stages, sk = cfg
    C = torch.zeros(M, 1, N, dtype=torch.float32, device=DEV)
    grid = (triton.cdiv(min(sids.numel(), M * bm), bm) * triton.cdiv(N, bn), sk)
    def launch():
        _moe_fp6_splitk_kernel[grid](
            A, wp, C, ws, sids, eids, npp, N, K, sids.numel(), M,
            A.stride(0), A.stride(1), wp.stride(0), wp.stride(2), wp.stride(1),
            C.stride(1), C.stride(2), ws.stride(0), ws.stride(2), ws.stride(1),
            group_size=32, MANT_BITS=3, EXP_BIAS=1,
            BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk, GROUP_SIZE_M=1,
            SPLIT_K=sk, top_k=1, compute_type=tl.bfloat16,
            num_warps=warps, num_stages=stages,
        )
    try:
        C.zero_(); launch(); torch.cuda.synchronize()
    except Exception:
        return None, False
    ok = torch.allclose(C.squeeze(1), ref, rtol=2e-2, atol=2e-2)
    for _ in range(5):
        C.zero_(); launch()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    iters = 50
    for _ in range(iters):
        C.zero_(); launch()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters, ok


def main():
    peak = measured_peak_gbs()
    print(f"[autotune] measured peak DRAM bandwidth: {peak:.0f} GB/s")
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_fused_moe_triton import _mxfp6_moe_config  # noqa: E501
    except ImportError:  # g5 in-tree layout: MoE modules live under compressed_tensors_moe/
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.mxfp6_fused_moe_triton import _mxfp6_moe_config  # noqa: E501
    E = 8
    summary = []
    for (N, K, tag) in SHAPES:
        W = torch.randn(E, N, K) * 0.5
        wp, ws = quantize_dequantize_mxfp6_packed(W, "MXFP6_E2M3")
        wp, ws = wp.to(DEV), ws.to(DEV)
        dq = dequant_mxfp6(wp, ws, "fp6_e2m3", torch.bfloat16)  # [E,N,K]
        active = lambda M: min(M, E)
        fp6_bytes = lambda M: active(M) * (N * K * 6 // 8 + N * (K // 32))
        for M in M_VALUES:
            torch.manual_seed(M)
            A = (torch.randn(M, K, device=DEV) * 0.5).to(torch.bfloat16)
            topk_ids = (torch.arange(M, device=DEV) % E).unsqueeze(1).to(torch.int32)
            ref = torch.stack([A[i].float() @ dq[i % E].float().T for i in range(M)])
            best = None
            for (bm, bn, bk, warps, stages) in TILES:
                cur = _mxfp6_moe_config(M)
                for sk in SPLIT_KS:
                    if bk * sk > K and sk > 1:
                        continue
                    sids, eids, npp = moe_align_block_size(
                        topk_ids, bm, E, None, ignore_invalid_experts=True)
                    ms, ok = run_cfg(A, wp, ws, dq, sids, eids, npp, M, N, K,
                                     (bm, bn, bk, warps, stages, sk), ref)
                    if ms is None or not ok:
                        continue
                    gbs = fp6_bytes(M) / (ms * 1e6)
                    if best is None or ms < best[0]:
                        best = (ms, gbs, (bm, bn, bk, warps, stages, sk))
            # current heuristic baseline (sk=1)
            cur = _mxfp6_moe_config(M)
            sids, eids, npp = moe_align_block_size(
                topk_ids, cur["BLOCK_SIZE_M"], E, None, ignore_invalid_experts=True)
            cms, cok = run_cfg(A, wp, ws, dq, sids, eids, npp, M, N, K,
                               (cur["BLOCK_SIZE_M"], cur["BLOCK_SIZE_N"],
                                cur["BLOCK_SIZE_K"], cur.get("num_warps", 4),
                                cur.get("num_stages", 3), 1), ref)
            cur_gbs = fp6_bytes(M) / (cms * 1e6) if cms else 0
            bms, bgbs, bcfg = best
            print(f"[autotune] {tag:>4} M={M:>3} | current {cms*1e3:7.1f}us "
                  f"{100*cur_gbs/peak:4.0f}%peak -> best {bms*1e3:7.1f}us "
                  f"{100*bgbs/peak:4.0f}%peak  speedup {cms/bms:4.2f}x  "
                  f"cfg(BM{bcfg[0]} BN{bcfg[1]} BK{bcfg[2]} w{bcfg[3]} s{bcfg[4]} "
                  f"splitK{bcfg[5]})")
            summary.append((tag, M, round(cms/bms, 3), bcfg,
                            round(100*bgbs/peak)))
    print("[autotune] SUMMARY", summary)
    print("AUTOTUNE_OK")


main()
