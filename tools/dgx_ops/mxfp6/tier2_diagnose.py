"""Isolate the Tier-2 fp6 kernel's bandwidth ceiling (GB10, unified LPDDR5X).

The roofline put the kernel at ~59% of a 240 GB/s measured peak at M>=8.
This finds WHY by staging the work and timing each stage at the real tile
pattern (w13/w2 shapes), against several bandwidth references:

  peak_copy        : best contiguous fp32 copy (effective DRAM ceiling)
  contiguous_u8    : load BLOCK_N x (BLOCK_K*3/4) packed bytes contiguously,
                     reduce (no decode, no dot) -> best fp6-byte-load rate
  gather_u8        : the current b_lo/b_hi two-byte gather, reduce only
                     -> what the production load path actually achieves
  gather_decode    : gather + full fp6 decode, reduce (no tl.dot)
                     -> adds the decode-ALU cost
  full             : gather + decode + tl.dot (= production)

If gather_u8 << contiguous_u8, the redundant two-byte gather is the cap and
a vectorized load is worth it. If gather_decode << gather_u8, the decode ALU
is the cap (LUT/simplification helps). If full << gather_decode, the bf16
dot dominates. Spec peak is 273 GB/s; both are printed.

Run in the derived image with GPUs + fork at /repo.
"""
import sys
import torch

sys.path.insert(0, "/repo")
from vllm.triton_utils import tl, triton

assert torch.cuda.is_available()
DEV = torch.device("cuda")
SPEC_PEAK = 273.0


def _time(fn, iters=100, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def peak_copy():
    best = 0.0
    for nbytes in (1 << 26, 1 << 27, 1 << 28):
        n = nbytes // 4
        a = torch.empty(n, dtype=torch.float32, device=DEV)
        b = torch.empty_like(a)
        ms = _time(lambda: b.copy_(a), iters=30)
        best = max(best, 2 * nbytes / (ms * 1e6))
    return best


@triton.jit
def _contig_u8(b_ptr, out_ptr, N, KB, stride_bn, stride_bk,
               BLOCK_N: tl.constexpr, BLOCK_KB: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_kb = tl.arange(0, BLOCK_KB)
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for k in range(0, tl.cdiv(KB, BLOCK_KB)):
        ptrs = b_ptr + offs_n[:, None] * stride_bn + (k * BLOCK_KB + offs_kb[None, :]) * stride_bk
        v = tl.load(ptrs, mask=offs_n[:, None] < N, other=0)
        acc += tl.sum(v.to(tl.int32), axis=1)
    tl.store(out_ptr + offs_n, acc, mask=offs_n < N)


@triton.jit
def _gather_u8(b_ptr, out_ptr, N, K, stride_bn, stride_bk,
               DECODE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    byte_lo = (offs_k * 3) // 4
    byte_hi = tl.minimum(byte_lo + 1, (offs_k // 4) * 3 + 2)
    code_shift = (offs_k * 6) % 8
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    base = b_ptr + offs_n[:, None] * stride_bn
    lo_ptrs = base + byte_lo[None, :] * stride_bk
    hi_ptrs = base + byte_hi[None, :] * stride_bk
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        lo = tl.load(lo_ptrs, mask=offs_n[:, None] < N, other=0)
        hi = tl.load(hi_ptrs, mask=offs_n[:, None] < N, other=0)
        code = ((lo.to(tl.int32) | (hi.to(tl.int32) << 8)) >> code_shift[None, :]) & 0x3F
        if DECODE:
            exp_field = (code >> 3) & 0x3
            mant = code & 0x7
            mant = tl.where(exp_field == 0, mant, mant | 8)
            mant = tl.where((code >> 5) == 1, -mant, mant)
            pow2 = tl.maximum(exp_field, 1) - 4 - 127
            val = mant.to(tl.float32) * tl.exp2(pow2.to(tl.float32))
            acc += tl.sum(val, axis=1)
        else:
            acc += tl.sum(code.to(tl.float32), axis=1)
        lo_ptrs += (BLOCK_K * 3 // 4) * stride_bk
        hi_ptrs += (BLOCK_K * 3 // 4) * stride_bk
    tl.store(out_ptr + offs_n, acc, mask=offs_n < N)


def main():
    peak = peak_copy()
    print(f"[diag] measured copy peak: {peak:.0f} GB/s  (spec {SPEC_PEAK:.0f})")
    BN, BK = 64, 64
    for (N, K, tag) in ((1024, 2048, "w13"), (2048, 512, "w2")):
        KB = K * 3 // 4
        # one full expert weight read; bytes = N*KB
        bytes_read = N * KB
        B = torch.randint(0, 256, (N, KB), dtype=torch.uint8, device=DEV)
        outn = torch.empty(N, dtype=torch.int32, device=DEV)
        outf = torch.empty(N, dtype=torch.float32, device=DEV)
        gN = (triton.cdiv(N, BN),)

        # BLOCK_KB must be a power of 2 (tl.arange); 64 contiguous bytes per
        # step measures the coalesced-load ceiling for the same byte volume.
        ms_c = _time(lambda: _contig_u8[gN](B, outn, N, KB, B.stride(0), B.stride(1),
                                            BLOCK_N=BN, BLOCK_KB=64))
        ms_g = _time(lambda: _gather_u8[gN](B, outf, N, K, B.stride(0), B.stride(1),
                                           False, BLOCK_N=BN, BLOCK_K=BK))
        ms_gd = _time(lambda: _gather_u8[gN](B, outf, N, K, B.stride(0), B.stride(1),
                                            True, BLOCK_N=BN, BLOCK_K=BK))

        def bw(ms):
            return bytes_read / (ms * 1e6)
        print(f"[diag] {tag} N={N} K={K} (1 expert, {bytes_read/1e6:.1f} MB packed)")
        print(f"[diag]   contiguous_u8 : {ms_c*1e3:7.1f}us  {bw(ms_c):6.0f} GB/s  "
              f"{100*bw(ms_c)/peak:4.0f}%meas {100*bw(ms_c)/SPEC_PEAK:4.0f}%spec")
        print(f"[diag]   gather_u8     : {ms_g*1e3:7.1f}us  {bw(ms_g):6.0f} GB/s  "
              f"{100*bw(ms_g)/peak:4.0f}%meas")
        print(f"[diag]   gather_decode : {ms_gd*1e3:7.1f}us  {bw(ms_gd):6.0f} GB/s  "
              f"(decode adds {100*(ms_gd-ms_g)/ms_g:.0f}%)")
    print("DIAG_OK")


main()
