"""GPU parity + speed for the dense MXFP6 Tier-2 Linear (Qwen3.6-27B-class).

1. fused_mxfp6_linear (codes8 and packed) vs the Tier-1 reference
   (dequant_mxfp6 -> F.linear): bit-exact relative to F.linear on the SAME
   bf16-dequantized weight (the kernel decodes identically; only the GEMM
   accumulation order differs -> tight tolerance).
2. codes8 == packed (bit-identical: same codes/decode).
3. codes8 vs packed kernel timing at dense shapes.

Run in the derived image with GPUs + fork at /repo.
"""
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, "/repo")
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
    dequant_mxfp6,
    repack_fp6_to_codes,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_linear_triton import (  # noqa: E501
    fused_mxfp6_linear,
)
from prismaquant.export_native_compressed import quantize_dequantize_mxfp6_packed

assert torch.cuda.is_available()
DEV = torch.device("cuda")
VARIANTS = (("MXFP6_E3M2", "fp6_e3m2"), ("MXFP6_E2M3", "fp6_e2m3"))


def check():
    # Qwen3.6-27B-dense-ish projection shapes (N out, K in).
    for (N, K) in ((4096, 5120), (5120, 5120), (13824, 5120)):
        torch.manual_seed(N + K)
        W = torch.randn(N, K) * 0.5
        for fmt, variant in VARIANTS:
            wp, ws = quantize_dequantize_mxfp6_packed(W, fmt)
            wp, ws = wp.to(DEV), ws.to(DEV)
            codes = repack_fp6_to_codes(wp)
            wdq = dequant_mxfp6(wp, ws, variant, torch.bfloat16)  # [N,K]
            for M in (1, 16, 512):
                x = (torch.randn(M, K) * 0.3).to(torch.bfloat16).to(DEV)
                ref = F.linear(x, wdq)
                yp = fused_mxfp6_linear(x, wp, ws, variant)
                yc = fused_mxfp6_linear(x, codes, ws, variant)
                if not torch.equal(yp, yc):
                    raise AssertionError(f"codes8!=packed {fmt} N={N} M={M}")
                rel = (yc.float() - ref.float()).norm() / ref.float().norm()
                assert rel <= 2e-2, f"{fmt} N={N} M={M} relL2={rel:.2e}"
            print(f"[dense] {fmt} N={N} K={K}: codes8==packed, vs Tier-1 ref OK")

    # timing at a representative dense shape
    N, K = 13824, 5120
    W = torch.randn(N, K) * 0.5
    wp, ws = quantize_dequantize_mxfp6_packed(W, "MXFP6_E2M3")
    wp, ws = wp.to(DEV), ws.to(DEV)
    codes = repack_fp6_to_codes(wp)
    wdq = dequant_mxfp6(wp, ws, "fp6_e2m3", torch.bfloat16)
    for M in (1, 16, 256):
        x = (torch.randn(M, K) * 0.3).to(torch.bfloat16).to(DEV)

        def t(fn):
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(50):
                fn()
            e.record(); torch.cuda.synchronize()
            return s.elapsed_time(e) / 50
        tp = t(lambda: fused_mxfp6_linear(x, wp, ws, "fp6_e2m3"))
        tc = t(lambda: fused_mxfp6_linear(x, codes, ws, "fp6_e2m3"))
        tb = t(lambda: F.linear(x, wdq))
        print(f"[dense] M={M:>4}: packed {tp*1e3:6.1f}us  codes8 {tc*1e3:6.1f}us  "
              f"bf16(F.linear) {tb*1e3:6.1f}us  codes8-vs-packed {tp/tc:.2f}x")
    print("DENSE_LINEAR_GPU_CHECK_OK")


check()
