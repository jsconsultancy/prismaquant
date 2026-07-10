"""Decode-regime roofline for the Tier-2 fp6 MoE kernel.

Answers "how much can tuning buy?": times a single expert GEMM at
decode-ish M against the bytes it must read, and reports achieved DRAM
bandwidth vs the GB10 peak. If we are far below peak, the inline-decode /
pipelining is the bottleneck (tunable); if near peak, the kernel is
bandwidth-saturated and only a narrower format or fewer bytes helps.

Compares fp6 (Tier-2 kernel) against an fp8-weight and bf16-weight read of
the same logical [N,K] to anchor the floor. Run in the derived image with
GPUs, fork at /repo.
"""
import sys
import torch

sys.path.insert(0, "/repo")
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
try:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_fused_moe_triton import (  # noqa: E501
        invoke_fused_moe_mxfp6_kernel, _mxfp6_moe_config,
    )
except ImportError:  # g5 in-tree layout: MoE modules live under compressed_tensors_moe/
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.mxfp6_fused_moe_triton import (  # noqa: E501
        invoke_fused_moe_mxfp6_kernel, _mxfp6_moe_config,
    )
from vllm.triton_utils import tl
from prismaquant.export_native_compressed import quantize_dequantize_mxfp6_packed

assert torch.cuda.is_available()
DEV = torch.device("cuda")

# Measure effective peak DRAM bandwidth with a big contiguous copy.
def measured_peak_gbs():
    n = 1 << 28  # 256M elements * 4B = 1 GiB
    a = torch.empty(n, dtype=torch.float32, device=DEV)
    b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    iters = 20
    for _ in range(iters):
        b.copy_(a)
    e.record(); torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    bytes_moved = 2 * n * 4  # read + write
    return bytes_moved / (ms * 1e6)


def time_fp6_expert(M, N, K, iters=50):
    E = 8  # a few experts so tokens spread; M tokens total pre-topk
    W = torch.randn(E, N, K) * 0.5
    wp, ws = quantize_dequantize_mxfp6_packed(W, "MXFP6_E2M3")
    wp, ws = wp.to(DEV), ws.to(DEV)
    A = (torch.randn(M, K, device=DEV) * 0.5).to(torch.bfloat16)
    topk_ids = (torch.arange(M, device=DEV) % E).unsqueeze(1).to(torch.int32)
    topk_w = torch.ones(M, 1, device=DEV)
    cfg = _mxfp6_moe_config(M)
    sids, eids, npp = moe_align_block_size(topk_ids, cfg["BLOCK_SIZE_M"], E, None,
                                           ignore_invalid_experts=True)
    C = torch.empty(M, 1, N, dtype=torch.bfloat16, device=DEV)
    def run():
        invoke_fused_moe_mxfp6_kernel(A, wp, C, ws, topk_w, sids, eids, npp,
                                      mul_routed_weight=False, top_k=1,
                                      config=cfg, compute_type=tl.bfloat16,
                                      variant="fp6_e2m3")
    for _ in range(5):
        run()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        run()
    e.record(); torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    # Each of M tokens hits 1 expert here; bytes = M_per_expert weight reads.
    # Decode floor: every activated expert's full [N,K] weight read once.
    active = min(M, E)
    fp6_bytes = active * (N * K * 6 // 8 + N * (K // 32))
    fp8_bytes = active * (N * K + N * (K // 32))
    bf16_bytes = active * (N * K * 2)
    return ms, fp6_bytes, fp8_bytes, bf16_bytes


peak = measured_peak_gbs()
print(f"[roofline] measured peak DRAM bandwidth: {peak:.0f} GB/s")
print(f"[roofline] {'shape':>16} {'M':>4} {'kernel_us':>10} "
      f"{'fp6 GB/s':>9} {'%peak':>6} | fp8-floor-us fp6-floor-us")
for (N, K, tag) in ((1024, 2048, "w13(2I,H)"), (2048, 512, "w2(H,I)")):
    for M in (1, 4, 8, 16, 32):
        ms, fp6_b, fp8_b, bf16_b = time_fp6_expert(M, N, K)
        gbs = fp6_b / (ms * 1e6)
        fp8_floor = fp8_b / (peak * 1e3)   # us
        fp6_floor = fp6_b / (peak * 1e3)
        print(f"[roofline] {tag:>16} {M:>4} {ms*1e3:>10.1f} "
              f"{gbs:>9.0f} {100*gbs/peak:>5.0f}% | "
              f"{fp8_floor:>11.1f} {fp6_floor:>11.1f}")
print("ROOFLINE_OK")
