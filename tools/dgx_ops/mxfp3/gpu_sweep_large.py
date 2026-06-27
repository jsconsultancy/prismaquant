#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Large-M (prefill) config sweep for the MXFP3 GEMM1 + a roofline check.

The decode (M=1) GEMM1 was already swept (gpu_bench_sweep.py): best ~29 GB/s vs
a 44.8 GB/s pure-read ceiling on the same tensor. This sweeps the OTHER regime
flagged as worst by gpu_test_mxfp3 (M=4096 GEMM1-iso = 3.5% peak / 24 ms) to see
if it is compute-bound (expected, fine) or a bad tile.

For M=4096 the GEMM has real FLOPs: GEMM1 is [M*topk, K]x[K,N] per expert with
the tokens partitioned across experts. We report BOTH effective weight-GB/s and
effective TFLOP/s so the compute-vs-bandwidth regime is explicit. Self-contained;
same import shim as gpu_test_mxfp3.py.
"""
import importlib.util
import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PEAK_GBPS = 273.0
PEAK_BF16_TFLOPS = 31.5   # GB10 bf16 dense tensor-core (approx; for %roofline)


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


dq = _load("mxfp3_dequant_scratch", "mxfp3_dequant.py")
sys.modules["vllm.model_executor.layers.quantization.compressed_tensors"
            ".schemes.mxfp3_dequant"] = dq
ker = _load("mxfp3_fused_moe_scratch", "mxfp3_fused_moe_triton.py")
gt = _load("gpu_test_scratch", "gpu_test_mxfp3.py")

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size)
from vllm.triton_utils import tl


def main():
    torch.manual_seed(0)
    dev = "cuda"
    gt.dq = dq
    E, H, I, topk = 256, 2048, 512, 8
    N13, K13 = 2 * I, H
    variant = "fp3_e2m0"
    w13 = (torch.randn(E, N13, K13, device=dev) * 0.1)
    w13_packed, w13_scale = gt.quantize_fp3_e2m0(w13, dq)

    Mb = int(os.environ.get("MB", "4096"))
    hb = torch.randn(Mb, H, device=dev, dtype=torch.bfloat16) * 0.5
    lg = torch.randn(Mb, E, device=dev)
    tw, ti = torch.topk(torch.softmax(lg, -1), topk, -1)
    tw = (tw / tw.sum(-1, keepdim=True)).to(torch.float32).contiguous()
    ti = ti.to(torch.int32).contiguous()

    w_bytes = w13_packed.numel() + w13_scale.numel()      # all experts touched
    a_bytes = Mb * H * 2
    c_bytes = Mb * topk * N13 * 2
    flops = 2.0 * Mb * topk * N13 * K13                    # GEMM1 MACs*2

    def bench(cfg):
        cache = torch.empty(Mb, topk, N13, device=dev, dtype=torch.bfloat16)
        s, e, n = moe_align_block_size(ti, cfg["BLOCK_SIZE_M"], E, None,
                                       ignore_invalid_experts=True)

        def call():
            ker.invoke_fused_moe_mxfp3_kernel(
                hb, w13_packed, cache, w13_scale, tw, s, e, n,
                mul_routed_weight=False, top_k=topk, config=dict(cfg),
                compute_type=tl.bfloat16, variant=variant)
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        a, b = (torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True))
        nit = 20
        a.record()
        for _ in range(nit):
            call()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / nit / 1e3

    base = dict(GROUP_SIZE_M=8, SPLIT_K=1, num_stages=3)
    configs = []
    for bm in (32, 64, 128):
        for bn in (32, 64, 128):
            for bk in (32, 64, 128):
                for nw in (4, 8):
                    configs.append(dict(base, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn,
                                        BLOCK_SIZE_K=bk, num_warps=nw))
    # a couple of stage variants on the most promising tiles
    for bm in (64, 128):
        for ns in (2, 4):
            configs.append(dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=128,
                                BLOCK_SIZE_K=64, GROUP_SIZE_M=8, SPLIT_K=1,
                                num_warps=8, num_stages=ns))

    print(f"M={Mb}  GEMM1  w={w_bytes/1e6:.0f}MB flops={flops/1e9:.1f} GFLOP")
    print(f"{'BM':>4}{'BN':>5}{'BK':>5}{'nw':>4}{'ns':>4} {'ms':>8} "
          f"{'wGB/s':>7} {'%pk':>5} {'TFLOP':>7} {'%rf':>5}")
    best = None
    for cfg in configs:
        try:
            dt = bench(cfg)
        except Exception as ex:
            continue
        wg = w_bytes / dt / 1e9
        tf = flops / dt / 1e12
        tag = ""
        if best is None or dt < best[0]:
            best = (dt, cfg); tag = " <=best"
        print(f"{cfg['BLOCK_SIZE_M']:>4}{cfg['BLOCK_SIZE_N']:>5}"
              f"{cfg['BLOCK_SIZE_K']:>5}{cfg['num_warps']:>4}"
              f"{cfg.get('num_stages',3):>4} {dt*1e3:8.2f} {wg:7.1f} "
              f"{100*wg/PEAK_GBPS:5.1f} {tf:7.2f} "
              f"{100*tf/PEAK_BF16_TFLOPS:5.1f}{tag}")
    if best:
        dt, cfg = best
        print(f"\nBEST M={Mb}: {dt*1e3:.2f} ms  "
              f"{w_bytes/dt/1e9:.1f} wGB/s ({100*w_bytes/dt/1e9/PEAK_GBPS:.1f}%pk)  "
              f"{flops/dt/1e12:.2f} TFLOP/s "
              f"({100*flops/dt/1e12/PEAK_BF16_TFLOPS:.1f}% roofline)  cfg={cfg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
