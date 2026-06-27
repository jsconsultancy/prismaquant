#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Config sweep for the MXFP3 decode GEMM1 to find why it underutilizes BW.

Isolates a single invoke_fused_moe_mxfp3_kernel (GEMM1, w13) at M=1 decode and
sweeps BLOCK_SIZE_N / SPLIT_K / num_warps / num_stages to see whether the inline
exp2 dequant is the wall or just a bad default tile. Also runs a pure-load
control (sum of the packed weight bytes, no dequant/dot) to bound peak weight-
read bandwidth on these exact tensors. Self-contained; uses the same shim as
gpu_test_mxfp3.py.
"""
import importlib.util
import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PEAK = 273.0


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

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size)
from vllm.triton_utils import tl

# reuse the quantizer from the test
gt = _load("gpu_test_scratch", "gpu_test_mxfp3.py")


def main():
    torch.manual_seed(0)
    dev = "cuda"
    gt.dq = dq
    E, H, I, topk = 256, 2048, 512, 8
    N13, K13 = 2 * I, H
    w13 = (torch.randn(E, N13, K13, device=dev) * 0.1)
    w13_packed, w13_scale = gt.quantize_fp3_e2m0(w13, dq)
    variant = "fp3_e2m0"

    h1 = torch.randn(1, H, device=dev, dtype=torch.bfloat16) * 0.5
    lg = torch.randn(1, E, device=dev)
    tw, ti = torch.topk(torch.softmax(lg, -1), topk, -1)
    tw = (tw / tw.sum(-1, keepdim=True)).to(torch.float32).contiguous()
    ti = ti.to(torch.int32).contiguous()
    gd_w = topk * (w13_packed[0].numel() + w13_scale[0].numel())  # bytes

    def bench(cfg):
        cache = torch.empty(1, topk, N13, device=dev, dtype=torch.bfloat16)
        s, e, n = moe_align_block_size(ti, cfg["BLOCK_SIZE_M"], E, None,
                                       ignore_invalid_experts=True)

        def call():
            ker.invoke_fused_moe_mxfp3_kernel(
                h1, w13_packed, cache, w13_scale, tw, s, e, n,
                mul_routed_weight=False, top_k=topk, config=dict(cfg),
                compute_type=tl.bfloat16, variant=variant)
        for _ in range(10):
            call()
        torch.cuda.synchronize()
        a, b = (torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True))
        nit = 300
        a.record()
        for _ in range(nit):
            call()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / nit / 1e3   # s/iter

    base = dict(BLOCK_SIZE_M=16, GROUP_SIZE_M=1, num_stages=3)
    configs = []
    for bn in (32, 64, 128, 256):
        for sk in (1, 2, 4):
            for bk in (32, 64, 128):
                for nw in (4, 8):
                    configs.append(dict(base, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
                                        SPLIT_K=sk, num_warps=nw))
    best = None
    print(f"{'BN':>4} {'BK':>4} {'SK':>3} {'nw':>3}  {'us':>8} {'GB/s':>8} {'%pk':>6}")
    for cfg in configs:
        try:
            dt = bench(cfg)
        except Exception as ex:
            print(f"{cfg['BLOCK_SIZE_N']:>4} {cfg['BLOCK_SIZE_K']:>4} "
                  f"{cfg['SPLIT_K']:>3} {cfg['num_warps']:>3}  ERR {repr(ex)[:50]}")
            continue
        gbps = gd_w / dt / 1e9
        pk = 100 * gbps / PEAK
        tag = ""
        if best is None or dt < best[0]:
            best = (dt, cfg)
            tag = "  <= best"
        print(f"{cfg['BLOCK_SIZE_N']:>4} {cfg['BLOCK_SIZE_K']:>4} "
              f"{cfg['SPLIT_K']:>3} {cfg['num_warps']:>3}  {dt*1e6:8.1f} "
              f"{gbps:8.1f} {pk:6.1f}{tag}")
    if best:
        dt, cfg = best
        gbps = gd_w / dt / 1e9
        print(f"\nBEST: {dt*1e6:.1f} us  {gbps:.1f} GB/s "
              f"({100*gbps/PEAK:.1f}% peak)  cfg={cfg}")

    # ---- pure weight-read control: how fast can we even sum these bytes? ----
    wflat = w13_packed.view(torch.int32).flatten()  # all expert weights
    for _ in range(5):
        wflat.sum()
    torch.cuda.synchronize()
    a, b = (torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True))
    a.record()
    for _ in range(50):
        wflat.sum()
    b.record()
    torch.cuda.synchronize()
    dt = a.elapsed_time(b) / 50 / 1e3
    allw = w13_packed.numel()
    print(f"\n[control] full w13 read+sum ({allw/1e6:.0f} MB): "
          f"{allw/dt/1e9:.1f} GB/s ({100*allw/dt/1e9/PEAK:.1f}% peak)  "
          f"-- upper bound for a pure streaming read on this tensor")
    return 0


if __name__ == "__main__":
    sys.exit(main())
