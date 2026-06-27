#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone GPU test for the BIN1 (1-bit, BitNet-b1) Triton serving kernels.

NEW serving kernels cloned from the proven mxfp3 stack (byte stream + float
scale instead of uint32 words + E8M0 byte). Validates the dense W1A16 Linear
(``fused_bin1_linear``) and the fused-MoE (``fused_experts_bin1``) against the
codec's BF16-dequant reference (``dequant_bin1``) at M=1/128, plus throughput.

Mirrors tools/dgx_ops/mxfp3/gpu_test_mxfp3.py: import shim (register scratch
``bin1_dequant`` under the vllm schemes path the kernels import from, THEN
import the kernels), correctness (rel-L2) + throughput.

Usage:
  docker run --rm --gpus all --ipc=host -v /home/jason/pq-1bit-dev:/d \
      ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest python3 /d/gpu_test_bin1.py
"""
import importlib.util
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PEAK_GBPS = 273.0
STREAM_CEIL_GBPS = 45.0   # gpu_bw_ceiling.py: torch.sum over flat buf = 16.7% peak


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _install():
    dequant = _load("bin1_dequant_scratch", "bin1_dequant.py")
    sys.modules["vllm.model_executor.layers.quantization.compressed_tensors"
                ".schemes.bin1_dequant"] = dequant
    lin = _load("bin1_linear_scratch", "bin1_linear_triton.py")
    moe = _load("bin1_fused_moe_scratch", "bin1_fused_moe_triton.py")
    return dequant, lin, moe


def quantize_bin1(W, dq, group_size=32):
    """BitNet-b1 RTN: bits = (w >= 0); scale = group mean|w| (fp16, continuous).

    Decode = (2*bit-1)*scale, matching dequant_bin1 / _rtn_binary. Returns
    (bin1 packed bytes [..., cdiv(K,8)], scale fp16 [..., K/group])."""
    Wf = W.float()
    lead = Wf.shape[:-1]
    K = Wf.shape[-1]
    assert K % group_size == 0
    g = Wf.reshape(*lead, K // group_size, group_size)
    scale = g.abs().mean(dim=-1)                           # [..., K/group]
    bits = (Wf >= 0).to(torch.uint8).reshape(*lead, K)     # sign bit
    packed = dq.pack_bin1(bits)
    return packed.contiguous(), scale.to(torch.float16).contiguous()


def rel_l2(out, ref):
    out, ref = out.float(), ref.float()
    return (torch.linalg.vector_norm(out - ref)
            / torch.linalg.vector_norm(ref).clamp_min(1e-12)).item()


def test_linear(dq, lin):
    dev = "cuda"
    N, K = 4096, 2048
    W = torch.randn(N, K, device=dev) * 0.1
    w_packed, w_scale = quantize_bin1(W, dq)
    w_deq = dq.dequant_bin1(w_packed, w_scale, torch.bfloat16, K)
    print(f"  [linear] weight bin1 {tuple(w_packed.shape)} "
          f"scale {tuple(w_scale.shape)} {w_scale.dtype}")
    errs = {}
    for M in (1, 128):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
        y = lin.fused_bin1_linear(x, w_packed, w_scale, K)
        ref = x.float() @ w_deq.float().t()
        e = rel_l2(y, ref)
        errs[M] = e
        print(f"  [linear] M={M:<4d} rel-L2={e:.4e}  "
              f"{'PASS' if e < 5e-2 else 'FAIL'}  out={tuple(y.shape)}")
    return errs


def test_moe(dq, moe):
    dev = "cuda"
    bf = torch.bfloat16
    E, H, I, topk = 256, 2048, 512, 8
    N13, K13, N2, K2 = 2 * I, H, H, I
    w13_bf = torch.randn(E, N13, K13, device=dev) * 0.1
    w2_bf = torch.randn(E, N2, K2, device=dev) * 0.1
    w13_p, w13_s = quantize_bin1(w13_bf, dq)
    w2_p, w2_s = quantize_bin1(w2_bf, dq)
    w13_deq = dq.dequant_bin1(w13_p, w13_s, bf, K13)
    w2_deq = dq.dequant_bin1(w2_p, w2_s, bf, K2)
    print(f"  [moe] w13 {tuple(w13_p.shape)} w2 {tuple(w2_p.shape)}")

    def ref_moe(hidden, tw, ti):
        M = hidden.shape[0]
        out = torch.zeros(M, H, device=dev, dtype=torch.float32)
        for t in range(M):
            acc = torch.zeros(H, device=dev, dtype=torch.float32)
            for j in range(topk):
                e = int(ti[t, j]); w = float(tw[t, j])
                x = hidden[t].float()
                gu = x @ w13_deq[e].float().t()
                gate, up = gu[:I], gu[I:]
                act = torch.nn.functional.silu(gate) * up
                acc += w * (act @ w2_deq[e].float().t())
            out[t] = acc
        return out

    errs = {}
    for M in (1, 128):
        hidden = torch.randn(M, H, device=dev, dtype=bf) * 0.5
        logits = torch.randn(M, E, device=dev)
        tw, ti = torch.topk(torch.softmax(logits, -1), topk, -1)
        tw = (tw / tw.sum(-1, keepdim=True)).to(torch.float32).contiguous()
        ti = ti.to(torch.int32).contiguous()
        out = moe.fused_experts_bin1(hidden, w13_p, w2_p, w13_s, w2_s,
                                     tw, ti, activation="silu")
        torch.cuda.synchronize()
        ref = ref_moe(hidden, tw, ti)
        e = rel_l2(out, ref)
        errs[M] = e
        print(f"  [moe] M={M:<4d} rel-L2={e:.4e}  "
              f"{'PASS' if e < 5e-2 else 'FAIL'}  out={tuple(out.shape)}")

    # decode throughput M=1
    M = 1
    hidden = torch.randn(M, H, device=dev, dtype=bf) * 0.5
    logits = torch.randn(M, E, device=dev)
    tw, ti = torch.topk(torch.softmax(logits, -1), topk, -1)
    tw = (tw / tw.sum(-1, keepdim=True)).to(torch.float32).contiguous()
    ti = ti.to(torch.int32).contiguous()

    def run():
        return moe.fused_experts_bin1(hidden, w13_p, w2_p, w13_s, w2_s,
                                      tw, ti, activation="silu")

    for _ in range(10):
        run()
    torch.cuda.synchronize()
    iters = 200
    t0 = time.perf_counter()
    for _ in range(iters):
        run()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    uniq = torch.unique(ti).numel()
    wbytes = uniq * (w13_p[0].numel() + w13_s[0].numel() * 2  # fp16 scale = 2B
                     + w2_p[0].numel() + w2_s[0].numel() * 2)
    gbps = wbytes / dt / 1e9
    print(f"  [moe] decode M=1: {dt*1e6:.1f} us/iter  {wbytes/1e6:.2f} MB -> "
          f"{gbps:.1f} GB/s ({100*gbps/PEAK_GBPS:.1f}% of {PEAK_GBPS:.0f}, "
          f"{100*gbps/STREAM_CEIL_GBPS:.0f}% of stream-ceil)")
    return errs, gbps


def main():
    torch.manual_seed(0)
    assert torch.cuda.is_available(), "no CUDA"
    print(f"device={torch.cuda.get_device_name(0)} "
          f"cap={torch.cuda.get_device_capability(0)} torch={torch.__version__}")
    print("===== BIN1 (1-bit, BitNet-b1) =====")
    dq, lin, moe = _install()
    lin_errs = test_linear(dq, lin)
    moe_errs, gbps = test_moe(dq, moe)
    ok = (all(e < 5e-2 for e in lin_errs.values())
          and all(e < 5e-2 for e in moe_errs.values()))
    print("\n========== SUMMARY ==========")
    print(f"BIN1_W1A16: linear relL2 M1={lin_errs[1]:.3e} M128={lin_errs[128]:.3e} | "
          f"moe relL2 M1={moe_errs[1]:.3e} M128={moe_errs[128]:.3e} | "
          f"decode {gbps:.1f} GB/s ({100*gbps/PEAK_GBPS:.1f}% peak)")
    print(f"CORRECTNESS_{'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
