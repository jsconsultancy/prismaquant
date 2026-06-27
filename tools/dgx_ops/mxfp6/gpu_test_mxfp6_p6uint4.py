#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone GPU test for the MXFP6 p6_uint4 Triton serving kernels.

Validates the COALESCED p6_uint4 path (5 fp6 codes / uint32 word) for BOTH the
dense W6A16 Linear (``fused_mxfp6_linear_p6uint4``) and the fused-MoE
(``fused_experts_mxfp6_p6uint4``). The CPU suite already pins the p6_uint4
dequant (``dequant_mxfp6_p6uint4``) against the quark reference; this is the
missing GPU run: kernel-vs-(BF16 dequant) parity at M=1/128 + throughput.

Mirrors tools/dgx_ops/mxfp3/{gpu_test_mxfp3,gpu_test_linear}.py: same import
shim (register the scratch ``mxfp6_dequant`` under the vllm schemes path the
kernels import from, THEN import the kernels), same correctness + throughput
report (rel-L2, decode GB/s, %peak), for both fp6 variants e3m2 and e2m3.

Usage (from the host):
  docker run --rm --gpus all --ipc=host -v /home/jason/pq-6bit-dev:/d \
      ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest \
      python3 /d/gpu_test_mxfp6_p6uint4.py
"""
import importlib.util
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PEAK_GBPS = 273.0          # GB10 nominal peak DRAM bandwidth
# Realistic streaming ceiling for a reduction-style kernel on GB10 (measured by
# gpu_bw_ceiling.py: torch.sum over a >=256MB flat buffer ~= 45 GB/s = 16.7%).
STREAM_CEIL_GBPS = 45.0
MXFP6_BPP = 6.4 + 8.0 / 32  # 5 codes/uint32 -> 6.4 weight + 0.25 scale = 6.65


# ---------------------------------------------------------------------------
# Import shim: load scratch mxfp6_dequant.py, register it under the vllm
# schemes path the kernels import from, THEN import the kernel modules.
# ---------------------------------------------------------------------------
def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _install():
    dequant = _load("mxfp6_dequant_scratch", "mxfp6_dequant.py")
    sys.modules["vllm.model_executor.layers.quantization.compressed_tensors"
                ".schemes.mxfp6_dequant"] = dequant
    lin = _load("mxfp6_linear_scratch", "mxfp6_linear_triton.py")
    moe = _load("mxfp6_fused_moe_scratch", "mxfp6_fused_moe_triton.py")
    return dequant, lin, moe


# ---------------------------------------------------------------------------
# fp6 quantizer: BF16 -> (p6_uint4 packed bytes, uint8 E8M0 group scale).
# E8M0 scale = 2**(byte-127); nearest-in-grid code via the 64-entry table.
# Quant/dequant is exact-reproducible by dq.dequant_mxfp6_p6uint4.
# ---------------------------------------------------------------------------
def quantize_fp6_p6uint4(W, dq, variant, group_size=32):
    table = dq.fp6_decode_table(variant, device=W.device)   # 64 entries
    elem_max = float(table.abs().max().item())
    Wf = W.float()
    lead = Wf.shape[:-1]
    K = Wf.shape[-1]
    assert K % group_size == 0
    g = Wf.reshape(*lead, K // group_size, group_size)
    amax = g.abs().amax(dim=-1).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(amax / elem_max))
    byte = (exp + 127.0).clamp(0, 255)
    scale = torch.exp2(byte - 127.0)
    x = (g / scale.unsqueeze(-1)).reshape(*lead, K)
    # nearest fp6 code: loop over the 64 grid values (O(64) tiny-mem passes)
    # rather than materializing a [..., K, 64] broadcast (OOMs the expert stack).
    best_d = torch.full_like(x, float("inf"))
    codes = torch.zeros(x.shape, dtype=torch.uint8, device=x.device)
    for c in range(table.numel()):
        d = (x - table[c]).abs()
        upd = d < best_d
        best_d = torch.where(upd, d, best_d)
        codes = torch.where(upd, torch.full_like(codes, c), codes)
    codes = codes.reshape(*lead, K)
    # p6_uint4 packer lives in prismaquant.mx_formats; the served twin packer is
    # not in mxfp6_dequant, so pack via the same little-endian 5-codes/uint32
    # layout here (matches unpack_fp6_p6uint4_codes exactly).
    packed = _pack_p6_uint4(codes)
    return packed.contiguous(), byte.to(torch.uint8).contiguous()


def _pack_p6_uint4(codes):
    """5 fp6 codes / little-endian uint32 word (bits [6j,6j+6), top 2 pad)."""
    CPW, BPW = 5, 4
    k = int(codes.shape[-1])
    lead = codes.shape[:-1]
    n_words = (k + CPW - 1) // CPW
    padded = n_words * CPW
    c = codes.to(torch.int64).reshape(-1, k) & 0x3F
    if padded != k:
        pad = torch.zeros((c.shape[0], padded - k), dtype=torch.int64,
                          device=c.device)
        c = torch.cat((c, pad), dim=1)
    c = c.reshape(c.shape[0], n_words, CPW)
    shifts = 6 * torch.arange(CPW, device=c.device, dtype=torch.int64)
    words = (c << shifts).sum(dim=-1)
    b = [(words >> (8 * i)) & 0xFF for i in range(BPW)]
    out = torch.stack(b, dim=-1).to(torch.uint8).reshape(c.shape[0], n_words * BPW)
    return out.reshape(*lead, n_words * BPW)


def rel_l2(out, ref):
    out, ref = out.float(), ref.float()
    return (torch.linalg.vector_norm(out - ref)
            / torch.linalg.vector_norm(ref).clamp_min(1e-12)).item()


def test_linear(dq, lin, variant):
    dev = "cuda"
    N, K = 4096, 2048
    W = torch.randn(N, K, device=dev) * 0.1
    w_packed, w_scale = quantize_fp6_p6uint4(W, dq, variant)
    w_deq = dq.dequant_mxfp6_p6uint4(w_packed, w_scale, variant,
                                     torch.bfloat16, K)
    print(f"  [linear {variant}] weight p6_uint4 {tuple(w_packed.shape)} "
          f"scale {tuple(w_scale.shape)}")
    errs = {}
    for M in (1, 128):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
        y = lin.fused_mxfp6_linear_p6uint4(x, w_packed, w_scale, variant, K)
        ref = x.float() @ w_deq.float().t()
        e = rel_l2(y, ref)
        errs[M] = e
        print(f"  [linear {variant}] M={M:<4d} rel-L2={e:.4e}  "
              f"{'PASS' if e < 5e-2 else 'FAIL'}  out={tuple(y.shape)}")
    return errs


def test_moe(dq, moe, variant):
    dev = "cuda"
    bf = torch.bfloat16
    E, H, I, topk = 256, 2048, 512, 8
    N13, K13, N2, K2 = 2 * I, H, H, I
    w13_bf = torch.randn(E, N13, K13, device=dev) * 0.1
    w2_bf = torch.randn(E, N2, K2, device=dev) * 0.1
    w13_p, w13_s = quantize_fp6_p6uint4(w13_bf, dq, variant)
    w2_p, w2_s = quantize_fp6_p6uint4(w2_bf, dq, variant)
    # NOTE: dequant_mxfp6_p6uint4 does not flatten its scale tensor, so a 3D
    # [E,N,*] expert stack mismatches (scale stays 3D vs 2D code). Call it on a
    # flattened 2D view per layer, then reshape back. (Latent 3D-input bug in
    # the reference dequant; the served Triton kernel indexes per (E,N) tile and
    # is unaffected -- this only bites the CPU reference helper on stacks.)
    w13_deq = dq.dequant_mxfp6_p6uint4(
        w13_p.reshape(-1, w13_p.shape[-1]), w13_s.reshape(-1, w13_s.shape[-1]),
        variant, bf, K13).reshape(E, N13, K13)
    w2_deq = dq.dequant_mxfp6_p6uint4(
        w2_p.reshape(-1, w2_p.shape[-1]), w2_s.reshape(-1, w2_s.shape[-1]),
        variant, bf, K2).reshape(E, N2, K2)
    print(f"  [moe {variant}] w13 {tuple(w13_p.shape)} w2 {tuple(w2_p.shape)}")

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
        out = moe.fused_experts_mxfp6_p6uint4(
            hidden, w13_p, w2_p, w13_s, w2_s, tw, ti,
            variant=variant, activation="silu")
        torch.cuda.synchronize()
        ref = ref_moe(hidden, tw, ti)
        e = rel_l2(out, ref)
        errs[M] = e
        print(f"  [moe {variant}] M={M:<4d} rel-L2={e:.4e}  "
              f"{'PASS' if e < 5e-2 else 'FAIL'}  out={tuple(out.shape)}")

    # throughput: decode M=1 end-to-end
    M = 1
    hidden = torch.randn(M, H, device=dev, dtype=bf) * 0.5
    logits = torch.randn(M, E, device=dev)
    tw, ti = torch.topk(torch.softmax(logits, -1), topk, -1)
    tw = (tw / tw.sum(-1, keepdim=True)).to(torch.float32).contiguous()
    ti = ti.to(torch.int32).contiguous()

    def run():
        return moe.fused_experts_mxfp6_p6uint4(
            hidden, w13_p, w2_p, w13_s, w2_s, tw, ti,
            variant=variant, activation="silu")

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
    wbytes = uniq * (w13_p[0].numel() + w13_s[0].numel()
                     + w2_p[0].numel() + w2_s[0].numel())
    gbps = wbytes / dt / 1e9
    print(f"  [moe {variant}] decode M=1: {dt*1e6:.1f} us/iter  "
          f"{wbytes/1e6:.2f} MB -> {gbps:.1f} GB/s "
          f"({100*gbps/PEAK_GBPS:.1f}% of {PEAK_GBPS:.0f}, "
          f"{100*gbps/STREAM_CEIL_GBPS:.0f}% of {STREAM_CEIL_GBPS:.0f} "
          f"stream-ceil)")

    # isolated GEMM1 device-time at a large batch (weight-streaming dominated)
    from mxfp6_fused_moe_scratch import (
        invoke_fused_moe_mxfp6_p6uint4_kernel, _mxfp6_moe_config)
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size)
    from vllm.triton_utils import tl as _tl
    Mb = 4096
    hb = torch.randn(Mb, H, device=dev, dtype=bf) * 0.5
    lg = torch.randn(Mb, E, device=dev)
    twb, tib = torch.topk(torch.softmax(lg, -1), topk, -1)
    twb = (twb / twb.sum(-1, keepdim=True)).to(torch.float32).contiguous()
    tib = tib.to(torch.int32).contiguous()
    cfg = _mxfp6_moe_config(Mb, split_k_ok=True)
    cache = torch.empty(Mb, topk, N13, device=dev, dtype=bf)
    sti, eid, ntp = moe_align_block_size(tib, cfg["BLOCK_SIZE_M"], E, None,
                                         ignore_invalid_experts=True)

    def gemm1():
        invoke_fused_moe_mxfp6_p6uint4_kernel(
            hb, w13_p, cache, w13_s, twb, sti, eid, ntp,
            mul_routed_weight=False, top_k=topk, config=dict(cfg),
            compute_type=_tl.bfloat16, variant=variant)

    for _ in range(5):
        gemm1()
    torch.cuda.synchronize()
    e0, e1 = (torch.cuda.Event(enable_timing=True),
              torch.cuda.Event(enable_timing=True))
    e0.record()
    for _ in range(50):
        gemm1()
    e1.record()
    torch.cuda.synchronize()
    dtg = e0.elapsed_time(e1) / 50 / 1e3
    wall = w13_p.numel() + w13_s.numel()
    wg = wall / dtg / 1e9
    print(f"  [moe {variant}] gemm1-iso M={Mb}: {dtg*1e3:.3f} ms/iter  "
          f"weight {wall/1e6:.1f} MB -> {wg:.1f} GB/s "
          f"({100*wg/PEAK_GBPS:.1f}% peak)")
    return errs, gbps, 100 * gbps / PEAK_GBPS


def main():
    torch.manual_seed(0)
    assert torch.cuda.is_available(), "no CUDA"
    print(f"device={torch.cuda.get_device_name(0)} "
          f"cap={torch.cuda.get_device_capability(0)} torch={torch.__version__}")
    dq, lin, moe = _install()
    all_ok = True
    summary = {}
    for variant in ("fp6_e3m2", "fp6_e2m3"):
        print(f"\n===== {variant} =====")
        lin_errs = test_linear(dq, lin, variant)
        moe_errs, gbps, pct = test_moe(dq, moe, variant)
        ok = (all(e < 5e-2 for e in lin_errs.values())
              and all(e < 5e-2 for e in moe_errs.values()))
        all_ok = all_ok and ok
        summary[variant] = (lin_errs, moe_errs, gbps, pct)
    print("\n========== SUMMARY ==========")
    for v, (le, me, gbps, pct) in summary.items():
        print(f"{v}: linear relL2 M1={le[1]:.3e} M128={le[128]:.3e} | "
              f"moe relL2 M1={me[1]:.3e} M128={me[128]:.3e} | "
              f"decode {gbps:.1f} GB/s ({pct:.1f}% peak)")
    print(f"CORRECTNESS_{'OK' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
