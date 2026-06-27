#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone GPU test for the MXFP3 (fp3_e2m0, p3_uint4) fused-MoE Triton kernel.

Runs INSIDE the dgx-vllm image (torch+triton+vllm present). The authored
``mxfp3_dequant.py`` and ``mxfp3_fused_moe_triton.py`` live next to this file in
the scratch dir; the kernel imports its constants from a vllm schemes path that
is NOT in the stock image, so we register the scratch module under that path in
sys.modules BEFORE importing the kernel (no edits to the image, no fork touched).

Validates:
  1. Correctness: fused_experts_mxfp3 (GPU) vs a BF16 reference MoE built from
     dequant_mxfp3 -> dense matmul, at M=1 (decode) and M=128. rel-L2 error.
  2. Throughput: decode (M=1) latency, effective GB/s of weight bytes streamed,
     %peak (~273 GB/s GB10), and the NVFP4-equivalent weights/sec ratio.

Usage (from the host):
  docker run --rm --gpus all --ipc=host -v /home/jason/pq-3bit-dev:/d \
      ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest python3 /d/gpu_test_mxfp3.py
"""
import importlib
import importlib.util
import os
import sys
import time
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PEAK_GBPS = 273.0          # GB10 measured peak DRAM bandwidth
NVFP4_BPP = 4.5            # NVFP4 weights: 4 mantissa-bit + 0.5 scale share
MXFP3_BPP = 3.25          # fp3_e2m0 3 weight + 8/32 scale = 3.25


# ---------------------------------------------------------------------------
# Import shim: load scratch mxfp3_dequant.py and register it under the vllm
# schemes path the kernel imports from, THEN import the kernel module.
# ---------------------------------------------------------------------------
def _load_scratch_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod        # register so `from <name> import ...` works
    spec.loader.exec_module(mod)
    return mod


def _install_kernel():
    dequant = _load_scratch_module("mxfp3_dequant_scratch", "mxfp3_dequant.py")
    # Register parent packages if missing, then the leaf under the expected path.
    expected = ("vllm.model_executor.layers.quantization.compressed_tensors"
                ".schemes.mxfp3_dequant")
    sys.modules[expected] = dequant
    # Ensure the schemes package exists (it does in this image) so attribute
    # access works; the leaf alias above is what the kernel `from ... import`s.
    kernel = _load_scratch_module("mxfp3_fused_moe_scratch",
                                  "mxfp3_fused_moe_triton.py")
    return dequant, kernel


# ---------------------------------------------------------------------------
# fp3_e2m0 quantizer: BF16 -> (p3_uint4 packed bytes, uint8 E8M0 group scale).
# Mirrors the exporter math validated by the CPU roundtrip check (element_max
# 4.0, E8M0 scale = 2**(byte-127), nearest-in-grid code assignment).
# ---------------------------------------------------------------------------
def quantize_fp3_e2m0(W, dq, group_size=32):
    """W: [..., K] float. Returns (packed uint8 [..., cdiv(K,10)*4],
    scale uint8 [..., K//group]). Quant/dequant is exact-reproducible by
    dq.dequant_mxfp3 / dq.dequant_mxfp3_inreg on the returned bytes."""
    variant = "fp3_e2m0"
    table = dq.fp3_decode_table(variant, device=W.device)  # 8 entries
    Wf = W.float()
    lead = Wf.shape[:-1]
    K = Wf.shape[-1]
    assert K % group_size == 0
    g = Wf.reshape(*lead, K // group_size, group_size)
    amax = g.abs().amax(dim=-1).clamp_min(1e-12)           # [..., K/group]
    elem_max = 4.0
    # E8M0 scale: smallest pow2 s such that amax/s <= elem_max, i.e.
    # exp = ceil(log2(amax/elem_max)); byte = exp + 127, clamped to [0,255].
    exp = torch.ceil(torch.log2(amax / elem_max))
    byte = (exp + 127.0).clamp(0, 255)
    scale = torch.exp2(byte - 127.0)                       # [..., K/group]
    # Normalize, then snap each value to the nearest fp3 grid point.
    x = g / scale.unsqueeze(-1)                            # [..., K/group, group]
    # nearest code: argmin |x - table[c]| over the 8 grid values
    diffs = (x.unsqueeze(-1) - table.view(*([1] * x.dim()), -1)).abs()
    codes = diffs.argmin(dim=-1).to(torch.uint8)          # [..., K/group, group]
    codes = codes.reshape(*lead, K)
    packed = dq.pack_fp3_codes(codes)
    scale_u8 = byte.to(torch.uint8)
    return packed.contiguous(), scale_u8.contiguous()


def rel_l2(out, ref):
    out = out.float()
    ref = ref.float()
    return (torch.linalg.vector_norm(out - ref)
            / torch.linalg.vector_norm(ref).clamp_min(1e-12)).item()


def main():
    torch.manual_seed(0)
    dev = "cuda"
    assert torch.cuda.is_available(), "no CUDA"
    print(f"device={torch.cuda.get_device_name(0)} "
          f"cap={torch.cuda.get_device_capability(0)} "
          f"torch={torch.__version__}")

    global dq
    dq, kernel = _install_kernel()
    fused_experts_mxfp3 = kernel.fused_experts_mxfp3
    variant = "fp3_e2m0"

    # Qwen3.6-35B-A3B decode shapes.
    E = 256        # experts
    H = 2048       # hidden
    I = 512        # moe_intermediate
    topk = 8
    N13 = 2 * I    # gate_up output rows -> [E, 2I, H]
    K13 = H
    N2 = H         # down output rows -> [E, H, I]
    K2 = I
    print(f"shapes: E={E} H={H} I={I} topk={topk}  "
          f"w13[E,2I,H]=[{E},{N13},{K13}]  w2[E,H,I]=[{E},{N2},{K2}]")

    # Synthetic BF16 expert weights (scaled small so groups span a real octave).
    bf = torch.bfloat16
    w13_bf = (torch.randn(E, N13, K13, device=dev, dtype=torch.float32) * 0.1)
    w2_bf = (torch.randn(E, N2, K2, device=dev, dtype=torch.float32) * 0.1)

    print("quantizing experts to fp3_e2m0 + packing p3_uint4 ...")
    w13_packed, w13_scale = quantize_fp3_e2m0(w13_bf, dq)
    w2_packed, w2_scale = quantize_fp3_e2m0(w2_bf, dq)
    print(f"  w13_packed {tuple(w13_packed.shape)} {w13_packed.dtype}  "
          f"w13_scale {tuple(w13_scale.shape)}")
    print(f"  w2_packed  {tuple(w2_packed.shape)} {w2_packed.dtype}  "
          f"w2_scale  {tuple(w2_scale.shape)}")

    # Dequant -> BF16 reference weights (the served values the kernel decodes).
    w13_deq = dq.dequant_mxfp3(w13_packed, w13_scale, variant, bf, K13)  # [E,N13,K13]
    w2_deq = dq.dequant_mxfp3(w2_packed, w2_scale, variant, bf, K2)      # [E,N2,K2]

    def reference_moe(hidden, topk_w, topk_id):
        # Dense BF16 MoE matching fused_experts orchestration: GEMM1 (w13),
        # SiLU-gated activation, GEMM2 (w2), weighted top_k sum.
        M = hidden.shape[0]
        out = torch.zeros(M, H, device=dev, dtype=torch.float32)
        for t in range(M):
            acc = torch.zeros(H, device=dev, dtype=torch.float32)
            for j in range(topk):
                e = int(topk_id[t, j])
                w = float(topk_w[t, j])
                x = hidden[t].float()                       # [H]
                g_up = x @ w13_deq[e].float().t()           # [2I]
                gate, up = g_up[:I], g_up[I:]
                act = torch.nn.functional.silu(gate) * up   # [I]
                y = act @ w2_deq[e].float().t()             # [H]
                acc += w * y
            out[t] = acc
        return out

    results = {}
    for M in (1, 128):
        hidden = torch.randn(M, H, device=dev, dtype=bf) * 0.5
        # router: random topk experts + softmax-ish weights summing to 1
        logits = torch.randn(M, E, device=dev)
        topk_w, topk_id = torch.topk(torch.softmax(logits, dim=-1), topk, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        topk_w = topk_w.to(torch.float32).contiguous()
        topk_id = topk_id.to(torch.int32).contiguous()

        out = fused_experts_mxfp3(
            hidden, w13_packed, w2_packed, w13_scale, w2_scale,
            topk_w, topk_id, variant=variant, activation="silu",
        )
        torch.cuda.synchronize()
        ref = reference_moe(hidden, topk_w, topk_id)
        err = rel_l2(out, ref)
        results[M] = err
        print(f"[correctness] M={M:<4d} rel-L2 = {err:.4e}  "
              f"{'PASS' if err < 5e-2 else 'FAIL'}  "
              f"(out {tuple(out.shape)} {out.dtype})")

    # ----- Throughput: decode M=1 -----
    M = 1
    hidden = torch.randn(M, H, device=dev, dtype=bf) * 0.5
    logits = torch.randn(M, E, device=dev)
    topk_w, topk_id = torch.topk(torch.softmax(logits, dim=-1), topk, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(torch.float32).contiguous()
    topk_id = topk_id.to(torch.int32).contiguous()

    def run():
        return fused_experts_mxfp3(
            hidden, w13_packed, w2_packed, w13_scale, w2_scale,
            topk_w, topk_id, variant=variant, activation="silu")

    for _ in range(10):      # warmup / autotune
        run()
    torch.cuda.synchronize()
    iters = 200
    # CUDA-event device timing (excludes host launch latency between iters by
    # measuring wall over the batch, but we also report per-iter both ways).
    t0 = time.perf_counter()
    for _ in range(iters):
        run()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters

    # Bytes streamed for M=1 decode = packed weights + scales for the unique
    # experts the single token routes to (topk distinct experts), both layers.
    uniq = torch.unique(topk_id).numel()
    w13_bytes_per_e = w13_packed[0].numel() + w13_scale[0].numel()
    w2_bytes_per_e = w2_packed[0].numel() + w2_scale[0].numel()
    weight_bytes = uniq * (w13_bytes_per_e + w2_bytes_per_e)
    gbps = weight_bytes / dt / 1e9
    pct_peak = 100.0 * gbps / PEAK_GBPS

    # NVFP4-equivalent: same logical weights at 4.5 bpp would stream more bytes;
    # weights/sec advantage = (NVFP4 bytes/s) ... but the win is weights/sec at
    # equal bandwidth. At a given GB/s, weights/sec scales as 1/bpp:
    #   fp3 weights/sec / nvfp4 weights/sec = (gbps_fp3/3.25) / (gbps_nv/4.5)
    # If fp3 stays bandwidth-bound at ~the NVFP4 GB/s, ratio -> 4.5/3.25 = 1.385.
    nvfp4_equiv_bytes = uniq * (
        (w13_packed[0].numel() * NVFP4_BPP / 3.0 + w13_scale[0].numel())
        + (w2_packed[0].numel() * NVFP4_BPP / 3.0 + w2_scale[0].numel()))
    # weights/sec ratio assuming both bandwidth-bound at the SAME achieved GB/s:
    weights_per_s_ratio = NVFP4_BPP / MXFP3_BPP

    print(f"[throughput] decode M=1: {dt*1e6:8.1f} us/iter  "
          f"({1.0/dt:8.1f} iters/s)")
    print(f"             unique experts routed = {uniq} (topk={topk})")
    print(f"             weight bytes streamed  = {weight_bytes/1e6:.3f} MB "
          f"(packed + E8M0 scales, both layers)")
    print(f"             effective bandwidth    = {gbps:7.1f} GB/s  "
          f"({pct_peak:5.1f}% of {PEAK_GBPS:.0f} GB/s peak)")
    print(f"             bandwidth-bound?        "
          f"{'YES' if pct_peak > 55 else 'NO (ALU/launch-bound)'}")
    print(f"             fp3 vs NVFP4 weights/sec @ equal GB/s = "
          f"{weights_per_s_ratio:.3f}x  (3.25 vs 4.5 bpp)")

    # ----- Isolated single-GEMM kernel bandwidth (no per-call orchestration) --
    # Time ONLY the Triton GEMM1 kernel (w13) at a batch big enough that every
    # expert is touched and the kernel is weight-streaming-dominated. This is
    # the apples-to-apples bandwidth number the spike measured; the M=1
    # end-to-end figure above is dominated by Python/launch/alloc overhead.
    from mxfp3_fused_moe_scratch import (   # the scratch kernel module
        invoke_fused_moe_mxfp3_kernel, _mxfp3_moe_config)
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size)
    Mb = 4096                       # tokens; *topk routed slots -> all experts hit
    hb = torch.randn(Mb, H, device=dev, dtype=bf) * 0.5
    lg = torch.randn(Mb, E, device=dev)
    tw, ti = torch.topk(torch.softmax(lg, dim=-1), topk, dim=-1)
    tw = (tw / tw.sum(-1, keepdim=True)).to(torch.float32).contiguous()
    ti = ti.to(torch.int32).contiguous()
    cfg1 = _mxfp3_moe_config(Mb, split_k_ok=True)
    from vllm.triton_utils import tl as _tl
    compute_type = _tl.bfloat16
    cache1 = torch.empty(Mb, topk, N13, device=dev, dtype=bf)
    sti, eid, ntp = moe_align_block_size(ti, cfg1["BLOCK_SIZE_M"], E, None,
                                         ignore_invalid_experts=True)

    def gemm1():
        invoke_fused_moe_mxfp3_kernel(
            hb, w13_packed, cache1, w13_scale, tw, sti, eid, ntp,
            mul_routed_weight=False, top_k=topk, config=dict(cfg1),
            compute_type=compute_type, variant=variant)

    for _ in range(5):
        gemm1()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    nit = 50
    ev0.record()
    for _ in range(nit):
        gemm1()
    ev1.record()
    torch.cuda.synchronize()
    dt_g = ev0.elapsed_time(ev1) / nit / 1e3      # seconds/iter (device time)
    # bytes streamed by GEMM1: A (Mb*H bf16) + all expert w13 packed+scale (each
    # expert hit at least once at Mb=4096*topk slots) + C out.
    a_bytes = Mb * H * 2
    w13_all = w13_packed.numel() + w13_scale.numel()
    c_bytes = Mb * topk * N13 * 2
    g_bytes = a_bytes + w13_all + c_bytes
    g_gbps = g_bytes / dt_g / 1e9
    g_pct = 100.0 * g_gbps / PEAK_GBPS
    # weight-only bandwidth (the spike's metric: packed weight bytes / time)
    wonly_gbps = w13_all / dt_g / 1e9
    print(f"[gemm1-iso] M={Mb} GEMM1-only device time = {dt_g*1e3:.3f} ms/iter")
    print(f"             total bytes (A+W+C)    = {g_bytes/1e6:.1f} MB  "
          f"-> {g_gbps:7.1f} GB/s ({g_pct:5.1f}% peak)")
    print(f"             weight-only stream     = {w13_all/1e6:.1f} MB  "
          f"-> {wonly_gbps:7.1f} GB/s ({100*wonly_gbps/PEAK_GBPS:5.1f}% peak)")
    print(f"             GEMM1 bandwidth-bound?  "
          f"{'YES' if g_pct > 55 else 'NO'}")

    # ----- Decode (M=1) device-time vs host-time split + isolated GEMM1 -----
    # CUDA-event device time for the full fused_experts at M=1, and for a single
    # decode-config GEMM1, to separate kernel cost from Python/launch overhead.
    h1 = torch.randn(1, H, device=dev, dtype=bf) * 0.5
    lg1 = torch.randn(1, E, device=dev)
    tw1, ti1 = torch.topk(torch.softmax(lg1, -1), topk, -1)
    tw1 = (tw1 / tw1.sum(-1, keepdim=True)).to(torch.float32).contiguous()
    ti1 = ti1.to(torch.int32).contiguous()
    cfgd = _mxfp3_moe_config(1, split_k_ok=True)
    cache_d = torch.empty(1, topk, N13, device=dev, dtype=bf)
    sd, ed, nd = moe_align_block_size(ti1, cfgd["BLOCK_SIZE_M"], E, None,
                                      ignore_invalid_experts=True)

    def gemm1_decode():
        invoke_fused_moe_mxfp3_kernel(
            h1, w13_packed, cache_d, w13_scale, tw1, sd, ed, nd,
            mul_routed_weight=False, top_k=topk, config=dict(cfgd),
            compute_type=compute_type, variant=variant)

    for _ in range(10):
        gemm1_decode()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    nd_it = 300
    e0.record()
    for _ in range(nd_it):
        gemm1_decode()
    e1.record()
    torch.cuda.synchronize()
    dt_gd = e0.elapsed_time(e1) / nd_it / 1e3      # seconds/iter (device time)
    # GEMM1 decode weight bytes = topk experts' w13 packed+scale.
    gd_w = topk * (w13_packed[0].numel() + w13_scale[0].numel())
    gd_gbps = gd_w / dt_gd / 1e9
    print(f"[decode-gemm1] M=1 GEMM1-only device time = {dt_gd*1e6:.1f} us/iter  "
          f"-> weight {gd_w/1e6:.2f} MB @ {gd_gbps:.1f} GB/s "
          f"({100*gd_gbps/PEAK_GBPS:.1f}% peak)")

    print()
    ok = all(e < 5e-2 for e in results.values())
    print(f"CORRECTNESS_{'OK' if ok else 'FAIL'}  "
          f"relL2(M1)={results[1]:.3e} relL2(M128)={results[128]:.3e}")
    print(f"DECODE_GBPS={gbps:.1f} PCT_PEAK={pct_peak:.1f} "
          f"BW_BOUND={'YES' if pct_peak>55 else 'NO'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
