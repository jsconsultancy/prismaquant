#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sub-4 µbench: MXFP2 vs BIN1 vs MXFP3 vs INT4 at the Ornith M1 expert shapes.

Runs INSIDE the bin1 overlay image (all kernels importable from the vLLM
schemes path). GPU-only; test-sub4.sh guards this behind SHOOTOUT_DONE.

Shapes (M1 expert, per the brief):
    GEMM1 gate_up:  K=4096 -> N=2048
    GEMM2 down:     K=1024 -> N=4096
batch m in {1, 2, 4, 8, 16} (decode / small-batch, where sub-4 either wins on
bytes or loses to launch/ALU overhead — the regime the customer gate cares about).

Reports, per (tier, gemm, m): us/iter, weight-GB/s, and the effective bpp
incl. metadata (weight bytes + scale bytes) / params. Plus the FIT table:
GB saved per demoted-expert-fraction (25% / 30% of 512 experts) at each tier
vs the int4-only baseline, using REAL packed sizes incl. scales. No pass/fail —
PLAN.md judges the curve.
"""
import importlib.util
import os
import sys
import time

import torch

SCHEMES = ("vllm.model_executor.layers.quantization.compressed_tensors.schemes")
PEAK_GBPS = 273.0
NUM_EXPERTS_TOTAL = 512  # Ornith-397B routed experts (per the customer objective)


def _imp(mod):
    return __import__(mod, fromlist=["*"])


def bpp(weight_bits, group_size, scale_bits):
    return weight_bits + scale_bits / group_size


# --- packers/dequants from the served image (Tier-1 refs for byte accounting) --
def _load_codecs():
    mxfp2 = _imp(SCHEMES + ".mxfp2_dequant")
    mxfp3 = _imp(SCHEMES + ".mxfp3_dequant")
    bin1 = _imp(SCHEMES + ".bin1_dequant")
    m2ker = _imp(SCHEMES + ".mxfp2_fused_moe_triton")
    m3ker = _imp(SCHEMES + ".mxfp3_fused_moe_triton")
    b1ker = _imp(SCHEMES + ".bin1_fused_moe_triton")
    return mxfp2, mxfp3, bin1, m2ker, m3ker, b1ker


def quant_p2(W, dq, group=32):
    table = dq.fp2_decode_table("fp2_e1m1", device=W.device)
    emax = dq.FP2_ELEMENT_MAX["fp2_e1m1"]
    lead = W.shape[:-1]; K = W.shape[-1]
    g = W.float().reshape(*lead, K // group, group)
    amax = g.abs().amax(-1).clamp_min(1e-12)
    byte = (torch.ceil(torch.log2(amax / emax)) + 127).clamp(0, 255)
    x = (g / torch.exp2(byte.unsqueeze(-1) - 127)).reshape(*lead, K)
    codes = (x.unsqueeze(-1) - table.view(*([1] * x.dim()), -1)).abs().argmin(-1).to(torch.uint8)
    return dq.pack_fp2_codes(codes.reshape(*lead, K)).contiguous(), byte.to(torch.uint8).contiguous()


def quant_p3(W, dq, group=32):
    table = dq.fp3_decode_table("fp3_e2m0", device=W.device)
    emax = dq.FP3_ELEMENT_MAX["fp3_e2m0"]
    lead = W.shape[:-1]; K = W.shape[-1]
    g = W.float().reshape(*lead, K // group, group)
    amax = g.abs().amax(-1).clamp_min(1e-12)
    byte = (torch.ceil(torch.log2(amax / emax)) + 127).clamp(0, 255)
    x = (g / torch.exp2(byte.unsqueeze(-1) - 127)).reshape(*lead, K)
    codes = (x.unsqueeze(-1) - table.view(*([1] * x.dim()), -1)).abs().argmin(-1).to(torch.uint8)
    return dq.pack_fp3_codes(codes.reshape(*lead, K)).contiguous(), byte.to(torch.uint8).contiguous()


def quant_b1(W, dq, group=32):
    lead = W.shape[:-1]; K = W.shape[-1]
    g = W.float().reshape(*lead, K // group, group)
    scale = g.abs().mean(-1).to(torch.float16)
    bits = (g >= 0).to(torch.uint8).reshape(*lead, K)
    return dq.pack_bin1(bits).contiguous(), scale.contiguous()


def _bench(fn, iters=200, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def _moe_inputs(dev, H, I, E, topk, m):
    hidden = torch.randn(m, H, device=dev, dtype=torch.bfloat16) * 0.5
    logits = torch.randn(m, E, device=dev)
    tw, ti = torch.topk(torch.softmax(logits, -1), topk, -1)
    tw = (tw / tw.sum(-1, keepdim=True)).to(torch.float32).contiguous()
    ti = ti.to(torch.int32).contiguous()
    return hidden, tw, ti


def main():
    assert torch.cuda.is_available(), "no CUDA"
    dev = "cuda"
    torch.manual_seed(0)
    print(f"device={torch.cuda.get_device_name(0)} "
          f"cap={torch.cuda.get_device_capability(0)} torch={torch.__version__}")
    mxfp2, mxfp3, bin1, m2ker, m3ker, b1ker = _load_codecs()

    # Ornith M1 expert shapes. gate_up: H=4096 -> 2I=2048 (I=1024). down:
    # I=1024 -> H=4096. A single expert stack (E small for the µbench; the FIT
    # table below scales to 512).
    E, topk = 8, 8
    H, I = 4096, 1024   # gate_up K=H=4096 N=2*I? -> use N13=2I=2048 => I=1024
    N13, K13 = 2 * I, H     # 2048 x 4096  (gate_up)
    N2, K2 = H, I           # 4096 x 1024  (down)

    w13 = torch.randn(E, N13, K13, device=dev) * 0.1
    w2 = torch.randn(E, N2, K2, device=dev) * 0.1

    tiers = {}
    w13_p2, w13_s2 = quant_p2(w13, mxfp2); w2_p2, w2_s2 = quant_p2(w2, mxfp2)
    w13_p3, w13_s3 = quant_p3(w13, mxfp3); w2_p3, w2_s3 = quant_p3(w2, mxfp3)
    w13_b1, w13_sb = quant_b1(w13, bin1);  w2_b1, w2_sb = quant_b1(w2, bin1)

    def run_mxfp2(h, tw, ti):
        return m2ker.fused_experts_mxfp2(h, w13_p2, w2_p2, w13_s2, w2_s2, tw, ti,
                                         variant="fp2_e1m1", activation="silu")

    def run_mxfp3(h, tw, ti):
        return m3ker.fused_experts_mxfp3(h, w13_p3, w2_p3, w13_s3, w2_s3, tw, ti,
                                         variant="fp3_e2m0", activation="silu")

    def run_bin1(h, tw, ti):
        return b1ker.fused_experts_bin1(h, w13_b1, w2_b1, w13_sb, w2_sb, tw, ti,
                                        activation="silu")

    runners = [("MXFP2", run_mxfp2, 2, 8), ("MXFP3", run_mxfp3, 3, 8),
               ("BIN1", run_bin1, 1, 16)]  # (name, fn, weight_bits, scale_bits)
    # scale bits: MXFP2/MXFP3 uint8 E8M0 (8b); BIN1 fp16 (16b).

    print("\n=== per-m decode µbench (full 2-GEMM expert, top8) ===")
    print(f"{'tier':6} {'m':>3} {'us/iter':>9} {'bpp':>6} {'wMB':>7} {'GB/s':>7} {'%peak':>6}")
    for name, fn, wbits, sbits in runners:
        b = bpp(wbits, 32, sbits)
        for m in (1, 2, 4, 8, 16):
            h, tw, ti = _moe_inputs(dev, H, I, E, topk, m)
            dt = _bench(lambda: fn(h, tw, ti))
            uniq = torch.unique(ti).numel()
            if name == "MXFP2":
                wb = uniq * (w13_p2[0].numel() + w13_s2[0].numel() + w2_p2[0].numel() + w2_s2[0].numel())
            elif name == "MXFP3":
                wb = uniq * (w13_p3[0].numel() + w13_s3[0].numel() + w2_p3[0].numel() + w2_s3[0].numel())
            else:
                wb = uniq * (w13_b1[0].numel() + w13_sb[0].numel() * 2 + w2_b1[0].numel() + w2_sb[0].numel() * 2)
            gbps = wb / dt / 1e9
            print(f"{name:6} {m:>3} {dt*1e6:>9.1f} {b:>6.2f} {wb/1e6:>7.2f} "
                  f"{gbps:>7.1f} {100*gbps/PEAK_GBPS:>6.1f}")

    # --- INT4 reference (marlin-style W4A16 g128) for the speed floor -------
    # We don't have an int4 MoE kernel in this image; use a bf16 dequant-then-
    # matmul as the *speed* stand-in and the byte accounting as the *fit* ref.
    # (The real int4 path is the shootout incumbent; the customer gate compares
    #  us/GEMM at m<=16 against ITS measured curve, recorded separately.)
    int4_bpp = bpp(4, 128, 16)  # W4A16 g128 fp16 scale
    print(f"\nINT4 reference: {int4_bpp:.3f} bpp (W4A16 g128). Speed floor is "
          f"the shootout int4 incumbent's measured us/GEMM at m<=16 — compare "
          f"the MXFP2/BIN1 rows above against that recorded curve.")

    # --- FIT table: GB saved per demoted-expert-fraction --------------------
    # A demoted expert's two GEMMs, per tier, real packed bytes incl. scales.
    def expert_bytes(w13_p, w13_s, w2_p, w2_s, scale_elt_bytes):
        return (w13_p[0].numel() + w2_p[0].numel()
                + (w13_s[0].numel() + w2_s[0].numel()) * scale_elt_bytes)
    e_mxfp2 = expert_bytes(w13_p2, w13_s2, w2_p2, w2_s2, 1)
    e_mxfp3 = expert_bytes(w13_p3, w13_s3, w2_p3, w2_s3, 1)
    e_bin1 = expert_bytes(w13_b1, w13_sb, w2_b1, w2_sb, 2)
    # int4-only baseline bytes for the SAME expert (what the allocator would
    # otherwise spend on the cold expert instead of demoting/dropping it).
    e_int4 = int((w13.numel() / E) * 4 / 8 + (w13.numel() / E / 128) * 2
                 + (w2.numel() / E) * 4 / 8 + (w2.numel() / E / 128) * 2)
    bf16_bytes = int((w13.numel() / E + w2.numel() / E) * 2)
    print("\n=== FIT: GB saved vs int4-only, per demoted-expert-fraction ===")
    print(f"per-expert bytes: bf16={bf16_bytes/1e6:.2f}MB int4={e_int4/1e6:.2f}MB "
          f"mxfp3={e_mxfp3/1e6:.2f}MB mxfp2={e_mxfp2/1e6:.2f}MB bin1={e_bin1/1e6:.2f}MB")
    print(f"(scaled to {NUM_EXPERTS_TOTAL} experts/layer — multiply by n_layers "
          f"for the whole model)")
    for frac in (0.25, 0.30):
        n_dem = int(round(frac * NUM_EXPERTS_TOTAL))
        print(f"  demote {int(frac*100)}% = {n_dem} experts/layer:")
        for name, e_bytes in (("mxfp3", e_mxfp3), ("mxfp2", e_mxfp2), ("bin1", e_bin1)):
            saved = n_dem * (e_int4 - e_bytes) / 1e9
            print(f"    int4->{name}: {saved:+.3f} GB/layer saved "
                  f"(vs deletion would save {n_dem*e_int4/1e9:.3f} GB but lose the expert)")
    print("\nUBENCH_DONE")


if __name__ == "__main__":
    sys.exit(main())
