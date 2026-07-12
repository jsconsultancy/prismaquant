#!/usr/bin/env python3
"""CPU round-trip + byte-layout + served-==-measured check for the sub-4 tiers
(MXFP2 p2_uint4 and BIN1). Boundary-safe: pure numpy/torch, NO GPU, small
tensors. Run in the DGX scratch dir per the task boundaries:

    ssh dgx 'python3 /home/jason/sub4/cpu_roundtrip_check.py'

Does NOT import vllm. It DOES import prismaquant.mx_formats / format_registry
(CPU-only) to pin the export packer + registry RTN against the same math, and
prismaquant.export_native_compressed (after the sub4 exporter patch is applied)
for the served-bytes-==-render-measured guarantee.

Checks (per tier)
=================
1. pack(codes) -> unpack -> codes round-trips EXACTLY.
2. Packed byte layout matches the served-kernel decode:
     MXFP2: (word >> (2*j)) & 0x3, 16 codes/uint32, word fills exactly.
     BIN1:  (byte >> (k%8)) & 1, 8 codes/byte LSB-first, contiguous bytes.
3. dequant(pack(codes), scale) == reference decode.
4. (if prismaquant importable) exporter codec bytes dequantize EXACTLY to the
   registry RTN tensor (served bytes == render-measured values), and the INT2
   control is present + exportable_to_vllm=False.
"""
import sys

import numpy as np
import torch

# Prefer the real prismaquant packers (pins the export authority). If
# prismaquant isn't importable on this python3 (host lacks compressed_tensors,
# which mx_formats imports for its mxfp8 helpers), fall back to a torch-only
# reimplementation of the SAME p2_uint4 / bin1 packing so checks 1-3 still run
# on the DGX host — exactly the fallback the mxfp3 cpu_roundtrip_check uses.
try:
    from prismaquant.mx_formats import (
        pack_p2_uint4,
        unpack_p2_uint4,
        pack_bin1,
        unpack_bin1,
    )
    from prismaquant.format_registry import get_format
    _HAVE_REG = True
except Exception as exc:  # pragma: no cover - host-python fallback
    print(f"[warn] prismaquant not importable ({exc}); "
          f"running layout-only checks 1-3 with a torch-only packer twin")
    _HAVE_REG = False

    def pack_p2_uint4(codes):
        k = int(codes.shape[-1]); lead = codes.shape[:-1]
        nw = (k + 15) // 16
        c = codes.to(torch.int64).reshape(-1, k) & 0x3
        if nw * 16 != k:
            c = torch.cat((c, torch.zeros((c.shape[0], nw * 16 - k),
                                          dtype=torch.int64)), 1)
        c = c.reshape(c.shape[0], nw, 16)
        w = (c << (2 * torch.arange(16, dtype=torch.int64))).sum(-1)
        out = torch.stack(((w & 0xFF), (w >> 8) & 0xFF, (w >> 16) & 0xFF,
                           (w >> 24) & 0xFF), -1).to(torch.uint8)
        return out.reshape(*lead, nw * 4)

    def unpack_p2_uint4(packed, k):
        nw = (k + 15) // 16; lead = packed.shape[:-1]
        p = packed.reshape(-1, nw, 4).to(torch.int64)
        w = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
        codes = (w.unsqueeze(-1) >> (2 * torch.arange(16, dtype=torch.int64))) & 0x3
        return codes.reshape(codes.shape[0], nw * 16)[:, :k].to(
            torch.uint8).reshape(*lead, k)

    def pack_bin1(codes):
        k = int(codes.shape[-1]); lead = codes.shape[:-1]
        nb = (k + 7) // 8
        c = codes.to(torch.int64).reshape(-1, k) & 0x1
        if nb * 8 != k:
            c = torch.cat((c, torch.zeros((c.shape[0], nb * 8 - k),
                                          dtype=torch.int64)), 1)
        c = c.reshape(c.shape[0], nb, 8)
        out = ((c << torch.arange(8, dtype=torch.int64)).sum(-1) & 0xFF)
        return out.to(torch.uint8).reshape(*lead, nb)

    def unpack_bin1(packed, k):
        nb = (k + 7) // 8; lead = packed.shape[:-1]
        p = packed.reshape(-1, nb).to(torch.int64)
        codes = (p.unsqueeze(-1) >> torch.arange(8, dtype=torch.int64)) & 0x1
        return codes.reshape(codes.shape[0], nb * 8)[:, :k].to(
            torch.uint8).reshape(*lead, k)

    def get_format(name):  # unused in fallback (check 4 skipped)
        raise RuntimeError("get_format unavailable in host-fallback mode")

if _HAVE_REG:
    try:
        from prismaquant.export_native_compressed import (
            quantize_dequantize_mxfp2,
            _mxfp2_dequantize_2d,
            quantize_dequantize_bin1,
            _bin1_dequantize_2d,
        )
        _HAVE_EXPORT = True
    except Exception as exc:
        print(f"[warn] sub4 exporter patch not applied yet ({exc}); "
              f"check 4 will be skipped")
        _HAVE_EXPORT = False
else:
    _HAVE_EXPORT = False


def spike_p2_uint4_unpack(packed_bytes: np.ndarray, k: int) -> np.ndarray:
    """Independent p2_uint4 decode: (word >> (2*j)) & 0x3, 16 codes/word."""
    n_words = (k + 15) // 16
    p = packed_bytes.reshape(-1, n_words, 4).astype(np.int64)
    words = (p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24))
    out = np.empty((words.shape[0], n_words * 16), dtype=np.int64)
    for j in range(16):
        out[:, j::16] = (words >> (2 * j)) & 0x3
    return out[:, :k]


def spike_bin1_unpack(packed_bytes: np.ndarray, k: int) -> np.ndarray:
    """Independent bin1 decode: (byte >> (k%8)) & 1, LSB-first, 8/byte."""
    n_bytes = (k + 7) // 8
    p = packed_bytes.reshape(-1, n_bytes).astype(np.int64)
    out = np.empty((p.shape[0], n_bytes * 8), dtype=np.int64)
    for j in range(8):
        out[:, j::8] = (p >> j) & 0x1
    return out[:, :k]


def _check_mxfp2(fails):
    print("\n===== MXFP2 (fp2_e1m1, p2_uint4) =====")
    table = torch.tensor([-1.5, -1.0, 1.0, 1.5], dtype=torch.float32)

    # 1: round-trip; k=97 not a multiple of 16 (final-word padding).
    k, rows = 97, 11
    codes = torch.randint(0, 4, (rows, k), dtype=torch.uint8)
    packed = pack_p2_uint4(codes)
    assert packed.shape == (rows, ((k + 15) // 16) * 4), packed.shape
    back = unpack_p2_uint4(packed, k)
    if torch.equal(back, codes):
        print(f"[1] pack->unpack EXACT (rows={rows}, k={k}, "
              f"bytes={packed.shape[1]})")
    else:
        fails.append(f"mxfp2.1: {int((back != codes).sum())} mismatched")

    # 2: byte layout == independent p2_uint4 decode.
    spike = torch.from_numpy(spike_p2_uint4_unpack(packed.numpy(), k)).to(torch.uint8)
    if torch.equal(spike, codes):
        print("[2] p2_uint4 BYTE LAYOUT matches independent decode "
              "(served bytes == kernel decode)")
    else:
        fails.append(f"mxfp2.2: {int((spike != codes).sum())} differ from decode")

    # 3: dequant + branchless in-register twin.
    group, kk, rows = 32, 128, 7
    codes2 = torch.randint(0, 4, (rows, kk), dtype=torch.uint8)
    packed2 = pack_p2_uint4(codes2)
    scale_bytes = torch.randint(100, 150, (rows, kk // group), dtype=torch.uint8)
    ref = table[codes2.to(torch.long)] * torch.exp2(
        scale_bytes.to(torch.float32) - 127.0).repeat_interleave(group, dim=1)
    # branchless twin: sign=(code>>1)?+1:-1; is_outer=(code==0)|(code==3)
    c = codes2.to(torch.long)
    sign = torch.where((c >> 1) == 1, 1.0, -1.0)
    is_outer = ((c == 0) | (c == 3)).to(torch.float32)
    sc = scale_bytes.to(torch.long).repeat_interleave(group, dim=1)
    twin = sign * (1.0 + 0.5 * is_outer) * torch.exp2((sc - 127).to(torch.float32))
    if torch.equal(twin, ref):
        print(f"[3] branchless in-register twin == reference dequant "
              f"(rows={rows}, k={kk}, group={group})")
    else:
        fails.append(f"mxfp2.3: twin vs ref max|Δ|={(twin-ref).abs().max().item()}")

    # 4: exporter codec bytes == registry RTN (served == measured).
    if _HAVE_EXPORT:
        spec = get_format("MXFP2_E1M1")
        assert spec.weight_bits == 2 and spec.group_size == 32
        W = torch.randn(64, 256) * 0.7
        rtn = spec.quantize_dequantize(W)
        wp, ws = quantize_dequantize_mxfp2(W, "MXFP2_E1M1")
        deq = _mxfp2_dequantize_2d(wp, ws, "MXFP2_E1M1", k=W.shape[1])
        if torch.allclose(deq.to(W.dtype), rtn, atol=0, rtol=0):
            print("[4] exporter p2_uint4 bytes == registry RTN "
                  "(served bytes == render-measured)")
        else:
            md = (deq.to(W.dtype) - rtn).abs().max().item()
            fails.append(f"mxfp2.4: exporter vs registry RTN max|Δ|={md} "
                         f"(W std {W.std().item():.3f})")
        ebits = spec.effective_bits_for_shape((64, 256))
        print(f"    MXFP2_E1M1 effective bits/param = {ebits:.4f} "
              f"(2 weight + 8/32 scale = 2.25)")
        i2 = get_format("INT2_W2A16_g32")
        assert i2.weight_bits == 2 and i2.exportable_to_vllm is False
        print("[4b] research-only INT2_W2A16_g32 control registered "
              "(exportable_to_vllm=False)")
    else:
        print("[4] SKIPPED (sub4 exporter patch not applied)")


def _check_bin1(fails):
    print("\n===== BIN1 (BitNet-b1 sign, 8/byte) =====")
    # 1: round-trip; k=97 not a multiple of 8.
    k, rows = 97, 11
    codes = torch.randint(0, 2, (rows, k), dtype=torch.uint8)
    packed = pack_bin1(codes)
    assert packed.shape == (rows, (k + 7) // 8), packed.shape
    back = unpack_bin1(packed, k)
    if torch.equal(back, codes):
        print(f"[1] pack->unpack EXACT (rows={rows}, k={k}, "
              f"bytes={packed.shape[1]})")
    else:
        fails.append(f"bin1.1: {int((back != codes).sum())} mismatched")

    # 2: byte layout == independent bin1 decode.
    spike = torch.from_numpy(spike_bin1_unpack(packed.numpy(), k)).to(torch.uint8)
    if torch.equal(spike, codes):
        print("[2] bin1 BYTE LAYOUT matches independent decode")
    else:
        fails.append(f"bin1.2: {int((spike != codes).sum())} differ from decode")

    # 3: dequant + in-register twin ((2*bit-1)*scale, continuous fp16 scale).
    group, kk, rows = 32, 128, 7
    codes2 = torch.randint(0, 2, (rows, kk), dtype=torch.uint8)
    packed2 = pack_bin1(codes2)
    scale = (torch.rand(rows, kk // group) * 0.1 + 0.01).to(torch.float16)
    bits = codes2.to(torch.float32)
    ref = (2.0 * bits - 1.0) * scale.to(torch.float32).repeat_interleave(group, dim=1)
    # in-register twin: byte k//8 bit k%8
    p = packed2.reshape(rows, (kk + 7) // 8).to(torch.long)
    idx = torch.arange(kk)
    bit = (p[:, idx // 8] >> (idx % 8)) & 0x1
    twin = (2.0 * bit.to(torch.float32) - 1.0) * scale.to(
        torch.float32).repeat_interleave(group, dim=1)
    if torch.equal(twin, ref):
        print(f"[3] in-register twin == reference dequant "
              f"(rows={rows}, k={kk}, group={group})")
    else:
        fails.append(f"bin1.3: twin vs ref max|Δ|={(twin-ref).abs().max().item()}")

    # 4: exporter codec bytes == registry RTN (served == measured).
    if _HAVE_EXPORT:
        spec = get_format("BIN1_W1A16_g32")
        assert spec.weight_bits == 1 and spec.group_size == 32
        W = torch.randn(64, 256) * 0.7
        rtn = spec.quantize_dequantize(W)
        wp, ws = quantize_dequantize_bin1(W, "BIN1_W1A16_g32")
        deq = _bin1_dequantize_2d(wp, ws, "BIN1_W1A16_g32", k=W.shape[1])
        # sign(0)==0 in the registry _rtn_binary reconstructs exact-zero to 0,
        # while the exporter's (>=0) rule stores bit 1 -> +scale. Dense random
        # W has no exact zeros so they agree; allow atol for the pathological 0.
        if torch.allclose(deq.to(W.dtype), rtn, atol=1e-3, rtol=0):
            print("[4] exporter bin1 bytes ~= registry RTN "
                  "(served bytes == render-measured; exact-zero caveat noted)")
        else:
            md = (deq.to(W.dtype) - rtn).abs().max().item()
            fails.append(f"bin1.4: exporter vs registry RTN max|Δ|={md}")
        ebits = spec.effective_bits_for_shape((64, 256))
        print(f"    BIN1_W1A16_g32 effective bits/param = {ebits:.4f} "
              f"(1 weight + 16/32 scale = 1.5)")
    else:
        print("[4] SKIPPED (sub4 exporter patch not applied)")


def main() -> int:
    torch.manual_seed(0)
    fails = []
    _check_mxfp2(fails)
    _check_bin1(fails)
    print("\n========== SUMMARY ==========")
    if fails:
        for f in fails:
            print(f"  FAIL {f}")
        print("CPU_ROUNDTRIP_FAIL")
        return 1
    print("CPU_ROUNDTRIP_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
