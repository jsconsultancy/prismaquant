#!/usr/bin/env python3
"""CPU round-trip + byte-layout check for the MXFP3 (p3_uint4) 3-bit format.

Boundary-safe: pure numpy/torch, NO GPU, small tensors. Run in the DGX scratch
dir per the task boundaries:

    scp tools/dgx_ops/mxfp3/cpu_roundtrip_check.py dgx:/home/jason/pq-3bit-dev/
    ssh dgx 'python3 /home/jason/pq-3bit-dev/cpu_roundtrip_check.py'

(host python3 has numpy + torch). It does NOT import vllm — it reimplements the
spike's _p3_uint4 unpack independently and checks the PrismaQuant packer's bytes
decode to the SAME codes the spike kernel would, so served bytes == benched
bytes. It DOES import prismaquant.mx_formats / format_registry (CPU-only) to pin
the export packer + the registry RTN against the same math.

Checks
======
1. pack(codes) -> unpack -> codes round-trips EXACTLY for all 8 codes.
2. p3_uint4 byte layout match: the packed bytes, viewed as little-endian
   uint32 words, decode via the spike's exact `(word >> (3*j)) & 0x7` to the
   original codes (10 codes/word, top 2 bits zero).
3. dequant(pack(codes), scale) == decode_table[codes] * 2**(scale-127), and
   the in-register decode twin (kernel math) equals the reference dequant.
4. The exporter's MXFP3 codec bytes dequantize to EXACTLY the registry RTN
   tensor (served bytes == render-measured values).
"""
import sys

import numpy as np
import torch

# Allow running from the repo root OR the scratch dir (repo on PYTHONPATH).
try:
    from prismaquant.mx_formats import (
        FP3_CODES_PER_WORD,
        fp3_decode_table,
        pack_fp3_codes,
        unpack_fp3_codes,
    )
    from prismaquant.export_native_compressed import (
        _mxfp3_dequantize_2d,
        quantize_dequantize_mxfp3,
    )
    from prismaquant.format_registry import get_format
    _HAVE_PRISMAQUANT = True
except Exception as exc:  # pragma: no cover - scratch-dir fallback
    print(f"[warn] prismaquant not importable ({exc}); running layout-only checks")
    _HAVE_PRISMAQUANT = False
    FP3_CODES_PER_WORD = 10

    def fp3_decode_table(variant="fp3_e2m0"):
        vals = []
        for code in range(8):
            sign = -1.0 if (code >> 2) & 1 else 1.0
            e = (code >> 0) & 0x3
            vals.append(0.0 if e == 0 else sign * (2.0 ** (e - 1)))
        return torch.tensor(vals, dtype=torch.float32)

    def pack_fp3_codes(codes):
        k = int(codes.shape[-1])
        lead = codes.shape[:-1]
        n_words = (k + 9) // 10
        c = codes.to(torch.int64).reshape(-1, k) & 0x7
        if n_words * 10 != k:
            pad = torch.zeros((c.shape[0], n_words * 10 - k), dtype=torch.int64)
            c = torch.cat((c, pad), 1)
        c = c.reshape(c.shape[0], n_words, 10)
        shifts = 3 * torch.arange(10, dtype=torch.int64)
        w = (c << shifts).sum(-1)
        out = torch.stack(((w & 0xFF), (w >> 8) & 0xFF, (w >> 16) & 0xFF,
                           (w >> 24) & 0xFF), -1).to(torch.uint8)
        return out.reshape(*lead, n_words * 4)

    def unpack_fp3_codes(packed, k):
        n_words = (k + 9) // 10
        lead = packed.shape[:-1]
        p = packed.reshape(-1, n_words, 4).to(torch.int64)
        w = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
        shifts = 3 * torch.arange(10, dtype=torch.int64)
        codes = (w.unsqueeze(-1) >> shifts) & 0x7
        return codes.reshape(codes.shape[0], n_words * 10)[:, :k].to(
            torch.uint8).reshape(*lead, k)


def spike_p3_uint4_unpack(packed_bytes: torch.Tensor, k: int) -> torch.Tensor:
    """Independent reimplementation of spike_packed3_bandwidth.py::_p3_uint4.

    Views the byte buffer as little-endian uint32 words and extracts code j
    of word w as `(word >> (3*j)) & 0x7` for j in 0..9 — the EXACT decode the
    benched kernel runs. Returns the first k codes.
    """
    n_words = (k + 9) // 10
    p = packed_bytes.reshape(-1, n_words, 4).astype(np.int64)
    words = (p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24))
    out = np.empty((words.shape[0], n_words * 10), dtype=np.int64)
    for j in range(10):  # mirrors the kernel's `for j in range(10)`
        out[:, j::10] = (words >> (3 * j)) & 0x7
    return out[:, :k]


def main() -> int:
    torch.manual_seed(0)
    fails = []

    # --- Check 1: pack -> unpack round-trips exactly for all codes ---
    # k = 97 deliberately not a multiple of 10 (exercises final-word padding).
    k = 97
    rows = 11
    codes = torch.randint(0, 8, (rows, k), dtype=torch.uint8)
    packed = pack_fp3_codes(codes)
    assert packed.shape == (rows, ((k + 9) // 10) * 4), packed.shape
    back = unpack_fp3_codes(packed, k)
    if torch.equal(back, codes):
        print(f"[1] pack->unpack round-trip EXACT  (rows={rows}, k={k}, "
              f"packed_bytes={packed.shape[1]})")
    else:
        nbad = int((back != codes).sum())
        fails.append(f"check1: {nbad} codes mismatched on round-trip")

    # Padding bits (top 2 of each word) must be zero -> byte index 3 of each
    # word is 0 whenever the high code is valid; assert no spurious bits.
    words = packed.reshape(rows, -1, 4).to(torch.int64)
    w = words[..., 0] | (words[..., 1] << 8) | (words[..., 2] << 16) | (words[..., 3] << 24)
    if int((w >> 30).sum()) == 0:
        print("[1b] p3_uint4 padding bits (30,31) all zero")
    else:
        fails.append("check1b: nonzero padding bits in packed words")

    # --- Check 2: byte layout == spike _p3_uint4 decode ---
    spike_codes = torch.from_numpy(
        spike_p3_uint4_unpack(packed.numpy(), k)
    ).to(torch.uint8)
    if torch.equal(spike_codes, codes):
        print("[2] p3_uint4 BYTE LAYOUT matches spike_packed3_bandwidth.py "
              "(served bytes == benched bytes)")
    else:
        nbad = int((spike_codes != codes).sum())
        fails.append(f"check2: {nbad} codes differ from spike _p3_uint4 decode")

    # --- Check 3: dequant correctness + in-register kernel twin ---
    table = fp3_decode_table("fp3_e2m0")
    print(f"    fp3_e2m0 grid = {sorted(set(table.tolist()))}")
    group = 32
    kk = 128  # multiple of group and gives 13 words
    rows = 7
    codes2 = torch.randint(0, 8, (rows, kk), dtype=torch.uint8)
    packed2 = pack_fp3_codes(codes2)
    scale_bytes = torch.randint(100, 150, (rows, kk // group), dtype=torch.uint8)
    # reference dequant: table[code] * 2**(scale-127), scale per group of 32
    ref_vals = table[codes2.to(torch.long)]
    scale_f = torch.exp2(scale_bytes.to(torch.float32) - 127.0)
    ref = ref_vals * scale_f.repeat_interleave(group, dim=1)

    # in-register kernel-math twin: word/bit index + fp3_e2m0 decode fused
    e_bits = 2
    bias = 1
    n_words = (kk + 9) // 10
    p = packed2.reshape(rows, n_words, 4).to(torch.int64)
    wds = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
    idx = torch.arange(kk)
    code_k = (wds[:, idx // 10] >> ((idx % 10) * 3)) & 0x7
    sign = torch.where((code_k >> e_bits) == 1, -1.0, 1.0)
    exp_field = code_k & 0x3
    sc = scale_bytes.to(torch.long).repeat_interleave(group, dim=1)
    pow2 = (exp_field - bias + sc - 127).to(torch.float32)
    twin = torch.where(exp_field == 0, torch.zeros_like(sign), sign * torch.exp2(pow2))

    if torch.equal(twin, ref):
        print(f"[3] in-register decode twin == reference dequant  "
              f"(rows={rows}, k={kk}, group={group})")
    else:
        md = (twin - ref).abs().max().item()
        fails.append(f"check3: kernel-twin vs reference dequant max|Δ|={md}")

    # --- Check 4: exporter codec bytes == registry RTN (served == measured) ---
    if _HAVE_PRISMAQUANT:
        spec = get_format("MXFP3_E2M0")
        assert spec.weight_bits == 3 and spec.group_size == 32
        # GPU-proven 2026-06-27: tools/dgx_ops/mxfp3/gpu_test_mxfp3.py passed
        # correctness (fused-MoE relL2 ~4e-3 at M=1 and M=128 on GB10), so the
        # registry's exportable_to_vllm=True is justified. (Throughput is still
        # ALU/launch-bound at small shapes — a kernel-perf TODO, not correctness.)
        assert spec.exportable_to_vllm is True, "MXFP3 is GPU-proven (gpu_test_mxfp3 PASS)"
        W = torch.randn(64, 256) * 0.7
        rtn = spec.quantize_dequantize(W)  # render-measured dequant
        wp, ws = quantize_dequantize_mxfp3(W, "MXFP3_E2M0")
        deq = _mxfp3_dequantize_2d(wp, ws, "MXFP3_E2M0", k=W.shape[1])
        if torch.allclose(deq.to(W.dtype), rtn, atol=0, rtol=0):
            print("[4] exporter p3_uint4 bytes dequantize EXACTLY to the "
                  "registry RTN tensor (served bytes == render-measured)")
        else:
            md = (deq.to(W.dtype) - rtn).abs().max().item()
            # report relative scale too
            print(f"    max|Δ|={md}  (W std {W.std().item():.3f})")
            fails.append(f"check4: exporter vs registry RTN max|Δ|={md}")
        # bits/param sanity
        ebits = spec.effective_bits_for_shape((64, 256))
        print(f"    MXFP3_E2M0 effective bits/param = {ebits:.4f} "
              f"(3 weight + 8/32 scale = 3.25)")

        # research-only INT3 control present and distinct
        i3 = get_format("INT3_W3A16_g32")
        assert i3.weight_bits == 3 and i3.exportable_to_vllm is False
        print("[4b] research-only INT3_W3A16_g32 control registered "
              "(exportable_to_vllm=False)")
    else:
        print("[4] SKIPPED (prismaquant not importable in this dir)")

    # --- Check 5: registry RTN == exporter codec, replicated STANDALONE ---
    # Torch-only (no compressed_tensors), so it runs on the DGX host python3.
    # Reimplements BOTH the registry renderer (_rtn_fp_codebook + the
    # _snap_scale_e8m0 num_bits=None fallback) and the exporter codec
    # (_mxfp3_grouped_codec + _mx_base_exponent_from_amax fallback) for
    # fp3_e2m0 and asserts they produce the SAME dequant AND that the packed
    # bytes round-trip back to those values. This is the "served == measured"
    # guarantee that prismaquant check 4 makes, validated without its deps.
    import math as _math
    table5 = fp3_decode_table("fp3_e2m0")
    keep = [c for c in range(8) if c != 0b100]
    cb = table5[keep]
    order = torch.argsort(cb)
    cb = cb[order].contiguous()
    code_lut = torch.tensor(keep, dtype=torch.uint8)[order].contiguous()
    cmax = float(cb.abs().max())  # 4.0

    def _rounded_amax_pow2(amax):
        x = amax.to(torch.float32).clamp_min(torch.finfo(torch.float32).tiny)
        raw = x.view(torch.int32).to(torch.int64)
        rounded = torch.bitwise_and(raw + (1 << 21), ((1 << 9) - 1) << 23)
        return rounded.to(torch.int32).view(torch.float32)

    def _bucketize_rtn(x):
        idx = torch.bucketize(x.contiguous(), cb)
        lo = cb[(idx - 1).clamp_min(0)]
        hi = cb[idx.clamp_max(cb.numel() - 1)]
        chosen_hi = (hi - x).abs() < (x - lo).abs()
        return torch.where(chosen_hi, hi, lo), chosen_hi, idx

    W5 = torch.randn(48, 192) * 0.6
    g = W5.reshape(48, 192 // 32, 32).float()
    amax = g.abs().amax(-1).clamp_min(1e-8)
    rounded = _rounded_amax_pow2(amax)
    eoff = _math.floor(_math.log2(cmax))

    # registry path: real scale max_abs/cmax, then snap -> 2**snapped_exp
    snapped_exp = (torch.floor(torch.log2(rounded)) - eoff).clamp(-127, 127)
    s_reg = torch.pow(torch.tensor(2.0), snapped_exp)
    q_reg, _, _ = _bucketize_rtn(g / s_reg.unsqueeze(-1))
    deq_reg = (q_reg * s_reg.unsqueeze(-1)).reshape(48, 192)

    # exporter path: unbiased exponent -> scale, codes, pack, dequant
    exp_unb = (torch.floor(torch.log2(rounded)) - float(eoff)).clamp(-127, 127)
    s_exp = torch.pow(torch.tensor(2.0), exp_unb)
    x_exp = g / s_exp.unsqueeze(-1)
    _, chosen_hi, idx = _bucketize_rtn(x_exp)
    chosen = torch.where(chosen_hi, idx.clamp_max(cb.numel() - 1),
                         (idx - 1).clamp_min(0))
    codes5 = code_lut[chosen]
    k5 = 192
    packed5 = pack_fp3_codes(codes5.reshape(48, k5))
    e8m0 = (exp_unb + 127).to(torch.int32).clamp(0, 255).to(torch.uint8)
    # dequant from STORED bytes (the served path)
    codes_back = unpack_fp3_codes(packed5, k5).to(torch.long)
    vals_back = table5[codes_back]
    s_from_bytes = torch.exp2(e8m0.to(torch.float32) - 127.0)
    deq_bytes = vals_back.reshape(48, k5) * s_from_bytes.repeat_interleave(32, 1)

    if torch.equal(deq_reg, deq_bytes):
        print("[5] STANDALONE registry-RTN == exporter-stored-bytes dequant "
              "(served bytes == render-measured, no compressed_tensors needed)")
    else:
        md = (deq_reg - deq_bytes).abs().max().item()
        fails.append(f"check5: standalone registry vs stored-bytes max|Δ|={md}")

    print()
    if fails:
        print("FAIL:")
        for f in fails:
            print("  -", f)
        return 1
    print("MXFP3_CPU_ROUNDTRIP_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
