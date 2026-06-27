"""Shared OCP-MX quantization adapters backed by compressed-tensors.

MXFP8_E4M3 is a commodity compressed-tensors/vLLM format: grouped FP8
values with E8M0 power-of-two scales. Keep the qparam and cast semantics in
one place and defer scale generation to compressed-tensors, which is the
load/export authority for this on-disk representation.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from compressed_tensors.compressors.mx_utils import (
    compress_mx_scale,
    decompress_mx_scale,
)
from compressed_tensors.quantization.lifecycle.forward import quantize
from compressed_tensors.quantization.quant_scheme import MXFP8
from compressed_tensors.quantization.utils.helpers import calculate_qparams

from prismaquant.fp8_dynamic import fp8_dynamic_activation_qdq_vllm


@dataclass(frozen=True)
class MXFP8Result:
    quant: torch.Tensor
    scale: torch.Tensor
    dequant: torch.Tensor


# ---------------------------------------------------------------------------
# OCP MX FP6 element format (fp6_e3m2 / fp6_e2m3).
#
# compressed-tensors has no fp6 support, so the load/export authority for
# these elements is amd-quark's `Pack_fp6` (the implementation behind vLLM's
# `mxfp6_utils.dequant_mxfp6`). The bit semantics and the 4-codes-into-3-bytes
# layout below mirror it exactly; the export-side reconciliation tests pin
# both against an independent in-test reimplementation.
# ---------------------------------------------------------------------------
FP6_VARIANTS: dict[str, tuple[int, int]] = {
    "fp6_e3m2": (3, 2),
    "fp6_e2m3": (2, 3),
}
FP6_ELEMENT_MAX: dict[str, float] = {
    "fp6_e3m2": 28.0,
    "fp6_e2m3": 7.5,
}

_FP6_DECODE_TABLES: dict[str, torch.Tensor] = {}


def fp6_decode_table(variant: str) -> torch.Tensor:
    """Return the 64-entry fp6 code → float32 value table for ``variant``.

    Codes are `s | e(e_bits) | m(m_bits)` IEEE-style minifloats with bias
    `2**(e_bits-1) - 1` and SUBNORMALS at e == 0 (`m/2**m_bits * 2**(1-bias)`),
    matching amd-quark's bit-shift decode. fp6 has no inf/nan codes.
    """
    cached = _FP6_DECODE_TABLES.get(variant)
    if cached is not None:
        return cached
    if variant not in FP6_VARIANTS:
        raise ValueError(
            f"unknown fp6 variant {variant!r}; expected one of "
            f"{sorted(FP6_VARIANTS)}"
        )
    e_bits, m_bits = FP6_VARIANTS[variant]
    bias = (1 << (e_bits - 1)) - 1
    vals = []
    for code in range(64):
        sign = -1.0 if (code >> 5) & 1 else 1.0
        e = (code >> m_bits) & ((1 << e_bits) - 1)
        m = code & ((1 << m_bits) - 1)
        if e == 0:
            mag = (m / (1 << m_bits)) * (2.0 ** (1 - bias))
        else:
            mag = (1.0 + m / (1 << m_bits)) * (2.0 ** (e - bias))
        vals.append(sign * mag)
    table = torch.tensor(vals, dtype=torch.float32)
    _FP6_DECODE_TABLES[variant] = table
    return table


def pack_fp6_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack 6-bit fp6 codes (4 values → 3 bytes) in amd-quark's layout.

    ``codes`` is uint8 with values in [0, 64) and a final dimension divisible
    by 4. Each quadruple [v0, v1, v2, v3] forms the 24-bit word
    `(v3<<18)|(v2<<12)|(v1<<6)|v0`, stored little-endian as bytes
    `[w & 0xFF, (w>>8) & 0xFF, (w>>16) & 0xFF]` — the order quark's
    `Pack_fp6.pack` emits and `mfma_scale_f32_16x16x128_f8f6f4` expects.
    """
    if codes.shape[-1] % 4 != 0:
        raise ValueError(
            f"fp6 packing requires a final dimension divisible by 4, "
            f"got {codes.shape[-1]}"
        )
    quads = codes.reshape(*codes.shape[:-1], -1, 4).to(torch.int32)
    v0, v1, v2 = quads[..., 0], quads[..., 1], quads[..., 2]
    v3 = quads[..., 3]
    word = (v3 << 18) | (v2 << 12) | (v1 << 6) | v0
    b_low = word & 0xFF
    b_mid = (word >> 8) & 0xFF
    b_high = (word >> 16) & 0xFF
    packed = torch.stack((b_low, b_mid, b_high), dim=-1).to(torch.uint8)
    return packed.reshape(*codes.shape[:-1], codes.shape[-1] // 4 * 3)


def unpack_fp6_codes(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_fp6_codes` (quark `Pack_fp6.unpack` layout)."""
    if packed.shape[-1] % 3 != 0:
        raise ValueError(
            f"fp6 unpacking requires a final dimension divisible by 3, "
            f"got {packed.shape[-1]}"
        )
    trips = packed.reshape(*packed.shape[:-1], -1, 3).to(torch.int32)
    b_low, b_mid, b_high = trips[..., 0], trips[..., 1], trips[..., 2]
    v0 = b_low & 0x3F
    v1 = ((b_mid & 0x0F) << 2) | (b_low >> 6)
    v2 = ((b_high & 0x03) << 4) | (b_mid >> 4)
    v3 = b_high >> 2
    codes = torch.stack((v0, v1, v2, v3), dim=-1).to(torch.uint8)
    return codes.reshape(*packed.shape[:-1], packed.shape[-1] // 3 * 4)


# ---------------------------------------------------------------------------
# OCP-style 3-bit element (fp3_e2m0) + the p3_uint4 packed layout.
#
# fp3_e2m0 is a 1-sign / 2-exp / 0-mantissa minifloat (bias 1, no inf/nan,
# e == 0 -> 0; magnitude grid {0, 1, 2, 4}, element_max 4.0), the serving
# element chosen for the GB10 3-bit format. The p3_uint4 packing matches
# ``spike_packed3_bandwidth.py::_p3_uint4`` exactly: a stream of little-endian
# uint32 words, each holding 10 codes in bits ``[3j, 3j+3)`` for j = 0..9 with
# the top 2 bits zero padding. Codes never straddle a 32-bit boundary, so the
# served bytes == the benched bytes and the kernel unpack is a flat
# ``(word >> (3*j)) & 0x7``. This is the export-side authority; the served
# vLLM image carries its own twin in ``vllm_patches/mxfp3/mxfp3_dequant.py``.
# ---------------------------------------------------------------------------
FP3_VARIANTS: dict[str, tuple[int, int]] = {
    "fp3_e2m0": (2, 0),
}
FP3_ELEMENT_MAX: dict[str, float] = {
    "fp3_e2m0": 4.0,
}
FP3_CODES_PER_WORD = 10
FP3_BYTES_PER_WORD = 4

_FP3_DECODE_TABLES: dict[str, torch.Tensor] = {}


def fp3_decode_table(variant: str) -> torch.Tensor:
    """Return the 8-entry fp3 code -> float32 value table for ``variant``.

    Minifloat semantics identical to :func:`fp6_decode_table` (bias
    ``2**(e_bits-1)-1``, subnormal ``e == 0``); fp3_e2m0 is mantissa-free so
    ``e == 0`` is exactly 0 and the grid is ``{0, ±1, ±2, ±4}``.
    """
    cached = _FP3_DECODE_TABLES.get(variant)
    if cached is not None:
        return cached
    if variant not in FP3_VARIANTS:
        raise ValueError(
            f"unknown fp3 variant {variant!r}; expected one of "
            f"{sorted(FP3_VARIANTS)}"
        )
    e_bits, m_bits = FP3_VARIANTS[variant]
    bias = (1 << (e_bits - 1)) - 1
    vals = []
    for code in range(8):
        sign = -1.0 if (code >> (e_bits + m_bits)) & 1 else 1.0
        e = (code >> m_bits) & ((1 << e_bits) - 1)
        m = code & ((1 << m_bits) - 1) if m_bits else 0
        if e == 0:
            mag = (m / (1 << m_bits)) * (2.0 ** (1 - bias)) if m_bits else 0.0
        else:
            frac = (m / (1 << m_bits)) if m_bits else 0.0
            mag = (1.0 + frac) * (2.0 ** (e - bias))
        vals.append(sign * mag)
    table = torch.tensor(vals, dtype=torch.float32)
    _FP3_DECODE_TABLES[variant] = table
    return table


def pack_fp3_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack 3-bit codes (values in [0, 8)) into the p3_uint4 byte layout.

    Codes are laid out 10 per little-endian uint32 word (bits ``[3j, 3j+3)``,
    top 2 bits zero); the final word is zero-padded if the K axis is not a
    multiple of 10. Returns uint8 ``[..., ceil(K/10) * 4]`` (4 little-endian
    bytes per word) — the exact bytes ``spike_packed3_bandwidth.py::_p3_uint4``
    streams.
    """
    k = int(codes.shape[-1])
    lead = codes.shape[:-1]
    n_words = (k + FP3_CODES_PER_WORD - 1) // FP3_CODES_PER_WORD
    padded = n_words * FP3_CODES_PER_WORD
    c = codes.to(torch.int64).reshape(-1, k) & 0x7
    if padded != k:
        pad = torch.zeros((c.shape[0], padded - k), dtype=torch.int64,
                          device=c.device)
        c = torch.cat((c, pad), dim=1)
    c = c.reshape(c.shape[0], n_words, FP3_CODES_PER_WORD)
    shifts = 3 * torch.arange(FP3_CODES_PER_WORD, device=c.device,
                              dtype=torch.int64)
    words = (c << shifts).sum(dim=-1)
    b0 = words & 0xFF
    b1 = (words >> 8) & 0xFF
    b2 = (words >> 16) & 0xFF
    b3 = (words >> 24) & 0xFF
    out = torch.stack((b0, b1, b2, b3), dim=-1).to(torch.uint8)
    out = out.reshape(c.shape[0], n_words * FP3_BYTES_PER_WORD)
    return out.reshape(*lead, n_words * FP3_BYTES_PER_WORD)


def unpack_fp3_codes(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of :func:`pack_fp3_codes`: p3_uint4 bytes -> ``k`` uint8 codes."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"fp3 packed tensor must be uint8, got {packed.dtype}")
    n_words = (k + FP3_CODES_PER_WORD - 1) // FP3_CODES_PER_WORD
    if packed.shape[-1] != n_words * FP3_BYTES_PER_WORD:
        raise ValueError(
            f"fp3 packed last dim {packed.shape[-1]} inconsistent with "
            f"k={k} (expected {n_words * FP3_BYTES_PER_WORD})"
        )
    lead = packed.shape[:-1]
    p = packed.reshape(-1, n_words, FP3_BYTES_PER_WORD).to(torch.int64)
    words = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
    shifts = 3 * torch.arange(FP3_CODES_PER_WORD, device=p.device,
                              dtype=torch.int64)
    codes = (words.unsqueeze(-1) >> shifts) & 0x7
    codes = codes.reshape(codes.shape[0], n_words * FP3_CODES_PER_WORD)[:, :k]
    return codes.to(torch.uint8).reshape(*lead, k)


# ---------------------------------------------------------------------------
# Low-bit coalesced packed layouts (GB10 perf, docs/gb10-lowbit-sparse-
# optimization.md §2 + §3). These mirror the p3_uint4 layout above exactly,
# one element-width at a time: a flat stream of little-endian uint32 words,
# N codes per word in bits ``[w*j, w*j+w)`` with the top bits zero-padding,
# codes never straddling a 32-bit boundary. The serving kernel reads flat
# coalesced uint32 words and unpacks with ``(word >> (w*j)) & mask`` — the
# pattern that let MXFP3 stream at ~86% of peak DRAM bandwidth, applied to
# fix MXFP6's uncoalesced 4-into-3-byte straddle (§2) and to provide trivially
# coalesced 2-bit / 1-bit codecs (§3). These are the export-side authorities;
# the served kernels are NOT built yet (the registry entries are gated
# exportable_to_vllm=False, min_capability_sm=121).
#
# p6_uint4: 5 fp6 codes per uint32 (bits [6j, 6j+6) for j=0..4, top 2 bits
# zero). Effective 6.4 bpp (vs 6.0 straddling / 8.0 codes8). Distinct from the
# quark ``pack_fp6_codes`` 4-into-3-byte layout above, which stays the Tier-1
# dequant authority; this is the coalesced Tier-2 perf layout.
# ---------------------------------------------------------------------------
FP6_CODES_PER_WORD = 5
FP6_BYTES_PER_WORD = 4


def pack_fp6_uint4(codes: torch.Tensor) -> torch.Tensor:
    """Pack 6-bit fp6 codes (values in [0, 64)) into the p6_uint4 byte layout.

    Codes are laid out 5 per little-endian uint32 word (bits ``[6j, 6j+6)``,
    top 2 bits zero); the final word is zero-padded if the K axis is not a
    multiple of 5. Returns uint8 ``[..., ceil(K/5) * 4]`` (4 little-endian
    bytes per word). The coalesced perf twin of :func:`pack_fp6_codes`; the
    kernel unpack is a flat ``(word >> (6*j)) & 0x3F``.
    """
    k = int(codes.shape[-1])
    lead = codes.shape[:-1]
    n_words = (k + FP6_CODES_PER_WORD - 1) // FP6_CODES_PER_WORD
    padded = n_words * FP6_CODES_PER_WORD
    c = codes.to(torch.int64).reshape(-1, k) & 0x3F
    if padded != k:
        pad = torch.zeros((c.shape[0], padded - k), dtype=torch.int64,
                          device=c.device)
        c = torch.cat((c, pad), dim=1)
    c = c.reshape(c.shape[0], n_words, FP6_CODES_PER_WORD)
    shifts = 6 * torch.arange(FP6_CODES_PER_WORD, device=c.device,
                              dtype=torch.int64)
    words = (c << shifts).sum(dim=-1)
    b0 = words & 0xFF
    b1 = (words >> 8) & 0xFF
    b2 = (words >> 16) & 0xFF
    b3 = (words >> 24) & 0xFF
    out = torch.stack((b0, b1, b2, b3), dim=-1).to(torch.uint8)
    out = out.reshape(c.shape[0], n_words * FP6_BYTES_PER_WORD)
    return out.reshape(*lead, n_words * FP6_BYTES_PER_WORD)


def unpack_fp6_uint4(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of :func:`pack_fp6_uint4`: p6_uint4 bytes -> ``k`` uint8 codes."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"fp6 packed tensor must be uint8, got {packed.dtype}")
    n_words = (k + FP6_CODES_PER_WORD - 1) // FP6_CODES_PER_WORD
    if packed.shape[-1] != n_words * FP6_BYTES_PER_WORD:
        raise ValueError(
            f"fp6 packed last dim {packed.shape[-1]} inconsistent with "
            f"k={k} (expected {n_words * FP6_BYTES_PER_WORD})"
        )
    lead = packed.shape[:-1]
    p = packed.reshape(-1, n_words, FP6_BYTES_PER_WORD).to(torch.int64)
    words = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
    shifts = 6 * torch.arange(FP6_CODES_PER_WORD, device=p.device,
                              dtype=torch.int64)
    codes = (words.unsqueeze(-1) >> shifts) & 0x3F
    codes = codes.reshape(codes.shape[0], n_words * FP6_CODES_PER_WORD)[:, :k]
    return codes.to(torch.uint8).reshape(*lead, k)


# ---------------------------------------------------------------------------
# p2_uint4: 16 two-bit codes per little-endian uint32 word (bits ``[2j, 2j+2)``
# for j = 0..15, no padding — 2*16 == 32 fills the word exactly). Codes in
# [0, 4). Same p3-style non-straddling coalesced layout; effective 2 bpp on the
# packed weights (scale amortized separately). Kernel unpack is a flat
# ``(word >> (2*j)) & 0x3``. (§3, the "p2_uint4 = 16 codes/uint32" option.)
# ---------------------------------------------------------------------------
P2_CODES_PER_WORD = 16
P2_BYTES_PER_WORD = 4


def pack_p2_uint4(codes: torch.Tensor) -> torch.Tensor:
    """Pack 2-bit codes (values in [0, 4)) into the p2_uint4 byte layout.

    Codes are laid out 16 per little-endian uint32 word (bits ``[2j, 2j+2)``);
    the final word is zero-padded if the K axis is not a multiple of 16.
    Returns uint8 ``[..., ceil(K/16) * 4]`` (4 little-endian bytes per word).
    """
    k = int(codes.shape[-1])
    lead = codes.shape[:-1]
    n_words = (k + P2_CODES_PER_WORD - 1) // P2_CODES_PER_WORD
    padded = n_words * P2_CODES_PER_WORD
    c = codes.to(torch.int64).reshape(-1, k) & 0x3
    if padded != k:
        pad = torch.zeros((c.shape[0], padded - k), dtype=torch.int64,
                          device=c.device)
        c = torch.cat((c, pad), dim=1)
    c = c.reshape(c.shape[0], n_words, P2_CODES_PER_WORD)
    shifts = 2 * torch.arange(P2_CODES_PER_WORD, device=c.device,
                              dtype=torch.int64)
    words = (c << shifts).sum(dim=-1)
    b0 = words & 0xFF
    b1 = (words >> 8) & 0xFF
    b2 = (words >> 16) & 0xFF
    b3 = (words >> 24) & 0xFF
    out = torch.stack((b0, b1, b2, b3), dim=-1).to(torch.uint8)
    out = out.reshape(c.shape[0], n_words * P2_BYTES_PER_WORD)
    return out.reshape(*lead, n_words * P2_BYTES_PER_WORD)


def unpack_p2_uint4(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of :func:`pack_p2_uint4`: p2_uint4 bytes -> ``k`` uint8 codes."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"p2 packed tensor must be uint8, got {packed.dtype}")
    n_words = (k + P2_CODES_PER_WORD - 1) // P2_CODES_PER_WORD
    if packed.shape[-1] != n_words * P2_BYTES_PER_WORD:
        raise ValueError(
            f"p2 packed last dim {packed.shape[-1]} inconsistent with "
            f"k={k} (expected {n_words * P2_BYTES_PER_WORD})"
        )
    lead = packed.shape[:-1]
    p = packed.reshape(-1, n_words, P2_BYTES_PER_WORD).to(torch.int64)
    words = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
    shifts = 2 * torch.arange(P2_CODES_PER_WORD, device=p.device,
                              dtype=torch.int64)
    codes = (words.unsqueeze(-1) >> shifts) & 0x3
    codes = codes.reshape(codes.shape[0], n_words * P2_CODES_PER_WORD)[:, :k]
    return codes.to(torch.uint8).reshape(*lead, k)


# ---------------------------------------------------------------------------
# bin1: 1-bit binary codec, 8 codes per byte, LSB-first within the byte (code j
# of byte b is bit ``(b*8 + j)``). Codes in {0, 1}. Effective 1 bpp on the
# packed weights. DECODE CONVENTION: bit 0 -> -1, bit 1 -> +1 (BitNet-b1 sign
# bit). The magnitude is supplied separately by the per-group scale (see
# ``_rtn_binary`` / BIN1_W1A16_g32 in format_registry.py) — this codec only
# stores the sign bit. (§3, "Pack 8 codes/byte".)
# ---------------------------------------------------------------------------
BIN1_CODES_PER_BYTE = 8


def pack_bin1(codes: torch.Tensor) -> torch.Tensor:
    """Pack 1-bit codes (values in {0, 1}) 8-per-byte, LSB-first.

    Code j of output byte b occupies bit ``j`` of that byte (``b*8 + j`` over
    the flattened K axis); the final byte is zero-padded if K is not a multiple
    of 8. Returns uint8 ``[..., ceil(K/8)]``. Decode maps bit 0 -> -1, bit
    1 -> +1 (the sign; magnitude is the per-group scale).
    """
    k = int(codes.shape[-1])
    lead = codes.shape[:-1]
    n_bytes = (k + BIN1_CODES_PER_BYTE - 1) // BIN1_CODES_PER_BYTE
    padded = n_bytes * BIN1_CODES_PER_BYTE
    c = codes.to(torch.int64).reshape(-1, k) & 0x1
    if padded != k:
        pad = torch.zeros((c.shape[0], padded - k), dtype=torch.int64,
                          device=c.device)
        c = torch.cat((c, pad), dim=1)
    c = c.reshape(c.shape[0], n_bytes, BIN1_CODES_PER_BYTE)
    shifts = torch.arange(BIN1_CODES_PER_BYTE, device=c.device,
                          dtype=torch.int64)
    out = (c << shifts).sum(dim=-1) & 0xFF
    out = out.to(torch.uint8).reshape(c.shape[0], n_bytes)
    return out.reshape(*lead, n_bytes)


def unpack_bin1(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of :func:`pack_bin1`: bin1 bytes -> ``k`` uint8 codes in {0, 1}.

    Returns the raw bits; apply the bit 0 -> -1 / bit 1 -> +1 convention at
    decode time (multiply ``2*code - 1`` by the per-group scale).
    """
    if packed.dtype != torch.uint8:
        raise ValueError(f"bin1 packed tensor must be uint8, got {packed.dtype}")
    n_bytes = (k + BIN1_CODES_PER_BYTE - 1) // BIN1_CODES_PER_BYTE
    if packed.shape[-1] != n_bytes:
        raise ValueError(
            f"bin1 packed last dim {packed.shape[-1]} inconsistent with "
            f"k={k} (expected {n_bytes})"
        )
    lead = packed.shape[:-1]
    p = packed.reshape(-1, n_bytes).to(torch.int64)
    shifts = torch.arange(BIN1_CODES_PER_BYTE, device=p.device,
                          dtype=torch.int64)
    codes = (p.unsqueeze(-1) >> shifts) & 0x1
    codes = codes.reshape(codes.shape[0], n_bytes * BIN1_CODES_PER_BYTE)[:, :k]
    return codes.to(torch.uint8).reshape(*lead, k)


def e8m0_to_scale(
    e8m0_uint8: torch.Tensor,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Decode compressed-tensors E8M0 scale bytes to float32 powers of two."""
    target_device = device if device is not None else e8m0_uint8.device
    return decompress_mx_scale(e8m0_uint8.to(device=target_device)).to(
        device=target_device,
        dtype=torch.float32,
    )


def mxfp8_e4m3_qdq(
    values: torch.Tensor,
    *,
    group_size: int = 32,
    fallback_plain_activation: bool = False,
) -> MXFP8Result:
    """Quantize/dequantize values as MXFP8_E4M3 using compressed-tensors.

    ``values`` may be any rank as long as the final dimension is the feature
    dimension. Scales are generated per final-dimension group and returned as
    uint8 E8M0 metadata with shape ``values.shape[:-1] + (K / group_size,)``.
    """
    orig_shape = values.shape
    if len(orig_shape) == 0:
        raise ValueError("MXFP8_E4M3 requires at least one tensor dimension")
    cols = int(orig_shape[-1])
    if cols % group_size != 0:
        if fallback_plain_activation:
            result = fp8_dynamic_activation_qdq_vllm(
                values,
                element_dtype=torch.float8_e4m3fn,
                element_max=float(torch.finfo(torch.float8_e4m3fn).max),
            )
            return MXFP8Result(
                quant=result.quant,
                scale=result.scale,
                dequant=result.dequant,
            )
        raise ValueError(
            f"MXFP8_E4M3 group_size={group_size} does not divide K={cols}"
        )

    rows = values.to(torch.float32).reshape(-1, cols)
    grouped = rows.reshape(rows.shape[0], cols // group_size, group_size)
    args = MXFP8["weights"]
    scale, zero_point = calculate_qparams(
        grouped.amin(dim=-1),
        grouped.amax(dim=-1),
        args,
    )
    quant_rows = quantize(
        rows,
        scale,
        zero_point,
        args,
        dtype=torch.float8_e4m3fn,
    )
    e8m0 = compress_mx_scale(scale, torch.uint8)
    scale_f = e8m0_to_scale(e8m0, device=values.device)
    dequant = (
        quant_rows.reshape_as(grouped).to(torch.float32)
        * scale_f.unsqueeze(-1)
    )
    scale_shape = (*orig_shape[:-1], cols // group_size)
    return MXFP8Result(
        quant=quant_rows.reshape(orig_shape),
        scale=e8m0.reshape(scale_shape),
        dequant=dequant.reshape(orig_shape),
    )


def mxfp8_e4m3_weight_qdq(
    weight: torch.Tensor,
    *,
    group_size: int = 32,
) -> MXFP8Result:
    return mxfp8_e4m3_qdq(weight, group_size=group_size)


def mxfp8_e4m3_activation_qdq_vllm(
    activation: torch.Tensor,
    *,
    group_size: int = 32,
) -> MXFP8Result:
    return mxfp8_e4m3_qdq(
        activation,
        group_size=group_size,
        fallback_plain_activation=True,
    )
