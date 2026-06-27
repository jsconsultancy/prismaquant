# SPDX-License-Identifier: Apache-2.0
# [mxfp2-patch] PrismaQuant spark-improvements MXFP2 Tier-2 packed-2-bit serving.
"""Pure-torch MXFP2 (fp2_e1m1) unpack + dequant + the p2_uint4 packer.

2-bit MX-style weight format for the GB10 (Blackwell sm_121a), the serving
analog of ``mxfp3_dequant.py`` one element-width down. On GB10 LLM decode is
DRAM-bandwidth-bound, so a 2-bit weight reads even fewer bytes than the 3-bit
fp3 path and the p2_uint4 packing (16 codes / uint32 word, codes NEVER straddle
a 32-bit boundary) is trivially coalesced — the same property that let p3_uint4
stream near the achievable read ceiling.

Element format — fp2_e1m1 (the MXFP2_E1M1 no-zero minifloat grid)
================================================================
At 2-bit under an E8M0 power-of-two group scale, the codebook is the no-zero
``{±1, ±1.5}`` grid (``prismaquant.format_registry._e1m1_codebook``): a
1-sign / 1-exp / 1-mantissa minifloat with bias 0 is degenerate, so the design
note's ``{±1, ±1.5}`` 2-level magnitude grid is used. The pow2-snapped group
scale puts the group max-abs anywhere in ``[2^k, 2^(k+1))``, so both magnitude
levels land INSIDE the occupied octave; a uniform INT2 ``{-2,-1,0,1}`` would
burn a level on exact 0 and on -2 (out of octave). Same multiplicative-
composition argument that made fp3_e2m0 beat INT3.

Codebook (sorted, the order ``_e1m1_codebook`` / the exporter argmin use)::

    code 00 -> -1.5    code 01 -> -1.0    code 10 -> +1.0    code 11 -> +1.5

element_max = 1.5. Branchless decode used by BOTH this CPU twin and the Triton
kernel::

    sign = (code >> 1) == 1 ? +1.0 : -1.0     # bit 1 is the sign
    is_outer = (code == 0) | (code == 3)        # |val| == 1.5 vs 1.0
    value = sign * (1.0 + 0.5 * is_outer) * group_scale

Packed layout — p2_uint4 (matches ``mx_formats.pack_p2_uint4``)
==============================================================
A stream of little-endian uint32 words, each holding 16 codes in bits
``[2j, 2j+2)`` for j = 0..15 — 2*16 == 32 fills the word EXACTLY, no padding
bits. Codes never straddle a 32-bit boundary, so the kernel unpacks each word
with ``(w >> (2*j)) & 0x3`` and the B operand is a plain coalesced uint32 word
load + shift+mask. We store the words as 4 little-endian uint8 each, so the
packed byte row is ``ceil(K / 16) * 4`` bytes long.

The E8M0 group scale (group_size 32) is identical to the MXFP3/MXFP6 paths:
``scale = 2**(byte - 127)``.
"""
import torch

OCP_MX_BLOCK_SIZE = 32

# Codes-per-uint32-word in the p2_uint4 layout (bits [0,32); fills exactly).
CODES_PER_WORD = 16
BYTES_PER_WORD = 4

# fp2_e1m1 is the only 2-bit minifloat element; the dict mirrors fp3/fp6 so the
# scheme/kernel plumbing is uniform. The "variant" carries no extra params here
# (the grid is fixed), but the kernel takes EXP_BITS/EXP_BIAS unused-but-uniform
# for signature symmetry with the fp3 kernel; the decode is codebook-based.
FP2_VARIANTS: dict[str, tuple[int, int]] = {
    "fp2_e1m1": (1, 1),
}
FP2_ELEMENT_MAX: dict[str, float] = {
    "fp2_e1m1": 1.5,
}

_DECODE_TABLES: dict[tuple[str, str], torch.Tensor] = {}


def fp2_decode_table(variant: str, device: torch.device | None = None
                     ) -> torch.Tensor:
    """4-entry fp2 code -> float32 value table for ``variant``.

    The MXFP2_E1M1 no-zero grid, in the sorted order the exporter argmin and
    ``format_registry._e1m1_codebook`` use: ``[-1.5, -1.0, +1.0, +1.5]``.
    """
    if variant not in FP2_VARIANTS:
        raise ValueError(
            f"unknown fp2 variant {variant!r}; expected one of "
            f"{sorted(FP2_VARIANTS)}"
        )
    key = (variant, str(device) if device is not None else "cpu")
    cached = _DECODE_TABLES.get(key)
    if cached is not None:
        return cached
    # No-zero {±1, ±1.5}, sorted ascending == the _e1m1_codebook order.
    table = torch.tensor([-1.5, -1.0, 1.0, 1.5], dtype=torch.float32,
                         device=device)
    _DECODE_TABLES[key] = table
    return table


def pack_fp2_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack 2-bit codes into the p2_uint4 byte layout (16 codes / uint32).

    ``codes`` is an integer tensor with values in [0, 4) whose final dim is the
    K axis. Codes are laid out 16 per little-endian uint32 word (bits
    ``[2j, 2j+2)``); the final word is zero-padded if K is not a multiple of 16.
    Returns uint8 ``[..., ceil(K/16) * 4]`` (each word = 4 little-endian bytes),
    the exact bytes ``mx_formats.pack_p2_uint4`` emits.
    """
    if codes.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError(f"fp2 codes must be an integer tensor, got {codes.dtype}")
    k = int(codes.shape[-1])
    lead = codes.shape[:-1]
    n_words = (k + CODES_PER_WORD - 1) // CODES_PER_WORD
    padded = n_words * CODES_PER_WORD
    c = codes.to(torch.int64).reshape(-1, k) & 0x3
    if padded != k:
        pad = torch.zeros((c.shape[0], padded - k), dtype=torch.int64,
                          device=c.device)
        c = torch.cat((c, pad), dim=1)
    c = c.reshape(c.shape[0], n_words, CODES_PER_WORD)
    shifts = 2 * torch.arange(CODES_PER_WORD, device=c.device, dtype=torch.int64)
    words = (c << shifts).sum(dim=-1)  # [rows, n_words], bits [0,32)
    b0 = words & 0xFF
    b1 = (words >> 8) & 0xFF
    b2 = (words >> 16) & 0xFF
    b3 = (words >> 24) & 0xFF
    out = torch.stack((b0, b1, b2, b3), dim=-1).to(torch.uint8)
    out = out.reshape(c.shape[0], n_words * BYTES_PER_WORD)
    return out.reshape(*lead, n_words * BYTES_PER_WORD)


def unpack_fp2_codes(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of :func:`pack_fp2_codes`: p2_uint4 bytes -> ``k`` uint8 codes."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"fp2 packed tensor must be uint8, got {packed.dtype}")
    n_words = (k + CODES_PER_WORD - 1) // CODES_PER_WORD
    if packed.shape[-1] != n_words * BYTES_PER_WORD:
        raise ValueError(
            f"fp2 packed last dim {packed.shape[-1]} inconsistent with "
            f"k={k} (expected {n_words * BYTES_PER_WORD})"
        )
    lead = packed.shape[:-1]
    p = packed.reshape(-1, n_words, BYTES_PER_WORD).to(torch.int64)
    words = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
    shifts = 2 * torch.arange(CODES_PER_WORD, device=p.device, dtype=torch.int64)
    codes = (words.unsqueeze(-1) >> shifts) & 0x3
    codes = codes.reshape(codes.shape[0], n_words * CODES_PER_WORD)[:, :k]
    return codes.to(torch.uint8).reshape(*lead, k)


_DEQUANT_CHUNK_ROWS = 4096


def dequant_mxfp2(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    variant: str,
    float_dtype: torch.dtype,
    k: int,
    group_size: int = OCP_MX_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize p2_uint4-packed fp2 bytes + uint8 E8M0 group scales.

    ``weight_packed``: uint8 ``[..., ceil(K/16) * 4]``;
    ``weight_scale``: uint8 E8M0 ``[..., K // group_size]``;
    ``k``: the logical reduction dim K (number of fp2 codes per row).
    Returns ``float_dtype`` ``[..., K]``. Table-lookup decode in float32, cast
    once at the end (the PrismaQuant render/export contract).
    """
    if weight_packed.dtype != torch.uint8:
        raise ValueError(
            f"MXFP2 weight_packed must be uint8, got {weight_packed.dtype}"
        )
    if weight_scale.dtype != torch.uint8:
        raise ValueError(
            f"MXFP2 weight_scale must be uint8 E8M0, got {weight_scale.dtype}"
        )
    if variant not in FP2_VARIANTS:
        raise ValueError(
            f"unknown fp2 variant {variant!r}; expected one of "
            f"{sorted(FP2_VARIANTS)}"
        )
    if k % group_size != 0:
        raise ValueError(f"MXFP2 group_size={group_size} does not divide K={k}")
    if weight_scale.shape[-1] != k // group_size:
        raise ValueError(
            f"MXFP2 scale shape {tuple(weight_scale.shape)} inconsistent with "
            f"K={k}, group_size={group_size}"
        )
    lead_shape = weight_packed.shape[:-1]
    packed_2d = weight_packed.reshape(-1, weight_packed.shape[-1])
    scale_2d = weight_scale.reshape(-1, weight_scale.shape[-1])
    rows = packed_2d.shape[0]
    table = fp2_decode_table(variant, device=weight_packed.device)
    out = torch.empty((rows, k), dtype=float_dtype, device=weight_packed.device)
    for start in range(0, rows, _DEQUANT_CHUNK_ROWS):
        end = min(start + _DEQUANT_CHUNK_ROWS, rows)
        codes = unpack_fp2_codes(packed_2d[start:end], k).to(torch.long)
        vals = table[codes]
        scale = torch.exp2(scale_2d[start:end].to(torch.float32) - 127.0)
        out[start:end] = (
            vals * scale.repeat_interleave(group_size, dim=-1)
        ).to(float_dtype)
    return out.reshape(*lead_shape, k)


def dequant_mxfp2_inreg(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    variant: str,
    float_dtype: torch.dtype,
    k: int,
    group_size: int = OCP_MX_BLOCK_SIZE,
) -> torch.Tensor:
    """Pure-torch twin of the Tier-2 Triton kernel's in-register B decode.

    Implements EXACTLY the per-element index math + branchless e1m1 decode the
    GPU kernel runs: code ``k`` lives in word ``k // 16`` at bit
    ``2 * (k % 16)``, decoded as ``sign * (1 + 0.5*is_outer) * 2**(scale-127)``
    with ``sign = (code>>1)?+1:-1`` and ``is_outer = (code==0)|(code==3)``.
    Pins the kernel decode against :func:`dequant_mxfp2` on CPU; GPU
    kernel-vs-reference parity is exercised by the gpu_test.
    """
    if weight_packed.dtype != torch.uint8:
        raise ValueError(
            f"MXFP2 weight_packed must be uint8, got {weight_packed.dtype}"
        )
    if variant not in FP2_VARIANTS:
        raise ValueError(f"unknown fp2 variant {variant!r}")
    if k % group_size != 0:
        raise ValueError(f"MXFP2 group_size={group_size} does not divide K={k}")
    n_words = (k + CODES_PER_WORD - 1) // CODES_PER_WORD

    lead = weight_packed.shape[:-1]
    p = weight_packed.reshape(-1, n_words, BYTES_PER_WORD).to(torch.int32)
    words = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
    kk = torch.arange(k, device=weight_packed.device)
    word_idx = kk // CODES_PER_WORD
    bit_shift = (kk % CODES_PER_WORD) * 2
    code = (words[..., word_idx] >> bit_shift) & 0x3

    scale_exp = weight_scale.reshape(-1, weight_scale.shape[-1]).to(
        torch.int32).repeat_interleave(group_size, dim=-1)
    sign = torch.where((code >> 1) == 1, 1.0, -1.0)
    is_outer = ((code == 0) | (code == 3)).to(torch.float32)
    mag = 1.0 + 0.5 * is_outer
    out = sign * mag * torch.exp2((scale_exp - 127).to(torch.float32))
    return out.reshape(*lead, k).to(float_dtype)
