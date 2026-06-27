# SPDX-License-Identifier: Apache-2.0
# [mxfp3-patch] PrismaQuant spark-improvements MXFP3 Tier-2 packed-3-bit serving.
"""Pure-torch MXFP3 (fp3_e2m0) unpack + dequant + the p3_uint4 packer.

3-bit MX-style weight format for the GB10 (Blackwell sm_121a). On GB10 LLM
decode is DRAM-bandwidth-bound, so a 3-bit weight (fewer bytes than NVFP4's
4-bit) decodes faster IF the packed codes can be streamed coalesced. The
validated micro-bench ``spike_packed3_bandwidth.py`` proved the ``p3_uint4``
layout reads at ~86% of peak bandwidth (~1.35x NVFP4 weights/sec), beating
the sub-byte coalescing wall that forced MXFP6 onto its 8-bpp ``codes8``
fallback. This module is the serving-side analog of ``mxfp6_dequant.py``.

Element format — fp3_e2m0 (1 sign + 2 exp + 0 mantissa)
=======================================================
At 3-bit with an MX power-of-two (E8M0) group scale, a minifloat element
BEATS a uniform integer. The E8M0 scale snaps to a power of two, so the
group max-abs lands anywhere in ``[2^k, 2^(k+1))`` and the normalized
values span a full octave. A uniform INT3 grid ``{0,±1,±2,±3}`` wastes
most of its levels in that octave; the exponential fp3 grid composes
multiplicatively with the E8M0 scale (same reason MXFP4 e2m1 beats INT4).

fp3_e2m0 codes (bias ``2**(e_bits-1) - 1 == 1``, no mantissa, subnormal
``e==0`` is exactly 0, no inf/nan — same minifloat semantics as the fp6
tables in ``prismaquant.mx_formats``)::

    code 000 -> +0    code 100 -> -0
    code 001 -> +1    code 101 -> -1
    code 010 -> +2    code 110 -> -2
    code 011 -> +4    code 111 -> -4

element_max = 4.0.

Packed layout — p3_uint4 (matches ``spike_packed3_bandwidth.py::_p3_uint4``)
===========================================================================
The buffer is a stream of little-endian uint32 words. Each word holds 10
codes in bits ``[3j, 3j+3)`` for ``j = 0..9``; the top 2 bits (30, 31) are
zero padding. Codes NEVER straddle a 32-bit boundary, so the kernel unpacks
each word with a flat ``(w >> (3*j)) & 0x7`` and the 128-bit (uint4) load in
the spike is a pure widening of four such words. We store the words as 4
little-endian uint8 each, so along K the packed byte row is
``ceil(K / 10) * 4`` bytes long.

The E8M0 group scale (group_size 32) is identical to the MXFP6 path:
``scale = 2**(byte - 127)``.
"""
import torch

OCP_MX_BLOCK_SIZE = 32

# Codes-per-uint32-word in the p3_uint4 layout (bits [0,30); top 2 bits pad).
CODES_PER_WORD = 10
BYTES_PER_WORD = 4

FP3_VARIANTS: dict[str, tuple[int, int]] = {
    # name -> (e_bits, m_bits). Only e2m0 is the serving element; the dict
    # mirrors mxfp6's FP6_VARIANTS so the scheme/kernel plumbing is uniform.
    "fp3_e2m0": (2, 0),
}
FP3_ELEMENT_MAX: dict[str, float] = {
    "fp3_e2m0": 4.0,
}

_DECODE_TABLES: dict[tuple[str, str], torch.Tensor] = {}


def fp3_decode_table(variant: str, device: torch.device | None = None
                     ) -> torch.Tensor:
    """8-entry fp3 code -> float32 value table for ``variant``.

    Minifloat semantics identical to ``mxfp6_dequant.fp6_decode_table``:
    ``s | e | m`` with bias ``2**(e_bits-1) - 1`` and subnormals at
    ``e == 0`` (here mantissa-free, so ``e == 0`` is exactly 0).
    """
    if variant not in FP3_VARIANTS:
        raise ValueError(
            f"unknown fp3 variant {variant!r}; expected one of "
            f"{sorted(FP3_VARIANTS)}"
        )
    key = (variant, str(device) if device is not None else "cpu")
    cached = _DECODE_TABLES.get(key)
    if cached is not None:
        return cached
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
    table = torch.tensor(vals, dtype=torch.float32, device=device)
    _DECODE_TABLES[key] = table
    return table


def pack_fp3_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack 3-bit codes into the p3_uint4 byte layout (10 codes / uint32).

    ``codes`` is an integer tensor with values in [0, 8) whose final dim is
    the K axis. Codes are laid out 10 per little-endian uint32 word
    (bits ``[3j, 3j+3)``, top 2 bits zero); the final word is zero-padded
    if K is not a multiple of 10. Returns uint8 ``[..., ceil(K/10) * 4]``
    (each word = 4 little-endian bytes), the exact bytes the spike's
    ``_p3_uint4`` kernel streams.
    """
    if codes.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError(f"fp3 codes must be an integer tensor, got {codes.dtype}")
    k = int(codes.shape[-1])
    lead = codes.shape[:-1]
    n_words = (k + CODES_PER_WORD - 1) // CODES_PER_WORD
    padded = n_words * CODES_PER_WORD
    c = codes.to(torch.int64).reshape(-1, k) & 0x7
    if padded != k:
        pad = torch.zeros((c.shape[0], padded - k), dtype=torch.int64,
                          device=c.device)
        c = torch.cat((c, pad), dim=1)
    c = c.reshape(c.shape[0], n_words, CODES_PER_WORD)
    shifts = (3 * torch.arange(CODES_PER_WORD, device=c.device, dtype=torch.int64))
    words = (c << shifts).sum(dim=-1)  # [rows, n_words], bits [0,30)
    # Little-endian 4 bytes per word.
    b0 = (words & 0xFF)
    b1 = (words >> 8) & 0xFF
    b2 = (words >> 16) & 0xFF
    b3 = (words >> 24) & 0xFF  # always the 2 pad bits -> 0 for valid codes
    out = torch.stack((b0, b1, b2, b3), dim=-1).to(torch.uint8)
    out = out.reshape(c.shape[0], n_words * BYTES_PER_WORD)
    return out.reshape(*lead, n_words * BYTES_PER_WORD)


def unpack_fp3_codes(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of :func:`pack_fp3_codes`: p3_uint4 bytes -> ``k`` uint8 codes.

    ``packed`` is uint8 ``[..., ceil(k/10) * 4]``; ``k`` is the logical code
    count (the pad codes in the final word are dropped). Returns uint8
    ``[..., k]``.
    """
    if packed.dtype != torch.uint8:
        raise ValueError(f"fp3 packed tensor must be uint8, got {packed.dtype}")
    n_words = (k + CODES_PER_WORD - 1) // CODES_PER_WORD
    if packed.shape[-1] != n_words * BYTES_PER_WORD:
        raise ValueError(
            f"fp3 packed last dim {packed.shape[-1]} inconsistent with "
            f"k={k} (expected {n_words * BYTES_PER_WORD})"
        )
    lead = packed.shape[:-1]
    p = packed.reshape(-1, n_words, BYTES_PER_WORD).to(torch.int64)
    words = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
    shifts = (3 * torch.arange(CODES_PER_WORD, device=p.device, dtype=torch.int64))
    codes = (words.unsqueeze(-1) >> shifts) & 0x7  # [rows, n_words, 10]
    codes = codes.reshape(codes.shape[0], n_words * CODES_PER_WORD)[:, :k]
    return codes.to(torch.uint8).reshape(*lead, k)


# Rows per dequant chunk: bounds the float32/int64 transient working set on
# multi-GB expert stacks, mirroring mxfp6_dequant's chunking.
_DEQUANT_CHUNK_ROWS = 4096


def dequant_mxfp3(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    variant: str,
    float_dtype: torch.dtype,
    k: int,
    group_size: int = OCP_MX_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize p3_uint4-packed fp3 bytes + uint8 E8M0 group scales.

    ``weight_packed``: uint8 ``[..., ceil(K/10) * 4]``;
    ``weight_scale``: uint8 E8M0 ``[..., K // group_size]``;
    ``k``: the logical reduction dim K (number of fp3 codes per row).
    Returns ``float_dtype`` ``[..., K]``. Dequant runs in float32 and is
    cast once at the end, matching the PrismaQuant render/export contract.
    """
    if weight_packed.dtype != torch.uint8:
        raise ValueError(
            f"MXFP3 weight_packed must be uint8, got {weight_packed.dtype}"
        )
    if weight_scale.dtype != torch.uint8:
        raise ValueError(
            f"MXFP3 weight_scale must be uint8 E8M0, got {weight_scale.dtype}"
        )
    if variant not in FP3_VARIANTS:
        raise ValueError(
            f"unknown fp3 variant {variant!r}; expected one of "
            f"{sorted(FP3_VARIANTS)}"
        )
    if k % group_size != 0:
        raise ValueError(f"MXFP3 group_size={group_size} does not divide K={k}")
    if weight_scale.shape[-1] != k // group_size:
        raise ValueError(
            f"MXFP3 scale shape {tuple(weight_scale.shape)} inconsistent with "
            f"K={k}, group_size={group_size}"
        )
    lead_shape = weight_packed.shape[:-1]
    packed_2d = weight_packed.reshape(-1, weight_packed.shape[-1])
    scale_2d = weight_scale.reshape(-1, weight_scale.shape[-1])
    rows = packed_2d.shape[0]
    table = fp3_decode_table(variant, device=weight_packed.device)
    out = torch.empty((rows, k), dtype=float_dtype, device=weight_packed.device)
    for start in range(0, rows, _DEQUANT_CHUNK_ROWS):
        end = min(start + _DEQUANT_CHUNK_ROWS, rows)
        codes = unpack_fp3_codes(packed_2d[start:end], k).to(torch.long)
        vals = table[codes]
        # exp2 of integer exponents in [-127, 128] is exact in float32.
        scale = torch.exp2(scale_2d[start:end].to(torch.float32) - 127.0)
        out[start:end] = (
            vals * scale.repeat_interleave(group_size, dim=-1)
        ).to(float_dtype)
    return out.reshape(*lead_shape, k)


def dequant_mxfp3_inreg(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    variant: str,
    float_dtype: torch.dtype,
    k: int,
    group_size: int = OCP_MX_BLOCK_SIZE,
) -> torch.Tensor:
    """Pure-torch twin of the Tier-2 Triton kernel's in-register B decode.

    Implements EXACTLY the per-element index math + fused-exponent decode the
    GPU kernel runs: code ``k`` lives in word ``k // 10`` at bit
    ``3 * (k % 10)``, decoded as fp3_e2m0
    (``sign * 2**(e - bias) * 2**(scale_byte - 127)`` with ``e == 0 -> 0``)
    in one exact power-of-two scaling. The CPU suite pins this against
    :func:`dequant_mxfp3`; GPU kernel-vs-reference parity is exercised in the
    derived image. Test/reference helper — serving uses the Triton kernel.
    """
    if weight_packed.dtype != torch.uint8:
        raise ValueError(
            f"MXFP3 weight_packed must be uint8, got {weight_packed.dtype}"
        )
    if weight_scale.dtype != torch.uint8:
        raise ValueError(
            f"MXFP3 weight_scale must be uint8 E8M0, got {weight_scale.dtype}"
        )
    if variant not in FP3_VARIANTS:
        raise ValueError(
            f"unknown fp3 variant {variant!r}; expected one of "
            f"{sorted(FP3_VARIANTS)}"
        )
    if k % group_size != 0:
        raise ValueError(f"MXFP3 group_size={group_size} does not divide K={k}")
    e_bits, m_bits = FP3_VARIANTS[variant]
    bias = (1 << (e_bits - 1)) - 1
    n_words = (k + CODES_PER_WORD - 1) // CODES_PER_WORD

    lead = weight_packed.shape[:-1]
    p = weight_packed.reshape(-1, n_words, BYTES_PER_WORD).to(torch.int32)
    words = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
    kk = torch.arange(k, device=weight_packed.device)
    word_idx = kk // CODES_PER_WORD
    bit_shift = (kk % CODES_PER_WORD) * 3
    code = (words[..., word_idx] >> bit_shift) & 0x7

    scale_exp = weight_scale.to(torch.int32).repeat_interleave(group_size, dim=-1)
    sign = torch.where((code >> (e_bits + m_bits)) == 1, -1.0, 1.0)
    exp_field = (code >> m_bits) & ((1 << e_bits) - 1)
    # e == 0 -> exactly 0 (mantissa-free subnormal); else 2**(e - bias).
    pow2 = (exp_field - bias + scale_exp - 127).to(torch.float32)
    mag = torch.where(
        exp_field == 0,
        torch.zeros_like(sign),
        sign * torch.exp2(pow2),
    )
    return mag.reshape(*lead, k).to(float_dtype)
