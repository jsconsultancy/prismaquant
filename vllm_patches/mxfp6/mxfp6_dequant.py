# SPDX-License-Identifier: Apache-2.0
# [mxfp6-patch] PrismaQuant spark-improvements MXFP6 Tier-1 bridge.
"""Pure-torch MXFP6 (fp6_e3m2 / fp6_e2m3) unpack + dequant.

Self-contained on purpose: vLLM's own ``mxfp6_utils`` delegates to
``amd-quark``, whose import chain is broken under torch 2.11 (it requires
the removed ``torch.ao.quantization.pt2e``) and JIT-compiles extensions at
import. This module reimplements exactly the same math:

- 6-bit codes are ``s | e | m`` IEEE-style minifloats with bias
  ``2**(e_bits-1) - 1`` and subnormals at ``e == 0`` (quark ``Pack_fp6``
  bit semantics — no inf/nan codes).
- Packed layout is quark ``Pack_fp6``: each quadruple ``[v0, v1, v2, v3]``
  forms the 24-bit word ``(v3<<18)|(v2<<12)|(v1<<6)|v0`` stored little-endian
  as 3 bytes.
- Group scales are uint8 E8M0: ``scale = 2**(byte - 127)``, group size 32.

Byte-level parity with quark 0.11.2's verbatim ``Pack_fp6`` and with the
PrismaQuant exporter is pinned by the fork's test suite
(tests/test_vllm_patches_mxfp6.py and the quark golden vectors in
tests/test_prismaquant_export_native_compressed.py).
"""
import torch

OCP_MX_BLOCK_SIZE = 32

FP6_VARIANTS: dict[str, tuple[int, int]] = {
    "fp6_e3m2": (3, 2),
    "fp6_e2m3": (2, 3),
}

_DECODE_TABLES: dict[tuple[str, str], torch.Tensor] = {}


def fp6_decode_table(variant: str, device: torch.device | None = None
                     ) -> torch.Tensor:
    """64-entry fp6 code -> float32 value table for ``variant``."""
    if variant not in FP6_VARIANTS:
        raise ValueError(
            f"unknown fp6 variant {variant!r}; expected one of "
            f"{sorted(FP6_VARIANTS)}"
        )
    key = (variant, str(device) if device is not None else "cpu")
    cached = _DECODE_TABLES.get(key)
    if cached is not None:
        return cached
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
    table = torch.tensor(vals, dtype=torch.float32, device=device)
    _DECODE_TABLES[key] = table
    return table


def unpack_fp6_codes(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of quark ``Pack_fp6.pack``: 3 bytes -> 4 fp6 codes (uint8)."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"fp6 packed tensor must be uint8, got {packed.dtype}")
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
    codes = torch.stack((v0, v1, v2, v3), dim=-1)
    return codes.reshape(*packed.shape[:-1], packed.shape[-1] // 3 * 4)


def repack_fp6_to_codes(packed: torch.Tensor) -> torch.Tensor:
    """quark ``Pack_fp6`` 3-byte triples -> one uint8 per 6-bit code.

    The Tier-2 "codes8" fast-load path trades the exact 6.25-bpp packing for
    one byte per code (8.25 bpp resident incl. scales): the kernel then reads
    the B operand with a single coalesced ``uint8`` load per code — like
    vLLM's int8-w8a16 MoE kernel — instead of the redundant two-byte gather
    the 3-byte format forces. The fp6 *value* is unchanged (low 6 bits hold
    the same code); only the in-GPU-memory container widens. On-disk
    artifacts and the Tier-1/Tier-3 packed path are untouched.
    """
    return unpack_fp6_codes(packed).to(torch.uint8)


def _decode_fp6_int32(codes: torch.Tensor, variant: str) -> torch.Tensor:
    """Bit-shift decode of int32 fp6 codes to float32 (quark semantics).

    Shifts exponent+mantissa into an fp32 word (subnormals at e == 0 map
    onto fp32 subnormals), places the sign at bit 31, then rescales by
    ``2**(127 - bias)`` — verbatim amd-quark ``Pack_fp6.unpack`` math.
    Pure int32/float32: no int64 tensors, no gather table.
    """
    e_bits, m_bits = FP6_VARIANTS[variant]
    bias = (1 << (e_bits - 1)) - 1
    word = ((codes & 0x1F) << (23 - m_bits)) | ((codes & 0x20) << 26)
    return word.view(torch.float32) * (2.0 ** (127 - bias))


# Rows per dequant chunk: bounds the float32/int32 transient working set to
# ~chunk * K * 8 bytes regardless of tensor size (an [E, M, K] expert stack
# is processed expert-rows at a time, not materialized whole in int64 as the
# earlier table-gather implementation did).
_DEQUANT_CHUNK_ROWS = 4096


def dequant_mxfp6(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    variant: str,
    float_dtype: torch.dtype,
    group_size: int = OCP_MX_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize quark-packed fp6 bytes + uint8 E8M0 group scales.

    ``weight_packed``: uint8 ``[..., K * 3 // 4]``;
    ``weight_scale``: uint8 ``[..., K // group_size]``.
    Returns ``float_dtype`` ``[..., K]``. Dequant runs in float32 and is
    cast once at the end, matching the PrismaQuant render/export contract.
    Processed in bounded row chunks to keep load-time transients small on
    multi-GB expert stacks.
    """
    if weight_packed.dtype != torch.uint8:
        raise ValueError(
            f"MXFP6 weight_packed must be uint8, got {weight_packed.dtype}"
        )
    if weight_scale.dtype != torch.uint8:
        raise ValueError(
            f"MXFP6 weight_scale must be uint8 E8M0, got {weight_scale.dtype}"
        )
    if variant not in FP6_VARIANTS:
        raise ValueError(
            f"unknown fp6 variant {variant!r}; expected one of "
            f"{sorted(FP6_VARIANTS)}"
        )
    cols = weight_packed.shape[-1] * 4 // 3
    if cols % group_size != 0:
        raise ValueError(f"MXFP6 group_size={group_size} does not divide K={cols}")
    if weight_scale.shape[-1] != cols // group_size:
        raise ValueError(
            f"MXFP6 scale shape {tuple(weight_scale.shape)} inconsistent with "
            f"K={cols}, group_size={group_size}"
        )
    lead_shape = weight_packed.shape[:-1]
    packed_2d = weight_packed.reshape(-1, weight_packed.shape[-1])
    scale_2d = weight_scale.reshape(-1, weight_scale.shape[-1])
    rows = packed_2d.shape[0]
    out = torch.empty(
        (rows, cols), dtype=float_dtype, device=weight_packed.device
    )
    for start in range(0, rows, _DEQUANT_CHUNK_ROWS):
        end = min(start + _DEQUANT_CHUNK_ROWS, rows)
        trips = packed_2d[start:end].reshape(end - start, -1, 3).to(torch.int32)
        b_low, b_mid, b_high = trips[..., 0], trips[..., 1], trips[..., 2]
        codes = torch.stack(
            (
                b_low & 0x3F,
                ((b_mid & 0x0F) << 2) | (b_low >> 6),
                ((b_high & 0x03) << 4) | (b_mid >> 4),
                b_high >> 2,
            ),
            dim=-1,
        ).reshape(end - start, cols)
        vals = _decode_fp6_int32(codes, variant)
        # exp2 of integer exponents in [-127, 128] is exact in float32.
        scale = torch.exp2(scale_2d[start:end].to(torch.float32) - 127.0)
        out[start:end] = (
            vals * scale.repeat_interleave(group_size, dim=-1)
        ).to(float_dtype)
    return out.reshape(*lead_shape, cols)


def dequant_mxfp6_bytegather(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    variant: str,
    float_dtype: torch.dtype,
    group_size: int = OCP_MX_BLOCK_SIZE,
) -> torch.Tensor:
    """Pure-torch twin of the Tier-2 Triton kernel's B-operand decode.

    Implements EXACTLY the per-element index math and fused-exponent decode
    that ``mxfp6_fused_moe_triton.fused_moe_kernel_mxfp6`` runs on the GPU:
    code ``k`` is gathered from bytes ``(3k)//4`` and
    ``min((3k)//4 + 1, 3*(k//4) + 2)`` of its row, shifted by ``(6k) % 8``,
    and decoded as ``sign * mant * 2**(max(e,1) - bias - m_bits +
    scale_byte - 127)`` (one exact power-of-two scaling; all intermediates
    normal fp32). The suite pins this against :func:`dequant_mxfp6` so the
    kernel formulas are covered by CPU tests; GPU kernel-vs-reference parity
    is exercised in the derived image.

    Test/reference helper — serving uses the Triton kernel itself.
    """
    if weight_packed.dtype != torch.uint8:
        raise ValueError(
            f"MXFP6 weight_packed must be uint8, got {weight_packed.dtype}"
        )
    if weight_scale.dtype != torch.uint8:
        raise ValueError(
            f"MXFP6 weight_scale must be uint8 E8M0, got {weight_scale.dtype}"
        )
    if variant not in FP6_VARIANTS:
        raise ValueError(
            f"unknown fp6 variant {variant!r}; expected one of "
            f"{sorted(FP6_VARIANTS)}"
        )
    cols = weight_packed.shape[-1] * 4 // 3
    if cols % group_size != 0:
        raise ValueError(f"MXFP6 group_size={group_size} does not divide K={cols}")
    if weight_scale.shape[-1] != cols // group_size:
        raise ValueError(
            f"MXFP6 scale shape {tuple(weight_scale.shape)} inconsistent with "
            f"K={cols}, group_size={group_size}"
        )
    e_bits, m_bits = FP6_VARIANTS[variant]
    bias = (1 << (e_bits - 1)) - 1
    k = torch.arange(cols, device=weight_packed.device)
    byte_lo = (k * 3) // 4
    byte_hi = torch.minimum(byte_lo + 1, (k // 4) * 3 + 2)
    code_shift = (k * 6) % 8

    lo = weight_packed[..., byte_lo].to(torch.int32)
    hi = weight_packed[..., byte_hi].to(torch.int32)
    code = ((lo | (hi << 8)) >> code_shift) & 0x3F

    scale_exp = weight_scale.to(torch.int32).repeat_interleave(group_size, dim=-1)
    exp_field = (code >> m_bits) & ((1 << (5 - m_bits)) - 1)
    mant = code & ((1 << m_bits) - 1)
    mant = torch.where(exp_field == 0, mant, mant | (1 << m_bits))
    mant = torch.where((code >> 5) == 1, -mant, mant)
    pow2 = exp_field.clamp_min(1) - (bias + m_bits) + scale_exp - 127
    return (mant.to(torch.float32) * torch.exp2(pow2.to(torch.float32))).to(
        float_dtype
    )


# ---------------------------------------------------------------------------
# p6_uint4 — the COALESCED Tier-2 layout (docs/gb10-lowbit-sparse-optimization
# .md §2). 5 fp6 codes per little-endian uint32 word, bits ``[6j, 6j+6)`` for
# j = 0..4, top 2 bits zero padding. Codes NEVER straddle a 32-bit boundary,
# so the served kernel reads flat coalesced uint32 words and unpacks each with
# ``(word >> (6*j)) & 0x3F`` — the exact pattern (one element-width up) that
# let MXFP3's p3_uint4 stream at ~86% of peak DRAM bandwidth.
#
# This FIXES the gap that forced the quark 4-into-3-byte layout onto the 8-bpp
# ``codes8`` fallback to read coalesced (which defeats the size win, 8 bpp ==
# FP8): p6_uint4 is 6.4 bpp AND coalesced. The export authority for these
# bytes is ``prismaquant.mx_formats.pack_fp6_uint4`` / ``unpack_fp6_uint4``;
# this is the served twin. The quark ``Pack_fp6`` byte-gather path above stays
# as the Tier-1 quality-validation / documented fallback layout.
# ---------------------------------------------------------------------------
# Codes-per-uint32-word in the p6_uint4 layout (bits [0,30); top 2 bits pad).
P6_CODES_PER_WORD = 5
P6_BYTES_PER_WORD = 4


def unpack_fp6_p6uint4_codes(packed: torch.Tensor, k: int) -> torch.Tensor:
    """p6_uint4 bytes -> ``k`` uint8 fp6 codes (inverse of pack_fp6_uint4).

    ``packed`` is uint8 ``[..., ceil(k/5) * 4]``; ``k`` is the logical code
    count (the pad codes in the final word are dropped). Mirrors
    ``mxfp3_dequant.unpack_fp3_codes`` one width up.
    """
    if packed.dtype != torch.uint8:
        raise ValueError(f"fp6 packed tensor must be uint8, got {packed.dtype}")
    n_words = (k + P6_CODES_PER_WORD - 1) // P6_CODES_PER_WORD
    if packed.shape[-1] != n_words * P6_BYTES_PER_WORD:
        raise ValueError(
            f"fp6 p6_uint4 packed last dim {packed.shape[-1]} inconsistent "
            f"with k={k} (expected {n_words * P6_BYTES_PER_WORD})"
        )
    lead = packed.shape[:-1]
    p = packed.reshape(-1, n_words, P6_BYTES_PER_WORD).to(torch.int64)
    words = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
    shifts = 6 * torch.arange(
        P6_CODES_PER_WORD, device=p.device, dtype=torch.int64
    )
    codes = (words.unsqueeze(-1) >> shifts) & 0x3F
    codes = codes.reshape(codes.shape[0], n_words * P6_CODES_PER_WORD)[:, :k]
    return codes.to(torch.uint8).reshape(*lead, k)


def dequant_mxfp6_p6uint4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    variant: str,
    float_dtype: torch.dtype,
    k: int,
    group_size: int = OCP_MX_BLOCK_SIZE,
) -> torch.Tensor:
    """Coalesced twin of the p6_uint4 Tier-2 Triton kernel's B decode.

    Implements EXACTLY the per-element index math + fused-exponent decode the
    GPU kernel runs on the p6_uint4 layout: code ``k`` lives in word
    ``k // 5`` at bit ``6 * (k % 5)``, unpacked via ``(word >> shift) & 0x3F``,
    then decoded as the fp6 minifloat (quark semantics: subnormals at
    ``e == 0``, no inf/nan) fused with the E8M0 group scale into one exact
    power-of-two scaling — identical math to :func:`dequant_mxfp6_bytegather`,
    only the unpack (coalesced uint32 word vs straddling two-byte gather)
    differs. The CPU suite pins this against :func:`dequant_mxfp6` so the
    served bytes reconstruct the exporter's values bit-exactly; GPU
    kernel-vs-reference parity is exercised in the derived image.

    ``weight_packed``: uint8 ``[..., ceil(K/5) * 4]`` (p6_uint4);
    ``weight_scale``: uint8 E8M0 ``[..., K // group_size]``;
    ``k``: the logical reduction dim K (number of fp6 codes per row).
    Returns ``float_dtype`` ``[..., K]``.

    Test/reference helper — serving uses the Triton kernel itself.
    """
    if weight_packed.dtype != torch.uint8:
        raise ValueError(
            f"MXFP6 weight_packed must be uint8, got {weight_packed.dtype}"
        )
    if weight_scale.dtype != torch.uint8:
        raise ValueError(
            f"MXFP6 weight_scale must be uint8 E8M0, got {weight_scale.dtype}"
        )
    if variant not in FP6_VARIANTS:
        raise ValueError(
            f"unknown fp6 variant {variant!r}; expected one of "
            f"{sorted(FP6_VARIANTS)}"
        )
    if k % group_size != 0:
        raise ValueError(f"MXFP6 group_size={group_size} does not divide K={k}")
    if weight_scale.shape[-1] != k // group_size:
        raise ValueError(
            f"MXFP6 scale shape {tuple(weight_scale.shape)} inconsistent with "
            f"K={k}, group_size={group_size}"
        )
    e_bits, m_bits = FP6_VARIANTS[variant]
    bias = (1 << (e_bits - 1)) - 1
    n_words = (k + P6_CODES_PER_WORD - 1) // P6_CODES_PER_WORD
    if weight_packed.shape[-1] != n_words * P6_BYTES_PER_WORD:
        raise ValueError(
            f"MXFP6 p6_uint4 packed last dim {weight_packed.shape[-1]} "
            f"inconsistent with K={k} (expected {n_words * P6_BYTES_PER_WORD})"
        )

    lead = weight_packed.shape[:-1]
    p = weight_packed.reshape(-1, n_words, P6_BYTES_PER_WORD).to(torch.int32)
    words = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
    kk = torch.arange(k, device=weight_packed.device)
    word_idx = kk // P6_CODES_PER_WORD
    bit_shift = (kk % P6_CODES_PER_WORD) * 6
    code = (words[..., word_idx] >> bit_shift) & 0x3F

    # Flatten the scale's leading dims to match the flattened `code` above so a
    # 3D [E, N, K//gs] expert-stack scale broadcasts correctly (mirrors the quark
    # dequant_mxfp6 path). Without this, code is [E*N, K] but scale stays
    # [E, N, K] -> shape mismatch on the pow2 add.
    scale_2d = weight_scale.reshape(-1, weight_scale.shape[-1])
    scale_exp = scale_2d.to(torch.int32).repeat_interleave(group_size, dim=-1)
    exp_field = (code >> m_bits) & ((1 << (5 - m_bits)) - 1)
    mant = code & ((1 << m_bits) - 1)
    mant = torch.where(exp_field == 0, mant, mant | (1 << m_bits))
    mant = torch.where((code >> 5) == 1, -mant, mant)
    pow2 = exp_field.clamp_min(1) - (bias + m_bits) + scale_exp - 127
    out = mant.to(torch.float32) * torch.exp2(pow2.to(torch.float32))
    return out.reshape(*lead, k).to(float_dtype)
