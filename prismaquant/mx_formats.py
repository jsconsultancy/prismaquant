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
