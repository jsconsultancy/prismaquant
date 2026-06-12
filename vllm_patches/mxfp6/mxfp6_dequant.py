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
    """
    if weight_scale.dtype != torch.uint8:
        raise ValueError(
            f"MXFP6 weight_scale must be uint8 E8M0, got {weight_scale.dtype}"
        )
    cols = weight_packed.shape[-1] * 4 // 3
    if cols % group_size != 0:
        raise ValueError(f"MXFP6 group_size={group_size} does not divide K={cols}")
    if weight_scale.shape[-1] != cols // group_size:
        raise ValueError(
            f"MXFP6 scale shape {tuple(weight_scale.shape)} inconsistent with "
            f"K={cols}, group_size={group_size}"
        )
    codes = unpack_fp6_codes(weight_packed).to(torch.long)
    table = fp6_decode_table(variant, device=weight_packed.device)
    vals = table[codes]
    # exp2 of integer exponents in [-127, 128] is exact in float32.
    scale = torch.exp2(weight_scale.to(torch.float32) - 127.0)
    out = vals * scale.repeat_interleave(group_size, dim=-1)
    return out.to(float_dtype)
