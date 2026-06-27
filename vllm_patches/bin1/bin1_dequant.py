# SPDX-License-Identifier: Apache-2.0
# [bin1-patch] PrismaQuant spark-improvements BIN1 (1-bit) Tier-2 serving.
"""Pure-torch BIN1 (1-bit, BitNet-b1 style) unpack + dequant + the 8/byte packer.

1-bit MX-style weight format for the GB10 (Blackwell sm_121a), the lowest-bit
serving path. The serving analog of ``mxfp3_dequant.py`` for the binary element.
On GB10 LLM decode is DRAM-bandwidth-bound, so a 1-bit weight reads the fewest
bytes of any format; the 8-codes/byte packing is trivially coalesced (plain
contiguous byte stream).

Element format — bin1 (BitNet-b1 sign bit)
==========================================
Two codes {0, 1} encoding sign; the magnitude IS the per-group scale (the
L2-optimal single scalar for a fixed sign pattern is the group mean|w|, see
``format_registry._rtn_binary``). Decode convention (``mx_formats.pack_bin1``)::

    value = (2 * bit - 1) * group_scale          # bit 0 -> -scale, bit 1 -> +scale

UNLIKE the MXFP{2,3,6} paths, the per-group scale here is a CONTINUOUS fp16
value (= group mean|w|), NOT an E8M0 power-of-two byte (BIN1_W1A16_g32:
scale_dtype_name="fp16"). So the decode is a plain multiply, no exp2. The rare
exact-zero weight reconstructs to ``-scale`` (bit 0) — matching what a sign-bit
packer stores for code 0; ``_rtn_binary`` uses ``sign(w)`` which is 0 at 0, a
negligible-frequency mismatch the reference accepts.

Packed layout — bin1 (matches ``mx_formats.pack_bin1``)
======================================================
8 codes per byte, LSB-first within the byte: code j of byte b occupies bit
``j`` of that byte (flattened K index ``b*8 + j``). The final byte is
zero-padded if K is not a multiple of 8. The packed byte row is ``ceil(K/8)``
bytes long. The kernel reads contiguous bytes and unpacks code ``k`` from byte
``k // 8`` at bit ``k % 8`` via ``(byte >> (k%8)) & 1``.

effective_bits = 1 + 16/32 = 1.5 bpp (1 weight + fp16 group-32 scale).
"""
import torch

OCP_MX_BLOCK_SIZE = 32

# 1-bit codec: 8 codes per byte, LSB-first.
CODES_PER_BYTE = 8

# Single "variant" for signature/plumbing uniformity with the fp{2,3,6} paths.
BIN1_VARIANTS = ("bin1",)


def pack_bin1(codes: torch.Tensor) -> torch.Tensor:
    """Pack 1-bit codes (values in {0, 1}) 8-per-byte, LSB-first.

    Code j of output byte b occupies bit ``j`` of that byte (``b*8 + j`` over
    the flattened K axis); the final byte is zero-padded if K is not a multiple
    of 8. Returns uint8 ``[..., ceil(K/8)]`` — the exact bytes
    ``mx_formats.pack_bin1`` emits.
    """
    if codes.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError(f"bin1 codes must be an integer tensor, got {codes.dtype}")
    k = int(codes.shape[-1])
    lead = codes.shape[:-1]
    n_bytes = (k + CODES_PER_BYTE - 1) // CODES_PER_BYTE
    padded = n_bytes * CODES_PER_BYTE
    c = codes.to(torch.int64).reshape(-1, k) & 0x1
    if padded != k:
        pad = torch.zeros((c.shape[0], padded - k), dtype=torch.int64,
                          device=c.device)
        c = torch.cat((c, pad), dim=1)
    c = c.reshape(c.shape[0], n_bytes, CODES_PER_BYTE)
    shifts = torch.arange(CODES_PER_BYTE, device=c.device, dtype=torch.int64)
    out = (c << shifts).sum(dim=-1) & 0xFF
    out = out.to(torch.uint8).reshape(c.shape[0], n_bytes)
    return out.reshape(*lead, n_bytes)


def unpack_bin1(packed: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of :func:`pack_bin1`: bin1 bytes -> ``k`` uint8 codes in {0, 1}.

    Returns the raw bits; apply the ``(2*code - 1) * scale`` convention at
    decode time.
    """
    if packed.dtype != torch.uint8:
        raise ValueError(f"bin1 packed tensor must be uint8, got {packed.dtype}")
    n_bytes = (k + CODES_PER_BYTE - 1) // CODES_PER_BYTE
    if packed.shape[-1] != n_bytes:
        raise ValueError(
            f"bin1 packed last dim {packed.shape[-1]} inconsistent with "
            f"k={k} (expected {n_bytes})"
        )
    lead = packed.shape[:-1]
    p = packed.reshape(-1, n_bytes).to(torch.int64)
    shifts = torch.arange(CODES_PER_BYTE, device=p.device, dtype=torch.int64)
    codes = (p.unsqueeze(-1) >> shifts) & 0x1
    codes = codes.reshape(codes.shape[0], n_bytes * CODES_PER_BYTE)[:, :k]
    return codes.to(torch.uint8).reshape(*lead, k)


_DEQUANT_CHUNK_ROWS = 4096


def dequant_bin1(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    float_dtype: torch.dtype,
    k: int,
    group_size: int = OCP_MX_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize bin1-packed bytes + a CONTINUOUS fp16/fp32 group scale.

    ``weight_packed``: uint8 ``[..., ceil(K/8)]``;
    ``weight_scale``: float ``[..., K // group_size]`` (the group magnitude,
    NOT an E8M0 byte);
    ``k``: the logical reduction dim K (number of 1-bit codes per row).
    Returns ``float_dtype`` ``[..., K]``. Decode ``(2*bit - 1) * scale`` in
    float32, cast once at the end.
    """
    if weight_packed.dtype != torch.uint8:
        raise ValueError(
            f"BIN1 weight_packed must be uint8, got {weight_packed.dtype}"
        )
    if not torch.is_floating_point(weight_scale):
        raise ValueError(
            f"BIN1 weight_scale must be a float tensor (group magnitude), "
            f"got {weight_scale.dtype}"
        )
    if k % group_size != 0:
        raise ValueError(f"BIN1 group_size={group_size} does not divide K={k}")
    if weight_scale.shape[-1] != k // group_size:
        raise ValueError(
            f"BIN1 scale shape {tuple(weight_scale.shape)} inconsistent with "
            f"K={k}, group_size={group_size}"
        )
    lead_shape = weight_packed.shape[:-1]
    packed_2d = weight_packed.reshape(-1, weight_packed.shape[-1])
    scale_2d = weight_scale.reshape(-1, weight_scale.shape[-1])
    rows = packed_2d.shape[0]
    out = torch.empty((rows, k), dtype=float_dtype, device=weight_packed.device)
    for start in range(0, rows, _DEQUANT_CHUNK_ROWS):
        end = min(start + _DEQUANT_CHUNK_ROWS, rows)
        bits = unpack_bin1(packed_2d[start:end], k).to(torch.float32)
        vals = 2.0 * bits - 1.0                       # {0,1} -> {-1,+1}
        scale = scale_2d[start:end].to(torch.float32)
        out[start:end] = (
            vals * scale.repeat_interleave(group_size, dim=-1)
        ).to(float_dtype)
    return out.reshape(*lead_shape, k)


def dequant_bin1_inreg(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    float_dtype: torch.dtype,
    k: int,
    group_size: int = OCP_MX_BLOCK_SIZE,
) -> torch.Tensor:
    """Pure-torch twin of the Tier-2 Triton kernel's in-register B decode.

    Implements EXACTLY the per-element index math the GPU kernel runs: code
    ``k`` lives in byte ``k // 8`` at bit ``k % 8``, decoded as
    ``(2*bit - 1) * scale``. Pins the kernel decode against
    :func:`dequant_bin1` on CPU; GPU kernel-vs-reference parity is exercised by
    the gpu_test.
    """
    if weight_packed.dtype != torch.uint8:
        raise ValueError(f"BIN1 weight_packed must be uint8, got {weight_packed.dtype}")
    if k % group_size != 0:
        raise ValueError(f"BIN1 group_size={group_size} does not divide K={k}")
    n_bytes = (k + CODES_PER_BYTE - 1) // CODES_PER_BYTE

    lead = weight_packed.shape[:-1]
    p = weight_packed.reshape(-1, n_bytes).to(torch.int32)
    kk = torch.arange(k, device=weight_packed.device)
    byte_idx = kk // CODES_PER_BYTE
    bit_shift = kk % CODES_PER_BYTE
    bit = (p[..., byte_idx] >> bit_shift) & 0x1

    scale = weight_scale.reshape(-1, weight_scale.shape[-1]).to(
        torch.float32).repeat_interleave(group_size, dim=-1)
    out = (2.0 * bit.to(torch.float32) - 1.0) * scale
    return out.reshape(*lead, k).to(float_dtype)
