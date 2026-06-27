"""CPU-only unit tests for the low-bit packed codecs + RTN references.

Covers the GB10 low-bit workstream (docs/gb10-lowbit-sparse-optimization.md
§2 p6_uint4 / §3 2-bit + 1-bit):

  - p6_uint4 (5 fp6 codes / uint32), p2_uint4 (16 two-bit codes / uint32),
    and bin1 (8 one-bit codes / byte) pack <-> unpack round-trip identity,
    including K values NOT divisible by the word/byte width (final-word
    zero-pad path);
  - the 2-bit minifloat (e1m1) codebook + bin1 decode-convention sanity;
  - RTN MSE sanity for the new MXFP2_E1M1 / INT2_W2A16_g32 / BIN1_W1A16_g32
    quantize_dequantize closures on a Gaussian weight block (finite, and
    error monotone vs higher-bit MX formats).

These are CPU-only and intentionally do NOT touch the serving kernels (none
are built yet — the new FormatSpecs are exportable_to_vllm=False,
min_capability_sm=121). The 2-bit element grid (e1m1 vs INT2) and the packed
serving path still need the DGX RTN-MSE sweep + kernel validation; these tests
only pin the export-side codec math.
"""
from __future__ import annotations

import torch

from prismaquant import format_registry as fr
from prismaquant.mx_formats import (
    BIN1_CODES_PER_BYTE,
    FP6_CODES_PER_WORD,
    P2_CODES_PER_WORD,
    pack_bin1,
    pack_fp6_uint4,
    pack_p2_uint4,
    unpack_bin1,
    unpack_fp6_uint4,
    unpack_p2_uint4,
)


# ---------------------------------------------------------------------------
# Round-trip identity (random codes -> pack -> unpack == original).
# Each K list mixes exact multiples of the word/byte width with values that
# leave a partially filled final word to exercise the zero-pad path.
# ---------------------------------------------------------------------------
def test_p6_uint4_roundtrip_identity():
    torch.manual_seed(0)
    rows = 7
    for k in (FP6_CODES_PER_WORD, 1, 4, 32, 97, 160):
        codes = torch.randint(0, 64, (rows, k), dtype=torch.uint8)
        packed = pack_fp6_uint4(codes)
        n_words = (k + FP6_CODES_PER_WORD - 1) // FP6_CODES_PER_WORD
        assert packed.dtype == torch.uint8
        assert tuple(packed.shape) == (rows, n_words * 4)
        back = unpack_fp6_uint4(packed, k)
        assert torch.equal(back, codes), f"p6_uint4 mismatch at k={k}"


def test_p2_uint4_roundtrip_identity():
    torch.manual_seed(1)
    rows = 5
    for k in (P2_CODES_PER_WORD, 1, 3, 16, 31, 64, 100):
        codes = torch.randint(0, 4, (rows, k), dtype=torch.uint8)
        packed = pack_p2_uint4(codes)
        n_words = (k + P2_CODES_PER_WORD - 1) // P2_CODES_PER_WORD
        assert packed.dtype == torch.uint8
        assert tuple(packed.shape) == (rows, n_words * 4)
        back = unpack_p2_uint4(packed, k)
        assert torch.equal(back, codes), f"p2_uint4 mismatch at k={k}"


def test_bin1_roundtrip_identity():
    torch.manual_seed(2)
    rows = 9
    for k in (BIN1_CODES_PER_BYTE, 1, 5, 8, 13, 32, 33):
        codes = torch.randint(0, 2, (rows, k), dtype=torch.uint8)
        packed = pack_bin1(codes)
        n_bytes = (k + BIN1_CODES_PER_BYTE - 1) // BIN1_CODES_PER_BYTE
        assert packed.dtype == torch.uint8
        assert tuple(packed.shape) == (rows, n_bytes)
        back = unpack_bin1(packed, k)
        assert torch.equal(back, codes), f"bin1 mismatch at k={k}"


def test_lowbit_codecs_preserve_leading_dims():
    # Packers operate on the final axis and must keep the leading (e.g.
    # per-expert) dims intact — mirrors the 3D packed-expert export path.
    torch.manual_seed(3)
    k = 50
    c6 = torch.randint(0, 64, (2, 3, k), dtype=torch.uint8)
    assert torch.equal(unpack_fp6_uint4(pack_fp6_uint4(c6), k), c6)
    c2 = torch.randint(0, 4, (2, 3, k), dtype=torch.uint8)
    assert torch.equal(unpack_p2_uint4(pack_p2_uint4(c2), k), c2)
    c1 = torch.randint(0, 2, (2, 3, k), dtype=torch.uint8)
    assert torch.equal(unpack_bin1(pack_bin1(c1), k), c1)


# ---------------------------------------------------------------------------
# Byte-layout / padding sanity (non-straddling, top bits zero-padded).
# ---------------------------------------------------------------------------
def test_p6_uint4_padding_bits_zero_and_word_layout():
    # k=5 fills exactly one word with codes in bits [6j,6j+6); top 2 bits zero.
    codes = torch.tensor([[0b000001, 0b111111, 0b010101, 0b101010, 0b001100]],
                         dtype=torch.uint8)
    packed = pack_fp6_uint4(codes)
    assert tuple(packed.shape) == (1, 4)
    word = (int(packed[0, 0]) | (int(packed[0, 1]) << 8)
            | (int(packed[0, 2]) << 16) | (int(packed[0, 3]) << 24))
    expected = sum(int(codes[0, j]) << (6 * j) for j in range(5))
    assert word == expected
    assert (word >> 30) == 0  # top 2 bits are zero padding


def test_p2_uint4_fills_word_exactly():
    # 16 * 2 == 32: a full word has NO padding bits.
    codes = torch.arange(16, dtype=torch.uint8).reshape(1, 16) % 4
    packed = pack_p2_uint4(codes)
    word = (int(packed[0, 0]) | (int(packed[0, 1]) << 8)
            | (int(packed[0, 2]) << 16) | (int(packed[0, 3]) << 24))
    expected = sum(int(codes[0, j]) << (2 * j) for j in range(16))
    assert word == expected


def test_bin1_is_lsb_first_within_byte():
    # bit j of the byte == code j; check an asymmetric pattern.
    codes = torch.tensor([[1, 0, 1, 0, 0, 0, 0, 1]], dtype=torch.uint8)
    packed = pack_bin1(codes)
    assert tuple(packed.shape) == (1, 1)
    # 1<<0 | 1<<2 | 1<<7 = 1 + 4 + 128 = 133
    assert int(packed[0, 0]) == 0b10000101


# ---------------------------------------------------------------------------
# Codebook / decode-convention sanity.
# ---------------------------------------------------------------------------
def test_e1m1_2bit_codebook_is_registered_and_4_levels():
    cb = fr._CODEBOOKS["e1m1_2bit"]
    assert cb.numel() == 4  # 2-bit element -> exactly 4 codes
    assert torch.equal(
        cb, torch.tensor([-1.5, -1.0, 1.0, 1.5], dtype=torch.float32)
    )
    # No-zero, symmetric magnitude pair {1, 1.5}.
    assert 0.0 not in cb.tolist()
    assert torch.equal(cb, -torch.flip(cb, dims=(0,)))


def test_bin1_decode_convention_bit0_neg_bit1_pos():
    # Documented convention: bit 0 -> -1, bit 1 -> +1, i.e. value = 2*bit - 1.
    bits = unpack_bin1(pack_bin1(torch.tensor([[0, 1, 0, 1]], dtype=torch.uint8)), 4)
    decoded = 2.0 * bits.float() - 1.0
    assert torch.equal(
        decoded, torch.tensor([[-1.0, 1.0, -1.0, 1.0]], dtype=torch.float32)
    )


# ---------------------------------------------------------------------------
# RTN reference sanity (the new quantize_dequantize closures).
# ---------------------------------------------------------------------------
def test_lowbit_formats_registered_gpu_unproven():
    for name in ("MXFP2_E1M1", "INT2_W2A16_g32", "BIN1_W1A16_g32"):
        spec = fr.get_format(name)
        assert spec.exportable_to_vllm is False, name
        assert spec.min_capability_sm == 121, name


def test_lowbit_effective_bits():
    # weight_bits + scale_bits / group_size, mirroring MXFP3 (3.25) / INT3 (3.5).
    assert fr.get_format("MXFP2_E1M1").effective_bits == 2 + 8 / 32      # 2.25
    assert fr.get_format("INT2_W2A16_g32").effective_bits == 2 + 16 / 32  # 2.5
    assert fr.get_format("BIN1_W1A16_g32").effective_bits == 1 + 16 / 32  # 1.5


def test_lowbit_rtn_is_finite_and_quantizing():
    torch.manual_seed(7)
    w = torch.randn(16, 128, dtype=torch.float32) * 1.3
    for name in ("MXFP2_E1M1", "INT2_W2A16_g32", "BIN1_W1A16_g32"):
        y = fr.get_format(name).quantize_dequantize(w.clone())
        assert y.shape == w.shape, name
        assert torch.isfinite(y).all(), name
        assert not torch.equal(y, w), name  # actually quantized


def test_binary_rtn_scale_is_group_mean_abs():
    # _rtn_binary reconstructs sign(w) * per-group mean|w| (BitNet-b1 optimal
    # scalar). Build a block whose sign pattern is unambiguous and check both
    # the magnitude and the sign.
    torch.manual_seed(11)
    w = torch.randn(4, 64, dtype=torch.float32)
    w = torch.where(w.abs() < 1e-3, torch.full_like(w, 0.5), w)  # avoid zeros
    y = fr._rtn_binary(w, 32)
    grouped = w.reshape(4, 2, 32)
    mean_abs = grouped.abs().mean(dim=-1, keepdim=True)
    expected = (torch.sign(grouped) * mean_abs).reshape(4, 64)
    torch.testing.assert_close(y, expected, rtol=0.0, atol=0.0)
    # magnitude == group scale, sign preserved
    assert torch.equal(torch.sign(y), torch.sign(w))


def test_lowbit_rtn_mse_worse_than_higher_bit_formats():
    # On a Gaussian block, the 1-bit and 2-bit RTN error must be strictly
    # LARGER than the wider MX formats (3-bit, 4-bit) — the robust direction
    # the allocator relies on (only assign 1-2 bit to the most robust Linears).
    # We deliberately do NOT pin the 2-bit-vs-1-bit margin (MXFP2_E1M1 vs BIN1)
    # or the e1m1-vs-INT2 ordering here: those depend on the unsettled 2-bit
    # element grid and the E8M0 pow2 scale snap, and are exactly what the DGX
    # RTN-MSE sweep (§3 open question) is for. The wider-is-better chain among
    # the 3/4-bit MX formats is also asserted as a self-consistency check.
    torch.manual_seed(13)
    w = torch.randn(32, 256, dtype=torch.float32) * 0.9

    def mse(name: str) -> float:
        y = fr.get_format(name).quantize_dequantize(w.clone())
        return float(torch.mean((y.float() - w) ** 2))

    e_bin1 = mse("BIN1_W1A16_g32")
    e_mxfp2 = mse("MXFP2_E1M1")
    e_int2 = mse("INT2_W2A16_g32")
    e_mxfp3 = mse("MXFP3_E2M0")
    e_mxfp4 = mse("MXFP4")

    # Wider MX formats beat the low-bit ones (robust, grid-independent).
    assert e_mxfp4 < e_mxfp3, f"mxfp4={e_mxfp4:.5f} !< mxfp3={e_mxfp3:.5f}"
    for low_name, low in (("MXFP2_E1M1", e_mxfp2), ("INT2_W2A16_g32", e_int2),
                          ("BIN1_W1A16_g32", e_bin1)):
        assert e_mxfp3 < low, f"mxfp3={e_mxfp3:.5f} !< {low_name}={low:.5f}"
        assert e_mxfp4 < low, f"mxfp4={e_mxfp4:.5f} !< {low_name}={low:.5f}"
    # All low-bit errors are finite and positive (non-trivial quantization).
    for low_name, low in (("MXFP2_E1M1", e_mxfp2), ("INT2_W2A16_g32", e_int2),
                          ("BIN1_W1A16_g32", e_bin1)):
        assert low > 0.0 and low == low, low_name  # > 0 and not NaN
