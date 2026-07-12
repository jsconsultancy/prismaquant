# BIN1 packed-1-bit serving bridge (vLLM compressed-tensors overlay)

Makes PrismaQuant `BIN1_W1A16_g32` exports loadable by vLLM via
`--quantization compressed-tensors`. **GPU-UNPROVEN + quality-gated** — the
registry keeps `BIN1_W1A16_g32.exportable_to_vllm=False`. 1-bit is the most
aggressive tier: the allocator assigns it ONLY to the most robust /
REAP-eligible (cold) experts the alternative would otherwise DROP.

## Element format — bin1 (BitNet-b1 sign bit)

Two codes `{0, 1}` encoding sign; the magnitude IS the per-group scale (the
L2-optimal single scalar for a fixed sign pattern is the group `mean|w|`, see
`format_registry._rtn_binary`). Decode:

    value = (2 * bit - 1) * group_scale     # bit 0 -> -scale, bit 1 -> +scale

**Scale is a CONTINUOUS fp16 float** (= group `mean|w|`), NOT a uint8 E8M0
power-of-two byte — the one structural difference from the MXFP{2,3,6} paths.
So there is no `exp2`, the decode is a plain multiply, and the compressed-tensors
scheme declares an fp16 (`type: float`) scale. `effective_bits = 1 + 16/32 =
1.5 bpp`.

The `_is_bin1` predicate therefore keys on `num_bits == 1` + FLOAT type and
does **not** require `scale_dtype == uint8` (that gate is for the E8M0 formats).

## Packed layout — bin1 (matches `mx_formats.pack_bin1`)

8 codes per byte, LSB-first: code j of byte b occupies bit `j` (flattened K
index `b*8 + j`). Contiguous byte stream — the coalescing is trivial (no
word-straddle question at all). The packed byte row is `ceil(K/8)` bytes.

## Tiers

- **Tier-1 (default)** — weights dequantized once at load; BF16 GEMM.
- **Tier-2 (`PRISMAQUANT_BIN1_TIER2=1`)** — 1-bit weights stay PACKED
  (~1.5 bpp), dequantized inline in Triton (`bin1_fused_moe_triton` for
  experts, `bin1_linear_triton` for dense Linears). Bit-identical to Tier-1.

## Files

| file | role |
|------|------|
| `bin1_dequant.py` | served-image twin of pack/unpack/dequant + in-register kernel-decode reference (`dequant_bin1_inreg`) |
| `compressed_tensors_w1a16_bin1.py` | dense W1A16 Linear scheme (Tier-1 / Tier-2) |
| `compressed_tensors_moe_w1a16_bin1.py` | FusedMoE W1A16 method (Tier-1 / Tier-2) |
| `bin1_fused_moe_triton.py` | Tier-2 inline-dequant fused-MoE Triton kernel |
| `bin1_linear_triton.py` | Tier-2 inline-dequant dense Linear Triton kernel |
| `install.py` | anchor-verified overlay (`_is_bin1` predicate + dispatch; format string `bin1-sign-pack-quantized`) |

Export-side authority: `prismaquant/mx_formats.py` (`pack_bin1`/`unpack_bin1`)
and `prismaquant/export_native_compressed.py`
(`quantize_dequantize_bin1[_packed]`). CPU parity pinned by
`tools/dgx_ops/bin1/cpu_roundtrip_check.py`.
