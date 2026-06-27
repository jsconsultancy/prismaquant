# MXFP3 packed-3-bit serving bridge (vLLM compressed-tensors overlay)

Makes PrismaQuant `MXFP3_E2M0` exports loadable by vLLM via
`--quantization compressed-tensors`. **GPU-UNPROVEN** — the registry keeps
`MXFP3_E2M0.exportable_to_vllm=False` and the Tier-2 Triton kernels have NOT
been run on a GPU yet. They are correct-by-construction (mirrored from the
validated MXFP6 overlay + the spike's exact unpack, CPU-twin pinned). Flip
`exportable_to_vllm` to `True` only after the GB10 kernel-vs-reference parity
and bandwidth checks pass.

## Element format — fp3_e2m0

1 sign + 2 exp + 0 mantissa minifloat (bias 1, no inf/nan, `e==0 -> 0`),
magnitude grid `{0, 1, 2, 4}`, `element_max = 4.0`, group_size 32 with a
uint8 E8M0 power-of-two scale (effective 3.25 bpp).

At 3-bit **with an MX power-of-two group scale a minifloat beats a uniform
integer**: the E8M0 scale snaps to a power of two, so the group max-abs lands
anywhere in `[2^k, 2^(k+1))` and the normalized values span a full octave. A
uniform INT3 grid `{0,±1,±2,±3}` wastes most of its levels across that octave;
the exponential e2m0 grid composes multiplicatively with the E8M0 scale (the
same reason MXFP4 e2m1 beats INT4). Measured ~2–2.4x lower group-32 RTN MSE
than INT3 across Gaussian / Student-t / Laplace weight blocks.
`INT3_W3A16_g32` is registered as the research-only quality control.

## Packed layout — p3_uint4

Matches `spike_packed3_bandwidth.py::_p3_uint4` exactly: a stream of
little-endian uint32 words, each holding **10 codes** in bits `[3j, 3j+3)`
for `j = 0..9`, top 2 bits zero padding. Codes never straddle a 32-bit
boundary, so:

- the served bytes are byte-identical to the benched bytes (the spike proved
  this layout streams at ~86% of peak DRAM bandwidth, ~1.35x NVFP4
  weights/sec);
- the kernel B-operand unpack is a single coalesced uint32 word load +
  `(word >> (3*j)) & 0x7` — no second clamped byte, no scattered two-byte
  gather. This is the coalescing property MXFP6 could only get by expanding
  to 8-bpp `codes8`; p3_uint4 keeps the 3-bpp packing AND the coalesced load.

Along K the packed byte row is `ceil(K / 10) * 4` bytes. `BLOCK_SIZE_K` must
be a multiple of 10 so each K tile maps to an integral number of words.

## Tiers

- **Tier-1 (default)** — weights dequantized to the compute dtype once at
  load; BF16 residency + BF16 GEMM. Quality validation through the real
  serving stack.
- **Tier-2 (`PRISMAQUANT_MXFP3_TIER2=1`)** — fp3 weights stay PACKED on the
  GPU (~3.25 bpp) and are dequantized inline in Triton kernels
  (`mxfp3_fused_moe_triton` for FusedMoE experts, `mxfp3_linear_triton` for
  dense Linears). Dequant math is bit-identical to Tier-1.

## Files

| file | role |
|------|------|
| `mxfp3_dequant.py` | served-image twin of the pack/unpack/dequant + the in-register kernel-decode reference (`dequant_mxfp3_inreg`) |
| `compressed_tensors_w3a16_mxfp3.py` | dense W3A16 Linear scheme (Tier-1 / Tier-2) |
| `compressed_tensors_moe_w3a16_mxfp3.py` | FusedMoE W3A16 method (Tier-1 / Tier-2) |
| `mxfp3_fused_moe_triton.py` | Tier-2 inline-dequant fused-MoE Triton kernel |
| `mxfp3_linear_triton.py` | Tier-2 inline-dequant dense Linear Triton kernel |
| `install.py` | anchor-verified overlay onto an installed vLLM (`_is_mxfp3` predicate + dispatch; format string `mxfp3-e2m0-pack-quantized`) |

The export-side authority for the codes + p3_uint4 bytes is
`prismaquant/mx_formats.py` (`pack_fp3_codes` / `unpack_fp3_codes` /
`fp3_decode_table`) and `prismaquant/export_native_compressed.py`
(`quantize_dequantize_mxfp3[_packed]`). CPU cross-module byte parity and the
spike-layout match are pinned by
`tools/dgx_ops/mxfp3/cpu_roundtrip_check.py`.

## What remains to GPU-test once the GPU frees

1. `mxfp3_fused_moe_triton` / `mxfp3_linear_triton` kernel output vs
   `dequant_mxfp3` reference (bit-parity up to GEMM accumulation order).
2. Re-confirm the p3_uint4 read bandwidth on a real served weight tensor
   (the spike used a synthetic buffer).
3. Autotune `_mxfp3_moe_config` / `_linear_config` block sizes on GB10.
4. Run `install.py --verify-import` in the derived image, end-to-end load +
   generate on a small MXFP3_E2M0 export, then flip `exportable_to_vllm`.
