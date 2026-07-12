# MXFP2 packed-2-bit serving bridge (vLLM compressed-tensors overlay)

Makes PrismaQuant `MXFP2_E1M1` exports loadable by vLLM via
`--quantization compressed-tensors`. **GPU-UNPROVEN** — the registry keeps
`MXFP2_E1M1.exportable_to_vllm=False` and the Tier-2 Triton kernels have NOT
been run on a GPU yet. They are correct-by-construction (mirrored from the
validated MXFP3 p3_uint4 overlay + `mx_formats.pack_p2_uint4`'s exact layout,
CPU-twin pinned). Flip `exportable_to_vllm` to `True` only after the GB10
kernel-vs-reference parity, the µbench measured-win gate, AND the
quality gate (RTN-only 2-bit collapses; needs the Hadamard rotation) all pass.

## Element format — fp2_e1m1

The MXFP2_E1M1 no-zero minifloat grid `{±1, ±1.5}` (a 1-sign / 1-exp / 1-mantissa
minifloat with bias 0 is degenerate, so the design note's 2-level magnitude grid
is used), `element_max = 1.5`, group_size 32 with a uint8 E8M0 power-of-two
scale (effective 2.25 bpp).

At 2-bit **with an MX power-of-two group scale a no-zero minifloat beats a
uniform integer** for the same reason fp3_e2m0 beats INT3: the E8M0 scale snaps
to a power of two, so the group max-abs lands anywhere in `[2^k, 2^(k+1))` and
both magnitude levels `{1, 1.5}` land INSIDE the occupied octave. A uniform INT2
grid `{-2,-1,0,1}` burns a level on exact 0 (rare for dense weights) and on -2
(out of the `[1,2)` octave after scaling). `INT2_W2A16_g32` is registered as the
research-only quality control; the winner is settled by the group-32 RTN MSE
sweep on the DGX (`INT2` vs `MXFP2_E1M1`).

**RTN alone at 2-bit is known-collapsed.** The quality lever is the pre-quant
QuIP#-lite **random Hadamard rotation** (`prismaquant/hadamard_rotation.py`):
rotate the weight input blocks (and the matching activation axis) by a shared
random ±Hadamard before RTN, which flattens outliers into the incoherent
regime where a 2-bit grid is enough. The rotation is applied at quant time and
folded into the checkpoint (see D2 note in `../../../sub4/PLAN.md` for the
folding decision) so serving needs no extra online transform.

## Packed layout — p2_uint4

Matches `mx_formats.pack_p2_uint4` exactly: a stream of little-endian uint32
words, each holding **16 codes** in bits `[2j, 2j+2)` for `j = 0..15` —
`2*16 == 32` fills the word EXACTLY, so there are no padding bits at all. Codes
never straddle a 32-bit boundary, so:

- the served bytes are byte-identical to the export bytes;
- the kernel B-operand unpack is a single coalesced uint32 word load +
  `(word >> (2*j)) & 0x3` — the p3_uint4 coalescing property one width down.

Along K the packed byte row is `ceil(K / 16) * 4` bytes.

## Element decode (branchless, no exp/mantissa unpack)

The grid is a 4-entry codebook, so there is no exponent/mantissa field to
extract like fp3. Decode fused with the E8M0 group scale:

    sign     = (code >> 1) == 1 ? +1.0 : -1.0     # bit 1 is the sign
    is_outer = (code == 0) | (code == 3)          # |val| == 1.5 vs 1.0
    value    = sign * (1.0 + 0.5 * is_outer) * 2**(scale_byte - 127)

Codebook (sorted, the order the exporter argmin uses):

    code 00 -> -1.5   code 01 -> -1.0   code 10 -> +1.0   code 11 -> +1.5

## Tiers

- **Tier-1 (default)** — weights dequantized to the compute dtype once at
  load; BF16 residency + BF16 GEMM. Quality validation through the real
  serving stack.
- **Tier-2 (`PRISMAQUANT_MXFP2_TIER2=1`)** — fp2 weights stay PACKED on the
  GPU (~2.25 bpp) and are dequantized inline in Triton kernels
  (`mxfp2_fused_moe_triton` for FusedMoE experts, `mxfp2_linear_triton` for
  dense Linears). Dequant math is bit-identical to Tier-1.

## Files

| file | role |
|------|------|
| `mxfp2_dequant.py` | served-image twin of the pack/unpack/dequant + the in-register kernel-decode reference (`dequant_mxfp2_inreg`) |
| `compressed_tensors_w2a16_mxfp2.py` | dense W2A16 Linear scheme (Tier-1 / Tier-2) |
| `compressed_tensors_moe_w2a16_mxfp2.py` | FusedMoE W2A16 method (Tier-1 / Tier-2) |
| `mxfp2_fused_moe_triton.py` | Tier-2 inline-dequant fused-MoE Triton kernel |
| `mxfp2_linear_triton.py` | Tier-2 inline-dequant dense Linear Triton kernel |
| `install.py` | anchor-verified overlay onto an installed vLLM (`_is_mxfp2` predicate + dispatch; format string `mxfp2-e1m1-pack-quantized`) |

The export-side authority for the codes + p2_uint4 bytes is
`prismaquant/mx_formats.py` (`pack_p2_uint4` / `unpack_p2_uint4`) and
`prismaquant/export_native_compressed.py`
(`quantize_dequantize_mxfp2[_packed]`). CPU cross-module byte parity and the
layout match are pinned by `tools/dgx_ops/mxfp2/cpu_roundtrip_check.py`.

## What remains to GPU-test once the GPU frees (after the shootout)

1. `mxfp2_fused_moe_triton` / `mxfp2_linear_triton` kernel output vs
   `dequant_mxfp2` reference (rel-L2 < 5e-2, GEMM accumulation order aside).
2. The measured-win µbench gate: `≥1.3×` bytes-to-speed vs int4 at `m ≤ 16`,
   else flagged not-worth-serving (roadmap's 1.16× 2:4 history).
3. Autotune `_mxfp2_moe_config` / `_linear_config` block sizes on GB10 (they
   currently inherit the mxfp3 sweep).
4. The quality gate: MXFP2_E1M1 (with Hadamard) vs the int4/mxfp3 baseline on
   the eval harness. RTN-only will fail; only ship with the rotation.
5. Run `install.py --verify-import` in the derived image, end-to-end load +
   generate on a small MXFP2_E1M1 export, then flip `exportable_to_vllm`.
