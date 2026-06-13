# MXFP6 serving stack — model & tier support matrix

The PrismaQuant MXFP6 serving overlay (`vllm_patches/mxfp6/`) makes fp6
weights loadable AND fast in vLLM across model families. It dispatches on
layer type (dense `Linear` vs `FusedMoE`) and serves each in one of three
tiers selected by env knobs. On-disk artifacts are identical across tiers
(quark `Pack_fp6` `mxfp6-{e3m2,e2m3}-pack-quantized`); the tier only changes
the in-GPU representation and kernel.

## Tiers

| Tier | knob | residency | kernel | math | best for |
|---|---|---|---|---|---|
| **1** | (default) | 16 bpp (BF16) | dequant-at-load + cuBLAS BF16 | exact W6A16 | correctness baseline / any HW |
| **2** | `PRISMAQUANT_MXFP6_TIER2=1` | **8.25 bpp** (codes8) | Triton inline-dequant, coalesced 1-byte/code load | bit-identical W6A16 | **decode-heavy serving** (default prod) |
| **3** | `PRISMAQUANT_MXFP6_TIER3=1` | 6.5 bpp (packed) | CUTLASS `mxf8f6f4` block-scaled GEMM (sm_121a AOT) | W6A8 (activations → MXFP8) | prefill-heavy / large-batch |

Knobs: `PRISMAQUANT_MXFP6_TIER2_COMPACT=1` forces the compact 6.25-bpp
3-byte gather instead of codes8 (memory-constrained). `..._TIER3_MIN_TOKENS`
(default 2048) sets the Tier-3 prefill dispatch threshold. codes8 and Tier-3
are mutually exclusive (non-overlapping modes; codes8 auto-disabled when
Tier-3 is on).

## Layer-type coverage

| layer type | Tier-1 | Tier-2 | Tier-3 | module |
|---|---|---|---|---|
| **Dense `Linear`** (Qwen3.6-27B dense, …) | ✓ | ✓ codes8 Triton GEMM | ⏳ 79c single-GEMM wrap (next) | `mxfp6_linear_triton.py`, `compressed_tensors_w6a16_mxfp6.py` |
| **FusedMoE experts** (Qwopus3.6-35B-A3B, …) | ✓ | ✓ codes8 + split-K | ✓ grouped GEMM | `mxfp6_fused_moe_triton.py`, `mxfp6_tier3_moe.py`, `compressed_tensors_moe_w6a16_mxfp6.py` |

Both layer types share the fp6 decode math (`mxfp6_dequant.py`) and the
codes8 repack (`repack_fp6_to_codes`), so a model with fp6 in *both* dense
and MoE layers (typical MoE checkpoints have dense attention projections) is
served end-to-end.

## Measured wins (GB10 / DGX Spark, 2026-06-13)

- **Load-path diagnostic**: the compact 3-byte gather runs at 6% of DRAM
  bandwidth vs 104% for a contiguous load → codes8 (one byte/code) is the
  key lever. Full-kernel speedup codes8 vs packed: MoE 1.4–1.84×
  (M=1/8/64); dense 1.7× decode (and 1.5× faster than BF16 `F.linear` at
  decode, 2× less memory).
- **p506mix MoE (production)**, conc 1/2/4/8/16 tok/s: Tier-2 codes8
  **61/83/141/207/314** > Tier-3 56/79/134/194/293 > prior packed-gather
  58/87/133/204/309. Tools 6/6, MTP ~67.6%.
- **Block-config + split-K** (decode-M occupancy): autotune recovered up to
  2.77× single-stream on the long-K GEMM; folded into the M-keyed config.

## Validation discipline

Every tier is pinned bit-exact where the math allows: Tier-1/Tier-2 are
bit-identical W6A16 (`tier2_gpu_check.py` part1/part3, codes8 == packed ==
reference); Tier-3 is W6A8 so it carries a tools/MTP quality gate
(`tier3_m3_check.py` + serve battery). CPU suite (633+) pins the repack,
swizzle, routing, and installer/wiring contracts; GPU checks run in the
derived image. See `tools/dgx_ops/mxfp6/README.md` for the script index.

## Open generalization work

- Dense **Tier-3**: wrap CUTLASS example 79c (single mixed MXFP8×MXFP6
  GEMM, already verified at 154 TFLOPS) as a torch extension for dense
  W6A8 Linears (prefill/compute-bound regime, where dense Tier-2 trails
  cuBLAS BF16).
- End-to-end validation on a dense fp6 artifact (Qwen3.6-27B) once a
  PrismaQuant MXFP6 dense export exists.
