# MXFP6 Tier-2: Triton inline-dequant serving (project brief)

Status: **SHIPPED 2026-06-12** — see the Tier-2 section in
`docs/fork_spark_improvements_2026-06-12.md` for implementation +
measured results. Outcome vs the gates below (after the 2026-06-13 block
sweep): residency 30.1 GiB on the pure-fp6 artifact (target 35-40) and
25.2 GiB on p506mix; tools 6/6 and MTP within noise on both; p506mix TPS
58.7/135.8/211.1 — conc 1 −9.7% and conc 4 −10.8% inside the
~15%-of-native target, conc 8 −16.0% borderline (was −25.2% Tier-1).
Packing fork resolved as option (a): on-disk 3-byte layout kept in GPU
memory, per-element two-byte gather in-kernel. Kernel-vs-reference
dequant pinned BIT-EXACT on GPU; suite 627 passed. Tier-3 (native
mxf8f6f4 block-scaled GEMM) spiked successfully 2026-06-13 — see
docs/mxfp6_tier3_landscape_2026-06-12.md.

## Goal

Replace the Tier-1 load-time dequant (BF16 residency, vllm_patches/mxfp6/)
with Triton kernels that keep MXFP6 weights PACKED in GPU memory and
dequantize inline in the kernel:

- Memory: MXFP6 share serves at ~6.25 bpp residency (35B pure-MXFP6
  artifact: ~35 GB instead of ~100 GB).
- TPS: recover most of the native-kernel gap (MoE GEMMs here are
  bandwidth-bound; 6-bit reads are the win). Target: within ~15% of the
  PQ-5.06 native numbers on p506mix.
- Scope: **FusedMoE experts first** — that is where all fp6 assignments
  land in practice (p506mix: 22 expert groups; MXFP6-6.3: 78). Dense
  W6A16 Linears can stay Tier-1 (they are rare) unless trivial to add.

## Constraints (non-negotiable)

- Triton JIT only — NO heavy AOT CUDA/C++ builds (CUTLASS grouped GEMM is
  Tier-3, explicitly out of scope here).
- Never OOM the DGX; prod stop/restore discipline per the
  running-prismaquant skill; kill-guard pattern for serve tests
  (tools/dgx_ops/mxfp6/ shows it).
- Pinning tests: kernel output vs the Tier-1 dequant reference
  (vllm_patches/mxfp6/mxfp6_dequant.py) on the same bytes; CPU-runnable
  where possible, GPU integration via the derived image.
- Suite green before every commit (proven loop in CLAUDE-context; 621
  passed as of f8e4f65). Windows repo is source of truth — mirror
  everything back same-session.

## Verified facts to build on (probed 2026-06-12, eugr-nightly image)

- vLLM 0.22.1rc1: `fused_moe/config.py` already accepts
  `"mxfp6_e3m2"`/`"mxfp6_e2m3"` quant-dtype strings (plumbing exists;
  CUDA kernels are the gap — ROCm serves these via aiter/quark).
- Image has Triton at GPU runtime (bench env sets TRITON_PTXAS_PATH);
  the "Triton not installed" warning appears only in GPU-less containers.
  VERIFY at session start: `python3 -c "import triton; print(triton.__version__)"`
  inside the image on the DGX with --gpus all.
- On-disk format (do NOT change — two shipped artifacts + suite goldens
  pin it): quark `Pack_fp6` packing, 4 codes -> 3 bytes little-endian of
  `(v3<<18)|(v2<<12)|(v1<<6)|v0`; uint8 E8M0 scales, group 32 along K;
  fp6 = s|e|m minifloat, subnormals at e==0. Decode reference:
  `vllm_patches/mxfp6/mxfp6_dequant.py` (`_decode_fp6_int32`).
- MoE param layout the loader produces (vllm_patches/mxfp6/
  compressed_tensors_moe_w6a16_mxfp6.py): `w13_weight_packed`
  uint8 [E, 2I, H*3/4], `w2_weight_packed` uint8 [E, H, I*3/4],
  scales uint8 [E, *, K/32].
- Study `CompressedTensorsWNA16MoEMethod` + vLLM's Triton
  `fused_moe.py` int4/int8-w-group-scale support as the integration
  template (B-operand unpack in-kernel keyed off quant flags).

## Known engineering fork-in-the-road (decide after reading the kernel)

The 3-byte/4-code packing is awkward for aligned in-kernel loads. Options:
a. Load 3 bytes via three uint8 planes / staggered offsets (keeps 6.25
   bpp exactly; more index math in the kernel).
b. Repack ONCE at weight-load into a Triton-friendly layout (e.g., two
   planes: low-4-bits plane + high-2-bits plane, or 8-bit codes =
   8.25 bpp residency). Trades some memory win for simple aligned loads.
   Repack lives in process_weights_after_loading; on-disk format
   unchanged.
Start with (b) 8-bit codes if (a) stalls — still a 2x residency win over
Tier-1 and unblocks the TPS measurement; optimize layout later.

## Validation artifacts + baselines (same harness: candidate-bench-mxfp6.sh, kv fp8, MTP k=3)

| artifact (hub dir) | bpp | tools | MTP | TPS 1/4/8 |
|---|---|---|---|---|
| ...-PrismaQuant-5.06bit-vllm (native NVFP4+MXFP8) | 5.06 | 6/6 | 67.2% | 65.0/152.3/251.2 |
| ...-PrismaQuant-5.06bit-MXFP6mix-vllm (Tier-1)    | 4.981| 6/6 | 67.8% | 57.9/128.9/187.8 |
| ...-PrismaQuant-MXFP6-vllm (pure fp6, Tier-1)     | 6.30 | 6/6 | 69.7% | 48.4/81.9/132.0 |

Success = p506mix TPS within ~15% of the 5.06 native row AND the pure-fp6
artifact serving in ~35-40 GB residency, with tools 6/6 and MTP within
noise of the Tier-1 numbers (quality must not move — same math).

## Deliverables

1. Triton fp6 B-operand support in the fused-MoE path (new kernel or
   extension of vLLM's), wired into
   `CompressedTensorsW6A16Mxfp6MoEMethod` behind an env knob
   (`PRISMAQUANT_MXFP6_TIER2=1`; Tier-1 stays the fallback).
2. Pinning tests: kernel-vs-reference dequant-GEMM parity (tolerance:
   BF16 accumulate noise), suite green.
3. Derived image rebuild (still COPY-only + Triton JIT at runtime).
4. GPU validation: residency measurement + full bench battery on both
   MXFP6 artifacts; update the four-way table in
   docs/fork_spark_improvements_2026-06-12.md, ledger, memory.
