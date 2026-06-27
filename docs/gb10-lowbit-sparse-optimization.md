# GB10 low-bit + 2:4-sparse optimization plan (2026-06-27)

Concurrent design work while the stock-27B @5.5 validation quant runs. GPU
testing is deferred until the DGX frees (the 5.5 run owns it). Everything here
is grounded in the existing codebase (`mx_formats.py`, `format_registry.py`,
`vllm_patches/{mxfp3,mxfp6}`) and the GB10 NVFP4 measurement thread
(`nvfp4bench`, secYOUre).

## 1. NVFP4 2:4-sparse — 2× prefill + ~22% size + ~1.3× decode (NEW)

> Correction after implementing the codec: 2:4-sparse NVFP4 is **~3.5 bpp**
> (2 weight + ~1 2:4 index-metadata + 0.5 scale), not ~2.3. The **2×** is the
> sparse-MMA FLOP/**prefill** win; the bandwidth-bound **decode** win is the
> weight+meta byte ratio ~3.0/4.0 = **~1.25–1.3×** (metadata eats some of the
> byte savings). Still a real Pareto win — large for prefill/batch, modest for
> single-stream decode — KL-targeted to the least-sensitive layers.

**Measured GB10 ceilings** (register-resident, `nvfp4bench`):
- Dense NVFP4: ~511 TFLOPS. **2:4-sparse NVFP4: ~1,014 TFLOPS (1 PFLOP).**
- 4× over baseline = 2× (native packed `mxf4nvf4` MMA, 2 codes/byte,
  m16n8k64 dense / **m16n8k128 sparse**) × 2× (sparsity).
- Requires `mma.sp::ordered_metadata … block_scale` and the **`a`-suffixed**
  arch: `-gencode=arch=compute_121a,code=sm_121a` (plain `sm_121a` shorthand
  silently drops the `a` → block-scaled FP4 not emitted). CUDA 13.

**Why it matters for US (not just FLOPs):** LLM **decode is DRAM-bandwidth-
bound** (273 GB/s LPDDR5, ~180 tok/s ceiling reading ~1.5 GB/token; tensor
cores sit <0.1% utilized). 2:4 sparsity stores **~50% of the weights + 2-bit/4
metadata** → NVFP4 4-bit drops to **~2.3 bpp effective** → **~2× fewer weight
bytes read per token → ~2× faster decode**, on top of the 1 PFLOP prefill win.
This is the single most direct path to *Pareto-beat PrismaAURA on speed AND
size* — bigger than any element-format change.

**The catch + the PrismaQuant fit:** 50% structured pruning is lossy for PTQ
without retraining. But this is exactly what the AURA/KL-Fisher allocator is
for — add **`NVFP4_2of4` as a new format** (effective ~2.3 bpp, `min_sm=121`)
and let the allocator assign it **only to the least-sensitive Linears**, dense
NVFP4/FP8/BF16 elsewhere. Net: partial decode speedup + size cut with
KL-guarded quality. A 2:4 build is also a clean A/B vs the dense 5.5 artifact.

**Plan (DGX, post-quant):**
1. Reproduce the ceiling with `nvfp4bench` on GB10 to confirm the toolchain
   (arch flags, CUDA 13) — cheap sanity before investing.
2. Export side: per-group 2:4 magnitude prune → NVFP4 RTN on survivors →
   emit `weight_packed` + 2:4 `meta` + E8M0/FP8 scales. New
   `FormatSpec NVFP4_2of4` (weight_bits≈2.3 eff, family `nv`,
   `exportable_to_vllm` gated on the kernel).
3. Serving: `compressed_tensors_w4a4_nvfp4` already exists upstream for dense;
   the sparse path needs the `mma.sp` block-scaled GEMM (CUTLASS Sm120 sparse
   or a hand kernel — `nvfp4bench` is the reference). Gate exportable=True on a
   measured TPS + KL A/B (AGENTS.md rule 4).

## 1.5 Milestone 1 — CUTLASS Sm120 2:4 GEMM (DONE, validated 2026-06-27)

Standalone sparse-NVFP4 GEMM proven on GB10 (`nvfp4bench`, CUTLASS v4.2.1):
- **Correct**: `relerr 0.00` vs FP32 oracle, dense + 2:4 (negative control: pre-fix = relerr 1.0). Kernel in `nvfp4bench/src/gemm_cutlass.cu` (~540 lines): `ArchTag=Sm120`, `OpClassBlockScaledSparseTensorOp`, `KernelSparseTmaWarpSpecializedNvf4Sm120`, tile 128×128×256, `mma.sync...kind::mxf4nvf4.sp::ordered_metadata.block_scale.m16n8k128` (CUTLASS example 80b).
- **Achievable TFLOPS** (BF16 out, min-time): dense ~356–375 (71–75% spec, matches forum); 2:4-sparse ~447–449 (**~1.2× at 4096³** — bandwidth-bound, B full) but **2.29× at 8192³** (216 vs 94, A-bandwidth regime = prefill/batch). Register peak (`--peak`) 1011/506 = 2.0×.
- **Takeaway**: the speed win is **prefill/batch-shaped** (up to ~2.3×); single-stream decode stays ~1.25× (weight+meta byte ratio). Use the KL-allocator to put 2:4 on robust layers; it shines under batched/prefill-heavy serving.

**M2 on-disk contract (vLLM W4A4-2of4 scheme):** CUTLASS sparse metadata `E` is **hardware-swizzled** (`TensorEAtom_MMA_F4 = Layout<Shape<128,256>>`, `ElementASparsity=2`, 2-bit/index) — **NOT** byte-compatible with the linear `pack_2of4_metadata`. Do not hand-pack from the prismaquant nibble order. Instead run CUTLASS `StructuredSparseCompressor` **offline in the export** to emit:
1. `A_comp` (FP4 e2m1, K halved, `SparseConfig::fill_layoutA`, M-aligned 128),
2. `E` (uint8, swizzled `fill_layoutE`),
3. `SFA`/`SFB` (e4m3 per-16, Sm1xx swizzled SF layout),
4. `B` dense NVFP4 + SFB (col-major, align 32).
The vLLM CUDA extension just binds device pointers + cute layouts into `Gemm::Arguments` (no runtime compression). `pack_2of4_metadata` remains the export-side byte-budget/reference twin. No bleeding-edge blockers — compiled + validated first try.

## 2. MXFP6 — why it's slow, and the concrete fix

**Diagnosis** (from `vllm_patches/mxfp6/README.md` + the MXFP3 note): fp6's
amd-quark packing is **4 codes → 3 bytes**, which *straddles* 32-bit word
boundaries → the serving kernel's byte-gather is **uncoalesced** → it fell back
to the **8-bpp "codes8"** layout (1 code/byte) for coalesced reads, which
**defeats the size win** (8 bpp == FP8). That's why "MXFP6 simply wasn't
efficient during inference."

**Fix — `p6_uint4` packing (mirror the p3_uint4 win):** pack **5 fp6 codes per
little-endian uint32** (bits `[6j, 6j+6)`, top 2 bits zero-pad), codes never
straddle a 32-bit boundary. Effective **6.4 bpp** (vs 6.0 straddling / 8.0
codes8), but the kernel reads flat coalesced uint32 words and unpacks with
`(word >> 6j) & 0x3F` — the exact pattern that made MXFP3 stream at ~86% of
peak DRAM bandwidth. This is the same structural fix, one element-width up.
- Export: add `pack_fp6_uint4` / `unpack_fp6_uint4` to `mx_formats.py` beside
  the p3 functions; keep the quark layout for the Tier-1 dequant path.
- Serving: a `mxfp6_linear_triton` / fused-MoE variant that reads uint32 words.
- **Honest call:** even fixed, MXFP6 at 6.4 bpp competes with FP8 (8 bpp,
  native fast kernel) and MXFP3 (3 bpp). Its niche is "need >4-bit fidelity on
  a sensitive layer but <8-bit size." Worth the p6_uint4 fix for completeness,
  but **NVFP4(+2:4) and MXFP3 are the higher-leverage serve paths** — matches
  Jason's "MXFP6 wasn't efficient" finding. Recommend: implement p6_uint4
  (small), but prioritize §1 and §3.

## 3. 2-bit and 1-bit formats (for very-large models on dual GB10)

For extreme avg-bit reduction on huge models, the allocator assigns 1–2 bit to
the **most robust** Linears only (KL-guarded), higher precision elsewhere.

**Element design (follows the codebase's "minifloat beats INT under an E8M0
octave scale" finding, _e2m0_codebook comment):**
- **1-bit — `BIN1` (sign + E8M0/per-group scale, BitNet-b1 style):** 2 codes
  {−1,+1}; the magnitude IS the group scale (optimal scale = group mean|w|).
  Pack 8 codes/byte. Unambiguous; implement now.
- **2-bit — needs the MSE sweep** (the open question, exactly as INT3 vs
  fp3_e2m0 was settled). Candidates to register + sweep on group-32 RTN with a
  pow2 E8M0 scale:
  - `INT2` uniform {−2,−1,0,1} (reuse `_rtn_uniform_int(w,2,g)`), and
  - `fp2_e1m1`-ish minifloat grids ({±1,±1.5} no-zero; {0,±1,+2} asym).
  Register both `MXFP2_*` (minifloat) and `INT2_*` (control), pick by measured
  group-32 MSE (CPU sweep, like the 3-bit study). Pack 4 codes/byte
  (or a `p2_uint4` = 16 codes/uint32 non-straddling, trivially coalesced).

**Serving:** clone the `vllm_patches/mxfp3` stack (dequant + `*_linear_triton`
+ `*_fused_moe_triton` + `compressed_tensors_w{2,1}a16_*` + install.py). 1–2
bit weight → BF16 dequant Tier-1 first (quality), packed Tier-2 next.

## 4. Implementation order (recommendation)

1. **§1 NVFP4 2:4-sparse** — highest leverage for the *current* goal (beat
   PrismaAURA speed+size). Start with `nvfp4bench` repro on the DGX post-quant.
2. **§3 codecs (1-bit BIN1 + 2-bit INT2/MXFP2) + tests** — CPU-testable now
   (this session, via the codec workstream); enables the allocator to explore
   1–2 bit; serving kernels + the 2-bit MSE sweep on the DGX later.
3. **§2 MXFP6 `p6_uint4`** — small, completeness; lower priority.

GPU compile/test gotcha for all kernels: `-gencode=arch=compute_121a,
code=sm_121a` (the `a` suffix), CUDA 13, on the GB10 — never on the NUC.
</content>
