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

## 1.6 2026-07-10 GO — execution plan (Jason)

**Decision:** proceed with the NVFP4_2of4 stack. Requirements: hardware-accelerated
fastpath whenever remotely possible; support at BOTH locations — **PrismaAURA**
(the quantizer/allocator inside unified PrismaQuant) and **vLLM + custom stacks**
(serving). This **conditionally supersedes** the 2026-07-04 "2:4 is a dead end"
verdict in `quant-roadmap-sub4bit.md`: that verdict was decode-shaped (byte-ratio
ceiling consumed by overhead); this GO re-targets the win at **prefill/batch +
footprint** and fixes the overheads. The verdict is retired ONLY if the Phase-3
gate passes; if the gate fails, it stands and the stack re-archives.

**Hardware truth table for 2:4 on sm_121a (researched 2026-07-10, sources in
`docs/sparsity_2of4_vllm_spark_findings_2026-07-02.md` + PTX ISA 9.3 §9.7.15.6.3,
CUTLASS ≥3.9, cuSPARSELt ≥0.8, SlideSparse arXiv 2603.05232):**

| Precision | PTX `mma.sp` | CUTLASS SM120 kernel | cuSPARSELt SM12.1 | Verdict |
|---|---|---|---|---|
| FP16/BF16 | yes (sm_80+) | **none** (SM120 sparse = f8f6f4 + block-scaled only) | yes, GB10-immature (~0.5× collapse at large M, eager-only) | **do not build** — 1.78× decode ceiling but dominated by simply quantizing (dense FP8 = 2× fewer bytes, near-lossless) |
| INT8 | yes (sm_80+) | **none** | yes | do not build (same argument, 1.6× ceiling) |
| FP8 / MXFP8 | yes (`kind::f8f6f4` / `mxf8f6f4`, sm_120a/f) | **yes** — `sm120_blockscaled_sparse_mma_tma` (ex. 80a mxfp8→bf16) | yes (FP8-out gap in standard path) | **optional post-gate tier** (~5–5.5 bpp, 1.6× decode ceiling, measured 1.2–1.4× prefill) — Phase 4 |
| NVFP4 | yes (`kind::mxf4nvf4`, **arch-locked sm_120a/121a**) | **yes — ours** (2.0× peak proven, relerr 0) | exists but a regression on GB10 (0.73–0.78× large-M) | **the GO format** |

**Phase 0 — upstream sync (prereq: trustworthy robust-layer pinning).**
FF `main` → `origin/main` (9b27cd8, ~120 commits, clean FF); merge into
`spark-improvements` (conflict hotspots: `export_native_compressed.py` ours +656
vs theirs +976, `format_registry.py`, `incremental_probe.py`); then cherry-pick
from `origin/claude/fix-issues-4-6` (unmerged upstream): `d7d3e2c` (packed-MoE
Fisher `h_trace` sum-then-square 5–50× inflation fix — **load-bearing for 2:4
pinning**), `7d45bb4` (KL scope/pairing + kneedle floor), `7191a7b` (solver
under-charge, inf-MSE priority inversion, per-expert-slice NV globals),
`f0f80ec` (perturbed-X reservoir), `6f5760c` (all-zero-expert calib), `8588036`
(M6 default objective → `h_trace*weight_mse`, −50% KL served A/B),
`833b6b5`+`d392af9` (`input_global_scale` serve-time knob), `ed44077` (fla
device priming). `6648c08` (M19 export scale-rule) last — hardest conflict.
Upstream has ZERO 2:4 work; our stack stays unique. DSv4 expert-names item:
already present locally (`unpacked_expert_projection_names`).

**Phase 1 — serving fastpath completion (vLLM/custom-stack side).**
**Serving-home decision (Jason, 2026-07-10): consolidate custom fastpaths into
the KVarN fork.** Since KVarN is being finished anyway, `nvfp4_2of4` + the
MXFP6 tiers (Tier-2 codes8 decode / Tier-3 CUTLASS W6A8 prefill) become
first-class schemes in the KVarN fork + image — ONE custom stack instead of
the separate derived images (`dgx-vllm-eugr-nvfp4-2of4`, `-nightly-mxfp6`).
Shape-dispatched fastpath: decode-M → codes8 / sparse GEMM; prefill-shaped M →
Tier-3 / sparse 2:4. That integration runs in its OWN session (MASTER-PLAN G5);
items 1–4 below must land here first (the KVarN port consumes the committed
STEP6 state, not the dirty tree).
**SHIPPED 2026-07-10 (MASTER-PLAN G5 DONE):** the consolidation landed — one
image `vllm-kvarn:sm121-5d36c05-g5` (fork branch `g5-serving-home`, commits
`a1cf265` + `5d36c05`; STEP6 = `a73dae0`) is now the single custom-stack home
for MXFP6 Tier-2/3 + nvfp4_2of4 + KVarN-KV + ModelOpt/AURA. The separate derived
images (`dgx-vllm-eugr-nvfp4-2of4`, `-nightly-mxfp6`) are DELETED. All families
validated served (`dgx:~/g5-validate/RESULTS.md`); serve flags/envs in
`KVarN/G5-LAUNCH-MATRIX.md`. Follow-up: the image's default FlashInfer NVFP4
fused-MoE is broken (needs `VLLM_USE_FLASHINFER_MOE_FP4=0`); cudagraph serving
still unvalidated.
Audit 2026-07-10: the scheme is already a true no-fallback fastpath (every shape
→ sparse CUTLASS GEMM; compression fully offline; STEP6 custom-op work is
capture-safe and drops the output transpose). Remaining:
1. Update the stale diagnostics to the no-transpose layout
   (`gpu_test_nvfp4_2of4.py:81,141`, `export_nvfp4_2of4.py:105` still assume
   `[N_out, M_tok]`), THEN commit the STEP6 work. (S)
2. K-divisibility guard: scheme checks K%16
   (`compressed_tensors_w4a4_2of4_nvfp4.py:57,138`) but the kernel needs K%32
   (`nvfp4_2of4_ext.cu:738`); align the guard and declare the physical SF
   vector 32 in the ct config (currently `group_size:16`). (S)
3. Fix the red test `test_sparse_nvfp4.py::test_format_registered_and_budgeted`
   (asserts `exportable_to_vllm is False`; registry says True). (S)
4. Kill per-forward host overhead: cache `std::getenv` (`nvfp4_2of4_ext.cu:317`)
   and the per-shape CUTLASS plan — `can_implement`/`get_workspace_size`/
   `initialize` re-run every call (`:346-358`). (S–M)
5. Validate cudagraph capture + torch.compile fullgraph in a REAL vLLM decode
   loop (currently untested beyond microbench). (M)
6. Profile-then-decide: fuse the separate activation-quant launch into the GEMM;
   trim the two input `.contiguous()`+bf16-cast copies (`scheme:182,86`). (M–L)
Non-goals: TP sharding (unsupported by construction — forbid 2:4 layers under
TP; single-Spark target); M=1 pad-to-TOK_ALIGN=8 (inherent).

**Phase 2 — PrismaAURA support (quantizer side).**
Audit: export/registry/canonicalize plumbing is complete and layout-matched;
manual pinning works via layer_config; but the "KL-guard" exists ONLY in
comments, 2:4 is not in the default FORMATS ladder, MoE experts are blocked by
the profile allow-list (dense Linears only — correct for now), and the
weight-MSE surrogate systematically OVER-predicts 2:4 damage (zeroing 50% of
weights) so the DP pre-filters 2:4 before measured KL can rescue it.
1. Implement the KL-guard for real: sensitivity-directed placement — candidate
   set = bottom-K% by `h_trace × mean-sq-weight` ∩ profile-legal dense Linears;
   first-class knob (`PIN_2OF4=auto:<pct>` or explicit layer_config list). (M)
2. Fix the surrogate bias: route 2:4 candidates straight to the measured-KL
   frontier (bypass the weight-MSE pre-filter), or calibrate a 2:4-specific
   correction. (M–L)
3. Add NVFP4_2of4 to the spark-profile FORMATS ladder; refresh the stale
   registry comments (`format_registry.py:696,707` still say exportable=False /
   "KL-guards"). (S)
4. Pin-set sizing by binary search with measured tool-eval (surrogate ranks,
   MEASUREMENT decides — evaluating-quantized-models rule).
Note: "2:4 on robust layers avoids sparse retraining" is the design thesis
(Neural Magic retrained because they pruned EVERY layer); it is unproven here
until Phase 3 — treat as hypothesis, not fact.

**Phase 3 — THE GATE (AGENTS.md rule 4; retires or re-affirms the 7/04 verdict).**
Twin export on 27B/35B (identical allocation ± pinned 2:4 set) → serve BOTH with
the `dgx-vllm-eugr-nvfp4-2of4` image → llama-benchy prefill/decode ladder conc
1–16 + teb/TCB under the deterministic harness (prefix-cache OFF, temp 0, solo,
n≥2 same-session + 1 fresh, provenance-stamped). **Accept:** prefill/batch
≥1.5×, decode ≥1.0× (non-regressing), tool-eval within the noise band, size
≤0.9×. **Fail → the 2026-07-04 dead-end verdict stands, the stack re-archives,
stop investing.**

**Phase 4 — optional post-gate extensions.**
- FP8/MXFP8_2of4 tier via `sm120_blockscaled_sparse` (CUTLASS ex. 80a):
  registry+codec+export S–M (the `sparsity_keep`/`meta_bits_per_param`
  machinery generalizes), new kernel instantiation L (the `.cu` hardcodes
  `nv_float4_t`). Only if Phase 3 passes AND the allocator shows demand for a
  ~5 bpp sparse tier.
- **BF16_2of4 / INT8_2of4: REJECTED** (no CUTLASS SM120 path, cuSPARSELt
  GB10-immature, dominated by dense-FP8 quality-per-byte).
- 397B fused-MoE 2:4 (MASTER-PLAN M1–M3, marlin_24-int4 flavor) stays a
  SEPARATE optional track (S3 headroom only; §G fit-verdict unchanged).
- **Joint weight + KV-cache allocation (KVarN × AURA, research):** extend the
  probe/DP to assign per-layer KV formats (KVarN presets, e.g. k4v2_g128)
  jointly with weight formats under one memory budget. Requires an
  activation/KV-perturbation sensitivity signal the probe doesn't produce
  today. Most valuable at 256K+ context on full-attention models; near-zero
  value on hybrid-attn 397B at 32K (KV ≈ 0.5 GB total). Post-gate; adopted
  from the external-bot AURA review (its one strategically-aligned idea).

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
