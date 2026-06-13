# Fork: Spark stability + streaming-render improvements (2026-06-12)

Branch `spark-improvements`. Evaluated and developed against a production
35B-A3B run on a DGX Spark (GB10, 121 GB unified memory). Full CPU test
suite: **596 passed** (568 upstream + 28 new pinning tests), run in the
known-good eugr-nightly container.

## Production post-mortem that motivated the fork

A full pipeline run (Qwen3.6-35B-A3B fine-tune, 72 GB BF16, 26 shards,
`COST_MODE=production-render-score`, `SELECTION_MODE=validated-surrogate`)
failed at stage 2b after the probe (2.5 h) and cost stages completed
cleanly in streaming mode:

```
Loading weights:  82%|████████▏ | 566/693 ...
run-pipeline.sh: line 495:  471 Killed  python3 -m prismaquant.build_production_cache ...
```

`build_production_cache` materializes the entire model via
`from_pretrained` (the "staging" is a symlink farm — not the cause). On a
121 GB host with ~8 GB of co-resident services, the kernel OOM-killer
fired at ~82 % of the weight load, six minutes in. The same full-load
pattern exists in `build_rtn_cache` and `production_recache`. This
violates AGENTS.md rule 1/2 (GPU-bound, streaming, fail-fast) and the
README's "no full-model load is ever required" claim for large models.

## Changes

1. **Memory preflight (fail-fast)** — `prismaquant/memory_preflight.py`,
   wired into `build_production_cache`, `build_rtn_cache`,
   `production_recache`. Estimates peak load bytes (safetensors bytes ×
   1.12 + 8 GiB) vs `MemAvailable` and refuses in <1 s with concrete
   remediations. Escape hatch: `PRISMAQUANT_SKIP_MEMORY_PREFLIGHT=1`.

2. **Streamed production render** (the structural fix) —
   `incremental_measure_quant_cost --render-path production` gains
   `--render-save-dir`: every non-BF16 rendered Linear is persisted as a
   production-cache `.pt` entry **with export-faithful joint NVFP4
   fused-sibling globals** (score-only runs keep the historical
   per-Linear-global contract bit-for-bit), plus `render_manifest.json`
   and fused-group-unified `activation_max_abs.json` sidecars.
   `prismaquant/assemble_production_cache.py` folds the dir into the
   standard `ProductionWeightCache` pickle with zero model load.
   Save-mode shards carry distinct reuse metadata so score-only shard
   pickles cannot satisfy a save-mode resume.

3. **`COST_MODE=production-render-stream`** — `run-pipeline.sh` wiring:
   cost stage renders + saves; allocator consumes the production-render
   scores directly (no 2b/2c full-load stages); the validated-surrogate
   frontier cache is assembled from the saved entries. End-to-end, the
   pipeline through export no longer materializes the model. Opt-in per
   the design guidelines; existing modes are byte-identical.

4. **Calibration builder robustness** — `tools/build_diverse_calibration.py`
   consumes fallback sources after a partial primary exhausts (observed:
   a small FLORES mirror filled 20/52 multilingual rows and the build
   died with fallbacks never attempted). Pinned `facebook/xnli` added as
   high-volume multilingual backstop (last, preserving upstream mix).

5. **LAYERS_PER_SHARD operator visibility** —
   `autoscale.layers_per_shard_options()` + formatter; the probe prints a
   per-candidate table (sweeps, per-shard memory, fits-budget, auto pick
   starred) on every run so the choice is deliberate, with
   `LAYERS_PER_SHARD=<n>` override acknowledged against the auto pick.

6. **Tokenizer correctness** — `prismaquant/tokenizer_loading.py` routes
   all 6 calibration tokenizer loads through one helper that applies
   transformers≥5 `fix_mistral_regex=True` (Qwen3.x tokenizers load with
   a wrong pre-tokenization regex otherwise), with graceful fallback on
   older environments.

7. **Pipeline portability** — dangling `DATASET` paths fail in <1 s with
   build/named-id remediations (default pointed at a dev-box-only file).

8. **Docs truth** — README support matrix: INT4/INT8 marked
   research-only (no served-metadata reconciliation path; matches
   `audit_findings.md` Finding 3 / `audit_questions.md` Q1), and the
   large-source streaming mode documented.

## Open items (acknowledged, not yet closed in this fork)

- `exportable_to_vllm` flag on `FormatSpec` + allocator menu gate
  (audit Q1) — README now tells the truth, but the registry still
  permits research formats in menus.
- First-sweep disk-load stalls in the probe (observed `load=46.9s` on the
  first layer of each reverse sweep) — the v20 cache-policy design
  (deterministic mark-done eviction, value-aware retention) remains
  design-only upstream.
- `validate_native_export` / `validate_quantized_model` are referenced by
  the README pipeline diagram but not run by `run-pipeline.sh`.
- Upstream-acknowledged: DSv4 expert projection names, MXFP8_E5M2 serving
  status, FP8_SOURCE scale-convention variants (handover docs).

## MXFP6 Tier-1 serving bridge (added 2026-06-12, second session)

PrismaQuant MXFP6 exports are now loadable by vLLM end-to-end:

1. **Export path** — `MXFP6_E3M2`/`MXFP6_E2M3` native compressed-tensors
   export: quark `Pack_fp6` byte layout (4 fp6 codes → 3 bytes), uint8 E8M0
   group-32 scales via the shared `_mx_base_exponent_from_amax` fallback rule,
   schemes `mxfp6-{e3m2,e2m3}-pack-quantized` (variant carried in the
   per-group format string). RTN math is operation-identical to the registry
   renderer, so stored bytes dequantize to exactly what render scoring
   measured. Also FIXED the fp6 registry codebooks: exp==0 codes are
   subnormals in the consumer decode; the old codebooks treated them as
   normals (values like 0.15625 that the served grid cannot represent).
2. **Pinning** — byte-exact against amd-quark 0.11.2 verbatim `Pack_fp6`
   pack/unpack and a vLLM `mxfp6_utils.dequant_mxfp6`-style reference dequant
   (max|diff| = 0.0); quark golden vectors checked into the suite. Note:
   amd-quark itself is unimportable under torch 2.11
   (`torch.ao.quantization.pt2e` removed), so vLLM's own quark-backed MXFP6
   path could never run in the eugr image — hence the self-contained bridge.
3. **vLLM patch** (`vllm_patches/mxfp6/`) — `CompressedTensorsW6A16Mxfp6`
   scheme (load packed + scales, dequant once to BF16 in
   `process_weights_after_loading`, `F.linear`), `_is_mxfp6` dispatch in
   `compressed_tensors.py` via anchor-verified installer; derived image
   `dgx-vllm-eugr-nightly-mxfp6:latest` (COPY-only layering).
4. **E2E smoke (2026-06-12)** — Qwen/Qwen3.5-0.8B through the full pipeline
   (`FORMATS=MXFP6_E3M2,BF16`, `COST_MODE=production-render-stream`,
   `SELECTION_MODE=surrogate`, TARGET_BITS=6.5): 147 Linears exported as
   MXFP6_E3M2. Served on :8083 in the derived image
   (`--quantization compressed-tensors`): clean load, coherent greedy decode
   (capital-of-France, counting/colors), throughput 124.1 / 432.4 / 897.8
   tok/s @ concurrency 1/4/8 (BF16-class, as designed). Negative control:
   the same artifact in the UNPATCHED eugr image fails with
   `NotImplementedError: No compressed-tensors compatible scheme was found`.
5. **Gate** — `exportable_to_vllm=True` for both MXFP6 variants
   (TIER1_RESEARCH_SERVING in the gate test). PERFORMANCE HONESTY: the
   bridge dequantizes to BF16 at load — memory residency and throughput
   equal the BF16 model. Research serving only; not a production default
   until a CUTLASS fp6 GEMM lands.

Operational note: the first smoke attempt ran beside the live prod stack
(22 GB available) and the probe's autoscaler over-trusted that headroom —
the box hit memory exhaustion and needed a reboot. Rule reaffirmed: ALWAYS
use the documented prod stop + dead-man + full-headroom procedure for
pipeline runs, regardless of model size.

### Qwopus3.6-35B-A3B MXFP6 results (closing the bridge evaluation)

Full-scale run through the bridge (third attempt; two real defects found
and fixed on the way: the vllm_packed_moe profile whitelist required the
new `vllm_packed_moe_mxfp6` profile, and the build-cache coverage gate
needed the a06e91f visual exemption):

- Artifact: 31 GB @ 6.300 bpp achieved (target 6.4) — 78 expert groups
  MXFP6_E2M3, 2 MXFP8_E4M3, 2 BF16, visual NVFP4, MTP BF16.
- Bench (derived image, kv fp8, MTP k=3): **tools 6/6, MTP acceptance
  69.7%, TPS 48.4/81.9/132.0** @ conc 1/4/8.
- Same-day baselines: PQ-5.06 → tools 6/6, MTP 67.2%, 65.0/152.3/251.2;
  BF16 → 49.5/88.2/128.3.
- Reading: at +1.24 bpp over PQ-5.06, MXFP6_E2M3 experts track the BF16
  model more closely (MTP acceptance +2.5 pts, the highest of any
  artifact measured on this stack) while running at BF16 speed through
  the Tier-1 dequant. Memory residency is the cost: BF16-sized at serve.
- Ops: the first serve attempt died to worker OOM from int64 dequant
  transients — fixed by the chunked int32 bit-decode (f8e4f65); serve
  with gpu-mem-util ≤ 0.78 on the 121 GB box.
- Open follow-up (proposed, not yet run): production-shape menu
  `NVFP4,MXFP6_E2M3,MXFP8_E4M3,BF16` at TARGET_BITS=5.06 — lets MXFP6
  displace MXFP8 as the escalation tier at parity bpp with the shipped
  artifact; probe + all render caches already exist, so it is an
  allocator+recache+export-only run.

### p506mix: MXFP6 as the escalation tier (final bridge result)

Production-shape menu `NVFP4,MXFP6_E2M3,MXFP8_E4M3,BF16` at
TARGET_BITS=5.06 (warm-cache rerun, ~40 min): the allocator displaced
MXFP8 entirely — final mix NVFP4 ×168 + MXFP6_E2M3 ×22 + BF16 ×2 at
**4.981 bpp** (26 GB). Bench: tools 6/6, MTP 67.8%,
TPS 57.9/128.9/187.8.

Four-way picture (same harness, same day, kv fp8 + MTP k=3):

| artifact | bpp | tools | MTP acc | TPS 1/4/8 |
|---|---|---|---|---|
| BF16 source        | 16    | 6/6 | —      | 49.5/88.2/128.3 |
| PQ-5.06 (shipped)  | 5.06  | 6/6 | 67.2%  | 65.0/152.3/251.2 |
| p506mix (new)      | 4.981 | 6/6 | 67.8%  | 57.9/128.9/187.8 |
| MXFP6-pure 6.3     | 6.30  | 6/6 | 69.7%  | 48.4/81.9/132.0  |

Conclusions: (1) fp6 E2M3 dominates fp8 E4M3 as the per-Linear
escalation format on measured error — at the 5-bpp point the allocator
never picks MXFP8 when MXFP6 is on the menu; (2) acceptance scales with
expert precision (67.2 → 67.8 → 69.7); (3) the remaining TPS gap on
MXFP6-bearing artifacts is purely the Tier-1 dequant (BF16 GEMMs on the
fp6 share) and closes when a CUTLASS fp6 GEMM lands upstream.

## MXFP6 Tier-2: Triton inline-dequant serving (added 2026-06-12, third session)

Closes the Tier-1 "BF16 residency" cost: behind `PRISMAQUANT_MXFP6_TIER2=1`
the FusedMoE experts stay PACKED on the GPU (quark `Pack_fp6` bytes + uint8
E8M0 scales, ~6.5 bpp) and are dequantized inline in Triton fused-MoE
kernels (`vllm_patches/mxfp6/mxfp6_fused_moe_triton.py`, JIT only — no AOT
builds; derived image stays COPY-only). Tier-1 remains the default and the
dense-Linear path.

1. **Kernel** — adapted from vLLM's `fused_moe_kernel_gptq_awq` (the
   int4/int8 W-A16 template): the on-disk 3-byte/4-code packing is kept
   verbatim in GPU memory (fork option (a) — no repack, exact 6.25+0.25
   bpp); code `k` is gathered from bytes `(3k)//4` and a clamped neighbor,
   shifted by `(6k)%8`; the fp6 minifloat decode is fused with the E8M0
   scale into one exact power-of-two scaling (`sign * mant *
   2**(max(e,1)-bias-m_bits+scale_byte-127)`), so the in-kernel B operand
   is bit-identical to Tier-1's dequant. Orchestration mirrors
   `fused_experts_impl` (moe_align_block_size → GEMM1 → silu_and_mul →
   GEMM2 → moe_sum); wna16-style block configs.
2. **Wiring** — `CompressedTensorsW6A16Mxfp6MoEMethod` keeps packed params
   in `process_weights_after_loading` and overrides `apply` to
   `fused_experts_mxfp6`; with `moe_kernel=None` the layer treats it like
   vLLM's WNA16 MoE method, so `maybe_make_prepare_finalize` /
   `is_monolithic` / `apply_monolithic` are pinned for that path (DP/EP
   prepare-finalize explicitly unsupported; single-GPU serving).
3. **Pinning** — CPU: `dequant_mxfp6_bytegather` (pure-torch twin of the
   kernel's gather/decode) bit-exact vs the reference dequant, including a
   full 64-code × 4-sub-position × scale-byte sweep; installer
   `COPY_SPECS` + env-gate wiring pinned. Suite: **627 passed** (621
   prior + 6 new). GPU (derived image, `tier2_gpu_check.py`): fp32
   identity-GEMM makes the kernel's inline dequant directly comparable —
   **bit-exact** vs `dequant_mxfp6` across variants/configs/uneven-K/
   multi-expert routing; end-to-end `fused_experts_mxfp6` within 2-5e-3
   rel-L2 of the Tier-1 serve math (bf16 accumulation order).
4. **Results** (same harness: candidate-bench-mxfp6-tier2.sh, kv fp8,
   MTP k=3; CUDA graphs FULL_AND_PIECEWISE captured cleanly):

| artifact | tier | resident | tools | MTP acc | TPS 1/4/8 |
|---|---|---|---|---|---|
| MXFP6-pure 6.3 | Tier-1 | ~72 GiB (BF16) | 6/6 | 69.7% | 48.4/81.9/132.0 |
| MXFP6-pure 6.3 | Tier-2 untuned | 30.1 GiB | 6/6 | 68.5% | 50.0/96.1/149.4 |
| MXFP6-pure 6.3 | **Tier-2 tuned** | **30.1 GiB** | 6/6 | 69.1% | **51.0/104.9/157.5** |
| p506mix 4.981  | Tier-1 | ~31 GiB | 6/6 | 67.8% | 57.9/128.9/187.8 |
| p506mix 4.981  | Tier-2 untuned | 25.2 GiB | 6/6 | 68.9% | 59.3/135.4/200.1 |
| p506mix 4.981  | **Tier-2 tuned** | **25.2 GiB** | 6/6 | 68.3% | **58.7/135.8/211.1** |
| PQ-5.06 native (ref) | — | ~22 GiB | 6/6 | 67.2% | 65.0/152.3/251.2 |

Reading: Tier-2 strictly dominates Tier-1 — faster at every concurrency
(pure artifact: +5/+28/+19% after tuning) while serving the pure-fp6 35B
at 30 GiB instead of ~72 (KV pool grows 47.5 GiB at util 0.7). Quality
unchanged (tools 6/6 everywhere; MTP acceptance 68.3-69.8 across all
Tier-2 runs = run noise around the Tier-1 values; weight math is
bit-identical). Success-gate check vs PQ-5.06 native on p506mix, tuned:
conc 1 −9.7%, conc 4 −10.8% (inside the ~15% target), conc 8 −16.0%
(borderline; was −25.2% Tier-1, −20.3% untuned).

**Block-config tuning (2026-06-13)** — `tier2_config_sweep.py` at the real
shapes (E=256, H=2048, I=512, top_k=8): with 256 experts the per-expert
token counts stay small, so the 16-row M tile wastes far less
moe_align padding than the wna16-derived 64-row tile (−17% kernel time at
M=128/256 — the conc-8 MTP-decode regime), and >4096-token prefill chunks
want a fat 128x64x64 GROUP_SIZE_M=8 8-warp tile (−18% at M=16384). One
sweep winner was rejected by serving: the M<=16 BN32/BK64 tile (~1%
kernel-level, within noise) cost −7% conc-1 TPS in CUDA-graph decode —
heuristic keeps BN64/BK32 for all M<=256. Remaining conc-8 gap is the
Triton bf16-dot + inline-decode cost on the fp6 share; the Tier-3 native
path (below) is the answer, not further block tuning.

## MXFP6 Tier-3: native SM121 block-scaled grouped GEMM (2026-06-13)

`PRISMAQUANT_MXFP6_TIER3=1` adds a W6A8 path: prefill chunks above
`PRISMAQUANT_MXFP6_TIER3_MIN_TOKENS` (default 2048) run the fp6 experts
through `mma.kind::mxf8f6f4.block_scale` tensor cores via a CUTLASS
grouped mixed GEMM (A = activations quantized on the fly to MXFP8 e4m3 +
ue8m0; B = the SAME quark-packed fp6 bytes Tier-2 serves — quark
`Pack_fp6` is bit-identical to CUTLASS's dense 6-bit subbyte packing,
pinned by an exact identity probe). Decode and CUDA-graph-captured
batches stay on the bit-exact Tier-2 W6A16 path. First AOT artifact in
the project (sm_121a wheel, two-stage Dockerfile; authorized
2026-06-13). Components: `vllm_patches/mxfp6/tier3/tier3_ext.cu`
(grouped GEMM + device-side per-expert arg fill, no host sync),
`mxfp6_tier3_moe.py` (routing/swizzle helpers CPU-pinned by the suite +
the fused W6A8 forward), spike
`tier3/spike_grouped_mixed_mxfp8_mxfp6_bf16.cu` (M1: Passed at 45-109
TFLOPS across MoE shapes incl. ragged groups).

Results (full table + reading in
`docs/mxfp6_tier3_landscape_2026-06-12.md`): quality holds (tools 6/6
both artifacts; MTP 68.5/68.0 = in band — W6A8 prefill does not dent
acceptance); pure-fp6 conc-8 TPS **162.9 vs 157.5 Tier-2 (+3.4%)** with
faster prefill; p506mix parity-to-−4.6% (eager orchestration overheads
offset the ~4x GEMM win at 22/192 fp6 layers — optimization runway
documented). Residency cost: swizzled scales only (+0.26/+0.91 GiB).
Suite 631 passed.

## MXFP6 kernel squeeze + dense generalization (2026-06-13)

Measurement-driven optimization pass (GB10 diagnostics drove every choice):

1. **codes8 load layout (the win that mattered)** — a load-path roofline
   found the compact 3-byte/4-code gather runs at **6% of DRAM bandwidth**
   vs **104%** for a contiguous load; the decode ALU adds only 5%. So the
   B-load, not the decode, was the Tier-2 ceiling. Fix: repack at load to
   one uint8 per code (codes8, 8.25 bpp), giving a single coalesced kernel
   load — bit-identical W6A16, 1.4–1.84× faster MoE kernel / 1.7× dense.
   Default Tier-2 layout (`PRISMAQUANT_MXFP6_TIER2_COMPACT=1` forces the
   compact gather). codes8 and Tier-3 are non-overlapping modes.
2. **split-K + block sweep** — autotune recovered up to 2.77× single-stream
   on the long-K GEMM (idle-SM fill); folded into the M-keyed config.
3. **Dense Linear path (generality)** — `mxfp6_linear_triton.py` brings
   Tier-2 codes8 to DENSE models (Qwen3.6-27B etc.), whose fp6 lands in
   plain Linears, not experts. Validated bit-exact vs Tier-1 at
   Qwen-27B-class shapes; **1.5× faster than BF16 `F.linear` at decode, 2×
   less memory**. Dense Tier-3 (wrap CUTLASS 79c single GEMM) is the
   documented next step for the compute-bound regime. Full tier×layer
   matrix in `docs/mxfp6_serving_matrix.md`.
4. **Honest end-to-end** — despite 1.4–1.84× faster kernels, serving decode
   TPS moved only +5% (p506mix conc-1) / flat (pure-fp6): at 256 experts ×
   top-k 8 the fp6 GEMM is a small slice of decode, which is bound by
   attention/KV + per-layer launch overhead + the eager (unfused) MoE
   orchestration. The remaining gap vs native fp8 is orchestration fusion,
   not GEMM bandwidth — logged, not chased blindly.

Production: p506mix moved to **Tier-2 codes8** (best conc-16 = 314 tok/s,
beats Tier-3 56/79/134/194/293 and packed 58/87/133/204/309; tools 6/6,
MTP 67.6%). Suite 635. Full report + chart:
`docs/p506mix_conc16_bench_report_2026-06-13.md`.
