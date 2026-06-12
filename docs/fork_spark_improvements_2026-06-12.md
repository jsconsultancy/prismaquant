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
