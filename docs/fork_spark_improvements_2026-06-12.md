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
