# HybridQuant: the winning formula, fully documented (2026-07-04)

The production Qwen3.6-35B-A3B quant (`JasonW2025/Qwen3.6-35B-A3B-HybridQuant-NVFP4`,
private on HF) has survived every challenger through 2026-07-04. This doc records
exactly what it is, **why** it wins (measured, not assumed), and the repeatable
workflow to rebuild it or apply the formula to another model. Companion docs:
`quant-roadmap-sub4bit.md` (ongoing gap-closing vs this baseline),
`beating-quant-baseline-lessons.docx` (27B dense win).

## 1. Validated results (deterministic harness, n≥3)

| Metric | Value | Provenance |
|---|---|---|
| tool-eval-bench full-69 | **91 / 92 / 91** | 2026-07-03 + 2× 2026-07-04 re-baseline |
| tool_calls_bench | 16/16 | toolbench-both.sh |
| agentic_eval | 100/100 | ae_qwen35b_prod.json |
| decode conc1 (MTP on) | **92.3 / 90.4 tok/s** | probe.sh, 2× same-day |
| decode conc4 aggregate | ~211 tok/s | probe.sh |
| stored footprint | ~21.2 GiB (≈4.85 bpp-equiv) | safetensors offsets, complete files |
| active bytes/token | **~2.34 GiB** → ~90 tok/s BW ceiling | active_bytes.py — ceiling ≈ measured ✓ |
| known weak axis | Safety 81–88 (TC-60 sleeper injection) | base-model property; mitigate at framework |

## 2. Why it wins — the three levers (each independently verified)

### Lever 1: quantize the ALWAYS-ACTIVE path (the active-bytes law)
Decode on GB10 (~273 GB/s LPDDR5x, ~210 effective) is memory-bound:
`tok/s ≈ bandwidth / bytes-read-per-token`. On a MoE, per-token bytes =
always-active tensors (attention, dense, shared expert, lm_head — read EVERY
token) + routed experts × topk/n_experts (read 8/256 = 1/32 as often).
**Average bpp is a decoy** — placement across the read-frequency classes is
what sets speed. HybridQuant puts FP8 on attention/linear-attention and 4-bit
on MLP+lm_head → 2.34 GiB/token. The PrismaQuant challenger with IDENTICAL
expert bytes (16.88 GiB both) but BF16 always-active read 4.54 GiB/token and
decoded at 53-55 tok/s regardless of GEMM kernel (FlashInfer vs Marlin pin —
proven kernel-invariant 2026-07-04). Pre-flight ANY candidate with the
active-bytes math before benching it (script method in §5).

### Lever 2: MSE fp8-scale sweep calibration (vs NVIDIA's max)
The recipe's `method: mse, fp8_scale_sweep: true` picks NVFP4 static weight
scales by MSE sweep instead of amax. This was the PPL lever that beat the
generically-built NVIDIA release (held-out code-PPL 2.966 vs 3.014).

### Lever 3: use-case-matched calibration (OpenCodeInstruct)
Calibrating on high-test-score code/agentic samples (nvidia/OpenCodeInstruct,
`average_test_score ≥ 0.9`) instead of generic text was the task-quality
lever — matched to the deployment target (agentic + coding). Guard against
overfit with BOTH a matched metric (code-PPL) and a general metric
(general-PPL) plus the held-out agentic battery; the winner improved the
matched metric WITHOUT regressing the general one.

Supporting choices: **MTP head retained at BF16** (excluded from quant;
80-92% draft acceptance ≈ 1.7-1.9× decode multiplier), **FP8 KV cache**
(constant-amax cast), hardened tool-use chat template with thinking off,
modelopt-native export → vLLM's fast `modelopt_fp4` path with **no transcode**
(and modelopt supports a QUANTIZED lm_head, which vLLM's compressed-tensors
path does not — a structural advantage of this track for lm_head bytes).

## 3. The repeatable workflow (everything lives on the DGX)

| Piece | Path (DGX) |
|---|---|
| quant driver (generic, USE THIS) | `~/hybridquant.sh <MODEL> <RUN_NAME> [CALIB] [RECIPE]` (repo: `tools/hybridquant.sh`) |
| quant driver (June original, 35B-hardcoded) | `~/1-quantize-modelopt.sh [RUN_NAME] [CALIB]` |
| toolkit | `~/Model-Optimizer` (NVIDIA TensorRT Model-Optimizer, git-main; June ck `g9048d13b8`) |
| recipe | `modelopt_recipes/huggingface/qwen3_5_moe/ptq/w4a16_nvfp4_mse-fp8_attn-kv_fp8_cast.yaml` (PR #1620; quant_cfg shared with the `qwen3_5` dense variant) |
| calib builder | `~/build-opencode-calib.py <out.jsonl> [n=600] [min_score=0.9]` |
| full validation | `~/bakeoff.sh <hf-dir> <served-name> [quant]` (PPL+tools+throughput+vision+needle) |
| deterministic agentic bench | `~/bench/toolbench-both.sh` pattern / `~/bench/rebaseline-prod.sh` (2× full-69) |
| speed probe | `~/bench/probe.sh <port> <label>` |
| prod launch | `~/bench/launch_prod.sh`; ledger `~/MODELS-LEDGER.md` |

### Step-by-step rebuild
1. **Calibration** (needs network, BEFORE the offline quant):
   `python3 build-opencode-calib.py ~/dq-runs/calibration/opencode-v1.jsonl 600 0.9`
   — streams nvidia/OpenCodeInstruct, keeps high-test-score samples, writes
   `{"text": ...}` lines (modelopt's jsonl loader key).
2. **Quantize** (nohup'd; stops prod, arms an INDEPENDENT deadman that
   restores prod when the quant container exits — arm AFTER the container
   exists, the July dead-man race lesson):
   `nohup bash 1-quantize-modelopt.sh mse-opencode /work/calibration/opencode-v1.jsonl &`
   Internals: official `examples/llm_ptq/hf_ptq.py` with `--recipe` (recipe is
   authoritative — never hand-roll quant_cfg), `--calib_size 256 --calib_seq 512
   --batch_size 1`, env `MODELOPT_FORCE_GPU0_GIB=110`, `TORCH_CUDA_ARCH_LIST=12.1a`.
   Output → `~/dq-runs/qwen35b-modelopt-<RUN>` + hub hardlink placement.
   Markers: `~/quant35b-<RUN>.DONE/.FAIL`.
3. **A/B the calibration arm**: run the same command with the generic arm
   (`mse` + diverse-v1-text.jsonl), then `ppl-ab.sh` + the agentic battery on
   both. Ship the arm that wins the matched metric without regressing general.
4. **Validate** (gates, in order):
   - `bakeoff.sh` battery: held-out PPL, 6-case tools, conc 1→32 + MTP
     acceptance ≥60%, vision sanity, needle.
   - Deterministic agentic recipe (prefix-cache OFF, temp 0, thinking off,
     solo): **≥2 full-69 runs** — single runs and single-category deltas are
     noise (±1 scenario floor; K Safety flapped 88→81→73/73→81/88 across serve
     sessions of byte-identical weights; suspect `--calculate-kv-scales`
     session variance).
   - **Active-bytes pre-flight** (§5): compute GiB/token from the export;
     ceiling = 210/GiB. If it can't beat the incumbent's ceiling, don't bench.
5. **Ship**: hub hardlink → serve via `launch_prod.sh` flags
   (`--quantization modelopt_fp4 --kv-cache-dtype fp8 --calculate-kv-scales`,
   MTP spec-config, tool parser, thinking off) → append `MODELS-LEDGER.md` →
   update the HF model card with verified n≥3 numbers (card: commit 8560fd1).
   Promotion is Jason's decision.

## 4. Generalizing to another model (the checklist)

1. **Recipe availability**: `modelopt_recipes/huggingface/<model_type>/ptq/` —
   the MSE+FP8-attn family exists for `qwen3_5`, `qwen3_5_moe`; for a new
   model_type, clone the nearest recipe and adjust `exclude_modules`
   (keep: `mtp*`/draft heads, conv1d, tiny low-rank gating like `in_proj_a/b`,
   norms, embeddings — everything structurally fragile or byte-trivial).
2. **Active-bytes budget FIRST**: classify the checkpoint's tensors
   (always-active vs routed-expert vs head), compute GiB/token at candidate
   formats, pick placement to hit the bandwidth ceiling you need. For dense
   models everything is always-active — bpp ≈ speed and the MoE trap vanishes.
3. **Calibration**: build a use-case-matched set (code/agentic → OpenCodeInstruct
   pattern; other targets → match accordingly); always keep a general-metric
   overfit guard in the eval.
4. **Keep the speculative head** unquantized and excluded; verify acceptance
   ≥60% post-quant (it multiplies the bandwidth ceiling).
5. **Eval doctrine**: n≥2 full runs per candidate per serve session, identical
   serve recipe for every contender, per-category swings ≤2 scenarios = noise.
6. **Serving path**: prefer the toolkit-native path (modelopt→`modelopt_fp4`)
   over transcoding; check head-quantization support per path (ct rejects
   quantized ParallelLMHead; modelopt doesn't).

## 5. Active-bytes pre-flight (the 5-minute check that would have saved 3 days)

Read stored tensor bytes straight from safetensors headers (8-byte length +
JSON header; `data_offsets` per tensor — packed fp4/fp8/scales all counted at
true footprint). Classify: `.experts.` → routed (multiply by topk/n_experts);
`mtp` → drafter; `lm_head` → always (read fully every token); else → always.
`ceiling ≈ 210 GB/s ÷ GiB-per-token`. Validated: prod predicted 90, measured 92;
challenger predicted 46, measured 53-55 (MTP adds its multiplier to both).
Reference implementation: **`tools/active_bytes.py`** (this repo; also on the
DGX at `/tmp/active_bytes.py`). Usage:
`python3 tools/active_bytes.py <prod_snapshot_dir> <candidate_dir>`.

**Measurement trap (burned 2026-07-04):** hub-cache snapshots can be
INCOMPLETE (a missing 9.4 GB shard produced a wrong 12.5 GiB prod figure and
a retracted analysis). Always verify shard count against
`model.safetensors.index.json` before measuring.

## 6. Current challenger status (so this doc ages honestly)

PrismaQuant v3.2@4.87 ties prod on quality within ~2.7 pts (n=5 vs n=3) but
loses speed and size purely on always-active BF16. The `fp8aa` ratchet
iteration (FP8 on the 240 BF16 always-active/shared entries + lm_head attempt)
is the live test of whether PrismaQuant's Fisher expert-placement plus
HybridQuant's active-path policy beats HybridQuant outright. Whatever wins,
the formula in §2 is the standard any challenger must meet.
