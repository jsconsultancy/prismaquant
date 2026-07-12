# Hy3 HybridQuant — human redo runbook (298B offloaded MoE on one 121 GB Spark)
*Written 2026-07-12 by Claude (Opus 4.8) after the first end-to-end run. This is the "do it again by hand"
guide: every non-obvious step, why it exists, and the failure it prevents. Companion plan of record:
`HY3-HYBRIDQUANT-PLAN-20260712.md`. Recipe doctrine: `hybridquant-winning-formula.md` + skill
`quantizing-with-modelopt-hybridquant`. Competing artifact analysis: memory `rdtand-hy3-prismaquant-reference`.*

---
## 0. What this produces and why it's hard

**Target:** `tencent/Hy3` (Hunyuan-V3, `HYV3ForCausalLM`, 298.8B total / ~21B active, 80 layers, 192 experts
top-8 + 1 shared, MTP layer-80) → a HybridQuant NVFP4 artifact (~179 GB, ~4.79 bpp) that serves on 2×Spark
(PP=2). **The whole difficulty is memory:** 597.6 GB BF16 source, 179 GB quantized output, on a box with
**121 GB unified memory**. The model never fits — not to load, not to calibrate, not to export. Everything is
streamed/offloaded, and the two blind spots that bit us both came from validating on a *short* truncation that
fit in memory and never exercised the offload path. **Rule #1: validate memory on a TALL, disk-spilling
truncation, never a short one.**

**The recipe of record is `huggingface/hy_v3/ptq/w4a16_nvfp4_sharedbf16`** (NOT the all-NVFP4 variant): routed
experts NVFP4 (MSE fp8-scale sweep), attention FP8, **shared experts BF16** (forced — vLLM's HYV3 shared-expert
path can't load NVFP4-packed shared weights), lm_head NVFP4, KV FP8, MTP layer-80 BF16 (excluded).

---
## 1. The fork state you need (branch `hy3-hybridquant`)

All on the DGX at `~/Model-Optimizer` (base ModelOpt `9048d13`). Key commits, in order:
- **recipe family** `modelopt_recipes/huggingface/hy_v3/ptq/w4a16_nvfp4_sharedbf16.yaml` (+`.quant_cfg.yaml`)
- **loader** `examples/llm_ptq/example_utils.py`: envs `MODELOPT_GB10_MAX_MEMORY` (verbatim max_memory, bypasses
  the GB10 double-count of unified memory as GPU+CPU) and `MODELOPT_OFFLOAD_FOLDER`.
- **layerwise memory fixes** (`ccc8fd6`,`2a7ba15`,`8243be4`): (a) accelerate writeback made read-only
  (`writeback=False`) so disk-offloaded layers re-offload to meta without being promoted into a persistent
  in-RAM map; (b) `_free_calibrator_tensors` drops MSE-sweep FP32 tensors per layer (GPU leak);
  (c) `MODELOPT_LAYERWISE_CKPT_QUANT_ONLY` saves only quantizer amax (checkpoints 8.9→0.9 GB/layer);
  (d) lm_head calibrated via a residual weight-only pass (layerwise skips out-of-layer modules).
- **streaming export** (`7687caa`): `_export_transformers_checkpoint_streaming`, taken when
  `_model_is_disk_offloaded(model)` — the crux fix (§4).
- **pipeline** `phaseC-hy3.sh` (`c5446d3`): fresh-calibration pivot (§4), disk gates, deadman.
- **tools**: `prepack_hy3.py`, `build_truncated.py`, `fix_export_names.py`, `hybridquant-hy3.sh`, `router_stats.py`.

Backed up to NUC per dgx-code-backups (bundle under `/mnt/nuc-park/dgx-code-backup-*`).

---
## 2. Preflight (fail fast, before any GPU hours)

1. **USB link**: `for d in /sys/bus/usb/devices/*/idVendor; do [ "$(cat $d)" = 2d01 ] && cat "${d%idVendor}speed"; done`
   → must be **20000**. If **480**: physical replug required (firmware link-training bug; software bounces do
   NOT work — see memory `usb4-enclosure-usb2-fallback`). Remount: `sudo mount /dev/sda1 /mnt/usb2t`.
2. **Source present**: `/mnt/usb2t/hf/hub/models--tencent--Hy3` (99 shards + index, marker `HY3_DL_DONE`).
3. **Disk**: NVMe ≥ ~390 GB free (`~/dq-runs`); USB ≥ ~600 GB free (holds the packed checkpoint). NUC park for overflow.
4. **Image has hy_v3**: quant image `ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest` (transformers 5.12.1,
   native `transformers.models.hy_v3`); serve image `vllm-kvarn:sm121-5d36c05-g5fi2` (registers
   `HYV3ForCausalLM` + `HYV3MTPModel`).
5. **Recipe wildcard trap**: after pre-pack the experts are FUSED (`_QuantFusedExperts`,
   `gate_up_proj_weight_quantizers.N`). `*gate_proj*` does NOT match the fused `gate_up_proj` — the recipe uses
   `*up_proj*`/`*down_proj*` for experts and keeps `*gate_proj*` only for shared/dense/L0. Verify placement on
   the tiny fixture (`models--tiny-random--hy3`) with `hy3_quantizer_dump.py` before spending real hours.

---
## 3. The pipeline (what `phaseC-hy3.sh` does — 5 marker-guarded stages)

Run: `nohup bash ~/phaseC-hy3.sh > ~/hy3-phaseC/phaseC.log 2>&1 &`. Markers in `~/hy3-phaseC/`. Resumable:
a re-run skips any stage whose marker+output exist. Prod stays down through the run; deadman restores it at the end.

| Stage | What | Marker |
|---|---|---|
| **C1** | **Pre-pack** full Hy3 → `/mnt/usb2t/hy3-packed` — CPU-only, GPU-idle, streaming, fsync/shard. Fuses per-expert on-disk tensors `experts.K.{gate,up,down}_proj` into `gate_up_proj [E,2I,H]` + `down_proj [E,H,I]` matching `HYV3Experts`; MTP layer-80 experts stay per-expert; non-expert keys byte-identical. **Why:** without this, accelerate disk-offload repacks the per-expert layout into fused tensors AT LOAD and writes ~507 GB to the offload folder (won't fit NVMe, rewrites every attempt). Pre-packing makes offload pure-index (reads only). ~15–40 min at ~0.65 GB/s. | `PREPACK_DONE` |
| **C2** | **Offload-verify**: load packed model at caps `0=12GiB,cpu=6GiB` with an NVMe offload folder; assert **0** repacked `*.safetensors` written (pure index) and `get_inlined_mtp_prefixes(config)` → `model.layers.80`. Fail-fast before the multi-hour C3. | `OFFLOAD_VERIFY_DONE` |
| **C3** | **Quantize + streaming-export** in ONE process (fresh calibration — see §4). hf_ptq `--recipe w4a16_nvfp4_sharedbf16 --calib_size 256 --calib_seq 512`, envs `MODELOPT_GB10_MAX_MEMORY=0=12GiB,cpu=6GiB`, `MODELOPT_OFFLOAD_FOLDER=/work/hy3-offload` (NVMe), `MODELOPT_LAYERWISE_CKPT_QUANT_ONLY=1`, `MODELOPT_ROUTER_STATS_OUT=.../router_stats.json`, `--memory 100g` on the container. Deadman armed AFTER the container exists. Export → NVMe `~/dq-runs/quant-hy3-hq-v1`. ~2 h calib + ~2 h export. | `QUANT_DONE` |
| **C4** | **Serve-contract rename**: `sudo chown -R jason:jason` the export, then `fix_export_names.py` → `~/dq-runs/hy3-hq-v1-vllm`. Renames `e_score_correction_bias`→`expert_bias`, `shared_experts`→`shared_mlp` in weight keys + quant configs (modelopt emits mixed live/disk names; vLLM's HYV3 loader wants disk names). Reclaims the layerwise checkpoints first for disk headroom. | `RENAME_DONE` |
| **C5** | `verify_export.py` + `active_bytes.py` gates; hub hardlink `models--local--hy3-hq-v1`; second copy → `/mnt/usb2t/dq-runs/hy3-hq-v1-vllm` (never-only-copy); provenance; ledger; restore prod. | `PLACED` |

**Memory guards active throughout C3** (each phase's own protection, NOT a monitor — a userspace watchdog cannot
stop a kernel UVM livelock): per-layer memlog (host RSS + gpu_alloc + offload_state_dict), host-abort 100 GiB,
GPU-abort 95 GiB, caps 12/6, quant-only checkpoints. Target peak ≤ ~85 GB (of 121).

---
## 4. The hard-won fixes — why each exists (this is the "learnings")

These are the things a naive redo will get wrong. Every one was a real failure on the first run.

### 4a. Calibration memory — THREE compounding leaks (short model is blind)
Layerwise PTQ on a tall MoE leaked memory 3 ways at once; the 4-layer B2 gate fit under the caps → never spilled
to disk → saw none of them. On the full 80-layer run they OOM-killed at layer ~13. See memory
`modelopt-layerwise-oom-gb10` for the file:line detail. Fixes: (1) accelerate `writeback=False` (host RSS,
+6.9 GB/layer); (2) free MSE-calibrator FP32 sweep tensors per layer (GPU, +1.68 GB/layer — invisible to a
host-RSS guard, would UVM-reset ~layer 60); (3) quant-only checkpoints (disk, 8.9→0.9 GB/layer). **Lesson: guard
BOTH host RSS and GPU alloc, and measure the memory SLOPE on a tall/offloaded truncation.**

### 4b. Export — the meta-tensor false-tie (the big one)
For a disk-offloaded model every weight is on the `meta` device. The stock export stripped the offload hooks then
packed via `_process_quantized_modules`, but `fsdp2_aware_weight_update` is a **no-op for non-FSDP accelerate
models**, so nothing re-materialized weights — the export state_dict was 100% meta. `postprocess_state_dict`
dedups by `data_ptr()`, and **all meta tensors share `data_ptr()==0`**, so all 46,453 weights false-collapsed as
"tied to layer-1 q_proj", leaving empty shards, then `save_pretrained` died in `load_offloaded_parameter`
(hooks gone). **Fix:** `_export_transformers_checkpoint_streaming` (taken when `_model_is_disk_offloaded`):
group the model into ≤12 GiB units (decoder layer / embed / lm_head / MTP), materialize each group's **full
subtree** off meta via the same per-submodule context calibration uses — **including the excluded BF16 weights**
(router `mlp.gate`, layernorms, shared_experts, embeddings) — pack quantized modules in place, write safetensors
shards incrementally, then `to_empty` the group **back to meta** so residency stays flat, with a meta-write guard
that fails loud. Never builds a global state_dict; never invokes transformers' tied-weight/offload-reload path.
**Verified:** RSS flat ~11.7 GiB across all groups on a 16-layer offloaded twin (was 85 GB before).
rdtand's PrismaQuant does the same "render inline during streaming export" — independent confirmation this is THE
architecture for a 298B offloaded MoE.

### 4c. Don't resume — calibrate fresh in one process
Resuming from quant-only checkpoints calls `full_restore`, which materializes ALL layers' full BF16 weights into
RAM to re-apply amax (85 GB on 16 layers → ~597 GB on 80). It is a memory rabbit hole. `phaseC-hy3.sh` therefore
**wipes the layerwise checkpoints at C3 start** so calibration always runs fresh (start_layer=0 → full_restore is
a no-op), then streaming-exports the in-memory calibrated model in the same process. Re-doing ~2 h of calibration
is the right price for a bounded path.

### 4d. Pre-pack, don't offload-repack (C1, §3)
### 4e. shared experts BF16 + fix_export_names (C4, §3) — both forced by the vLLM HYV3 loader.

---
## 5. Manual redo — exact sequence

```bash
# 0. Preflight (§2). Confirm branch:
ssh dgx 'cd ~/Model-Optimizer && git checkout hy3-hybridquant && git log --oneline -1'

# 1. (once) tiny-fixture placement gate — cheap sanity that the recipe wildcards hit the right modules:
ssh dgx 'python3 ~/Model-Optimizer/examples/llm_ptq/hy3_quantizer_dump.py <tiny-hy3>'   # expect attn=FP8, experts/shared/lm_head=NVFP4, router/norms/embeds=none

# 2. Run the pipeline (does C1..C5). Edit the RUN_NAME / CALIB at the top of the script if changing arms:
ssh dgx 'nohup bash ~/phaseC-hy3.sh > ~/hy3-phaseC/phaseC.log 2>&1 &'

# 3. Watch markers (do NOT tail the container log continuously — it is huge with progress bars):
ssh dgx 'ls ~/hy3-phaseC/{PREPACK_DONE,OFFLOAD_VERIFY_DONE,QUANT_DONE,RENAME_DONE,PLACED,PHASEC_FAILED} 2>/dev/null'
ssh dgx 'grep -oE "committed layer [0-9]+" ~/hy3-phaseC/logs/c3-container.log | tail -1'   # calibration progress
ssh dgx 'grep "\[memlog\]" ~/hy3-phaseC/logs/c3-container.log | tail -1'                    # memory health (RSS flat, gpu_alloc, offload_state_dict=0)
ssh dgx 'grep "\[stream-export\]" ~/hy3-phaseC/logs/c3-container.log | tail -2'             # export progress (RSS must stay flat)
```

If a stage writes `PHASEC_FAILED`, read `~/hy3-phaseC/logs/c3-container.log` (filter out `it/s|%\|` progress
lines) + `sudo dmesg | grep -iE "killed process|oom"`. Re-run `phaseC-hy3.sh` — it resumes from the last good marker
(but C3 always re-calibrates fresh by design).

---
## 6. Our quality levers vs rdtand's GPTQ + Fisher knapsack

**What rdtand does (PrismaQuant 5.3bit):** batched **GPTQ** on every expert (Hessian-based per-weight error
compensation, rendered inline during streaming export) + a **Fisher knapsack** that allocates each tensor's
format by measured per-(tensor,format) error → protects a "sensitive remainder" at BF16. Lands at 5.28 bpp / 190 GB.

**What WE do (HybridQuant), and where our quality comes from:**
1. **MSE fp8-scale sweep** (`method: mse, fp8_scale_sweep: true`) — NVFP4 weight scales chosen by MSE over the
   dequant error, not amax. This is the PPL lever (proved 2.966 vs 3.014 code-PPL on the 35B).
2. **Use-case-matched calibration** — the task-quality lever (§7).
3. **Active-bytes placement** — protects the always-active path (attention FP8, shared/lm_head), which is a
   *speed* lever but also keeps the most-read tensors higher-precision.
4. Supporting: MTP kept BF16 (spec-decode multiplier), FP8 KV baked, modelopt_fp4 serve (supports quantized lm_head).

**The honest gap:** we do NOT do GPTQ error-compensation or Fisher allocation. MSE picks a per-tensor scale; GPTQ
additionally *propagates and compensates* the quantization error across the weight matrix using the activation
Hessian — generally higher fidelity per bit. Our counter-levers are: we're **leaner** (4.79 vs 5.28 bpp → faster
decode + smaller), we protect the read-hot path, and we match calibration to the task. **If validation shows our
quality trailing rdtand's, the escalation lever is GPTQ:** the fork's layerwise calibration already supports it
(`get_qdq_activations_from_prev_layer=True` runs GPTQ-style QDQ propagation between layers) — switch the recipe's
`method` to a GPTQ variant on the experts and re-run. That is the single highest-leverage quality knob we have not
yet pulled. (Fisher/knapsack allocation is the PrismaQuant/AURA track — deliberately not our path per Jason.)

---
## 7. Calibration: diverse-v4 for tool calls, and the Unsloth "bigger dataset" question

**Measured corpus comparison** (`calibration-datasets/`, 2026-07-12):

| corpus | rows | tool_call | `"parameters"` | `<tool` | assistant | character |
|---|---|---|---|---|---|---|
| **opencode-v1** (current arm) | 600 | **0** | **0** | 0 | 0 | pure code completion (def=1071) |
| diverse-v2 | 257 | 687 | 25 | 646 | 410 | agentic+chat |
| diverse-v3.2 | 257 | 1020 | 657 | 918 | 520 | tool-call-rich |
| **diverse-v4** | 257 | **1757** | **2189** | **1673** | **781** | **most tool-call/function-schema dense** |

**Answer: yes, diverse-v4 is the right calibration for tool calls** — it is by far the most function-calling/
JSON-schema dense corpus we have, whereas our current opencode-v1 has literally **zero** tool-call structure (it's
pure code completion). For an agentic model like Hy3, that is a direct task-match improvement.

**Bounded expectation (important):** under HybridQuant's MSE weight-sweep, the routed experts (95% of params) are
**calibration-independent** (scales come from the weight, not activations). Calibration mainly affects the **FP8
attention/KV amax** and the layerwise activation representativeness. So expect a *real but modest* tool-call gain
from calibration alone — the bigger tool-call lever would be GPTQ (§6, which IS activation/calibration-driven).
Still worth it: attention is always-active and structured tool-call generation stresses it.

**Unsloth's bigger dataset:** on our own controlled 3-way (memory `g5-3way-bench-findings-2026-07-11`), Unsloth's
NVFP4 scored teb 88 vs our HybridQuant 87 — **within the ±2 noise floor**, and we were **faster** (77.7 vs 69.9
tok/s decode). So their "slightly better" was not a decisive quality win on our harness, and their larger
calibration matters most to their activation-heavy method. For us, "more samples" helps the FP8 attention amax
with diminishing returns. **Recommended A/B (single variable each):** (i) opencode-v1 vs **diverse-v4** at
256×512; (ii) 256 vs **512** calib_size. Ship whichever wins the matched metric (tool-eval) *without* regressing
the general metric (general-PPL) — the overfit-guard rule.

**Mechanics for the A/B:** diverse-v4 is staged on the DGX at `~/dq-runs/calibration/diverse-v4.jsonl`
(sha `0cc0f6b0`). **Strip row 0** first (it's a `{"__manifest__":{"version":...}}` header with no `text` key;
rows 1–256 are `{"text":...}` and modelopt-ready). Run it as the challenger arm AFTER the opencode-v1 artifact
validates — controlled, one variable, same everything else. Do NOT switch the in-flight run's calibration
mid-stream; the disciplined comparison needs the opencode-v1 baseline first.

---
## 8. Validation (post-PLACED; needs 2×Spark for the real serve)
CPU preflight (config+tokenizer+processor load in g5fi2) → serve smoke on g5fi2 (`--quantization modelopt_fp4
--kv-cache-dtype fp8` — scales baked, NO `--calculate-kv-scales`; `--tool-call-parser hy_v3 --reasoning-parser
hy_v3`; PP=2 TP=1; `--enforce-eager` first; mem-util per plan D2; on 1-Spark smoke add `--max-num-seqs 1
--max-num-batched-tokens 2048`, envs `VLLM_USE_FLASHINFER_MOE_FP4=0` + `VLLM_DISABLED_KERNELS=FlashInferCutlassNvFp4LinearKernel`).
Quality: streamed BF16 reference PPL (no servable reference exists) + agentic tool-eval, prefix-cache OFF, temp 0,
n≥2 same-session + 1 fresh. MTP: `spec=none` for deterministic quality runs; MTP-on for perf (measure with direct
two-point wall-clock — llama-benchy under-counts MTP). MoE-backend A/B (MARLIN W4A16 vs FlashInfer-CUTLASS W4A4).
