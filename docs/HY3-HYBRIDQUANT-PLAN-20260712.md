# Hy3 HybridQuant plan — tencent/Hy3 (298.8B MoE) via ModelOpt fork on DGX Spark
*Written 2026-07-12 by Claude Fable 5, **rev 2 same day** after Jason's first review. PLAN ONLY —
nothing below runs until Jason signs off (§0). Companions: `hybridquant-winning-formula.md` (the recipe
doctrine), `MASTER-PLAN-20260705.md` §1/§3, skill `quantizing-with-modelopt-hybridquant`. The paused
PrismaAURA effort (hy3-aura-dv2) stays paused; its validated facts are mined here, its pipeline is NOT used.*

**Rev-2 changes (Jason 2026-07-12):** 2:4 sparsity DROPPED from the quant (no kernel support — old §6
replaced); replaced by a REAP-eligible low-bit-tier design note + free signal collection (§6); new
Unsloth-stack audit vs our measured 3-way bench (§6.4); decisions D1–D3 recorded as DECIDED (§8).

---
## §B2 RESULTS (2026-07-12, Opus-4.8, autonomous) — supersedes estimates below where they conflict

**Phase A + B1 + B2 all PASSED.** Fork branch `hy3-hybridquant` (commits `15eb362`→`caeac44`).

**The recipe of record is now `huggingface/hy_v3/ptq/w4a16_nvfp4_sharedbf16`** (NOT the all-NVFP4 variant).
Two serve-contract facts forced this, discovered by the g5fi2 load smoke on a truncated real-Hy3 build:
1. **Shared experts MUST be BF16.** vLLM's HYV3 shared expert (standalone `HYV3FeedForward` handed to
   `FusedMoE` as `shared_experts`) is not NVFP4-aware — it builds an unpacked linear and cannot load
   NVFP4-packed shared weights (dim error: start(0)+length(1536) > 768). BF16 shared = +2.2 GB, always
   active, only 1.49B → quality-positive, negligible size. Everything else unchanged (experts+attn+lm_head).
2. **Export needs a key-name rename post-step** (`examples/llm_ptq/fix_export_names.py`, committed).
   modelopt emits a MIX: quantized main layers use transformers-live names (`mlp.e_score_correction_bias`,
   `mlp.shared_experts.*`) while excluded MTP + per-expert experts use disk names. vLLM's HYV3 loader
   wants the DISK convention (`self.expert_bias`, `self.shared_mlp`). The script renames
   `e_score_correction_bias`→`expert_bias` and `shared_experts`→`shared_mlp` in both weight keys and quant
   configs. **This is a mandatory Phase-C post-export step** (chown container-written files first — a
   transient perm/temp issue appeared once). It produced the artifact that served.

**Serve smoke PASS** (g5fi2, truncated artifact): `Using 'MARLIN' NvFp4 MoE backend`;
`FlashInferFP8ScaledMMLinearKernel for ModelOptFp8LinearMethod`; FP8 KV; loaded + greedy-generated
(gibberish text expected from truncated weights — load+kernel+forward is what's tested).

**MTP exclusion CONFIRMED** (Phase-A couldn't verify): `Adding MTP layer to quantization_config ignore:
model.layers.4*`; `✓ Detected 593 MTP tensors under ['model.layers.4']`. **Pre-pack zero-repack CONFIRMED**:
experts load as `HYV3Experts … _QuantFusedExperts`, **peak RSS 23.83 GiB under the 48/24 GiB caps**
(OOM-safe-by-construction validated at real dims). lm_head NVFP4-static (Phase-A fix) holds.

**Pre-pack detail** (`prepack_hy3.py`): fuses MAIN layers [0,80) experts to `gate_up_proj [E,2I,H]`
(gate|up rows, not transposed) + `down_proj [E,H,I]` matching `HYV3Experts`; **MTP layer-80 experts stay
per-expert** (orphaned at calib → excluded → no benefit fusing, keeps export layout consistent). Non-expert
keys byte-identical.

**MEASURED timing** (resolves R5): ~55–70s per real 192-expert MoE layer (calib_32; expert weight-MSE
sweep is calib-size-independent, so calib_256 adds only ~15s/layer of forward-capture). **Phase-C projection:
pre-pack full ~15–40 min (~0.65 GB/s), calibration ~1.5–2 h (80 layers), export ~1–2.5 h → ~4–6 h total**,
single Spark, OOM-safe. Not the 12–30 h originally budgeted.

**Sizing update:** shared-BF16 makes the artifact **≈179 GB / ≈4.79 bpp** (was 177/4.74); serve fit and
the ~20–25 tok/s decode expectation are unchanged within rounding. R2/R3 (export-key + serve path) are
now RESOLVED, not open.

## §C PROGRESS (2026-07-12)
Pipeline `~/phaseC-hy3.sh` (marker stages C1 pre-pack → C2 offload-verify → C3 quant+export → C4
fix_export_names → C5 verify+place). C1 DONE (597.5 GB packed → USB, ~17 min), C2 DONE (`ok=0`, pure-index
at full scale), NUC fork-backup refreshed.

**C3 OOM-killed at layer ~13/80, root-caused + fixed + relaunched** (branch commits ccc8fd6/2a7ba15/55c86b7).
Three compounding per-layer memory leaks in ModelOpt's layerwise PTQ that the 4-layer B2 gate was structurally
blind to (it never spilled to the disk tier): (1) accelerate writeback promoting disk-offloaded layer weights
into a persistent in-memory map, +6.9 GB/layer host-RSS — this fired the OOM; (2) MSE calibrator FP32 sweep
tensors retained on all 192 per-expert quantizers per layer, +1.68 GB/layer GPU (latent, would UVM-reset
~layer 60 — invisible to a host-RSS guard); (3) full-BF16 layer checkpoints 8.9 GB/layer (disk, ~layer 40–55).
Fixes: read-only writeback (`writeback=False`), `_free_calibrator_tensors`, `MODELOPT_LAYERWISE_CKPT_QUANT_ONLY`,
unified-memory caps 48/24→12/6 GiB, plus a per-layer memory logger and host/GPU abort guards (100/95 GiB) so any
surprise fails clean instead of hard-resetting. A/B-verified flat on a 16-layer truncation; full relaunch
confirmed flat through layer 7 (~68–75 GB projected peak). **Lesson (see memory `modelopt-layerwise-oom-gb10`):
validate the memory SLOPE on a disk-spilling TALL truncation, and guard both host RSS and GPU alloc.**
Residual: export R1 still unproven at 80-layer scale; export-disk margin ~30 GB (prunable +95 GB via old
`next_inputs.pt`).
---

---
## 0. Sign-off gates (nothing GPU-touching happens before these)

| Gate | What it unlocks | Decision needed |
|---|---|---|
| **SIGN-OFF-1 — ✅ GRANTED (Jason, 2026-07-12, scope A–F)** | Phase A (authoring) + Phase B (dry-runs on tiny/truncated models, GPU-light) + Phase C/D (the real quant+export, 1-Spark-safe by construction) + E/F (reference PPL, placement). No serving. | — |
| **SIGN-OFF-2** | A future REAP-tier variant (sub-4 weight storage on REAP-eligible experts — §6.3; needs fork kernel work first) | After Phase-C router stats exist AND Jason green-lights the kernel project |
| **SIGN-OFF-3** | Any serve/bench (needs Spark-2 cabled + NCCL bring-up; nothing serves at all before this) | When 2×Spark exists |

Every run template in this doc carries the deadman/prod-restore line even though prod is currently
down by choice: `docker update --restart unless-stopped vllm-server && docker start vllm-server`.

---
## 1. Preflight — verified state (checked live 2026-07-12, not re-derived)

| Check | Result |
|---|---|
| USB4 enclosure link (vendor 2d01) | **20000 Mbps** ✅ (480 would mean physical replug needed) |
| Hy3 BF16 source | `/mnt/usb2t/hf/hub/models--tencent--Hy3` — 99 shards + index (100 safetensors files), `HY3_DL_DONE` present ✅ |
| Disk | local NVMe **555G free** / 916G; USB **1.1T free**; NUC park **252G free** ✅ |
| Box state | idle (no vllm-server, no pq-* containers), 118G avail ✅ |
| ModelOpt fork | `~/Model-Optimizer` @ `9048d13` (matches the 35B-prod toolkit `g9048d13b8`), working tree has 2 modified files (example_utils.py, unified_export_hf.py) — **provenance will flag DIRTY; commit or stash before the run** |
| Recipe family for hy_v3 | **NONE** — recipes exist for qwen3_5/qwen3_5_moe/gemma/…; no hunyuan/hy_v3 anywhere in the fork → recipe clone required (§3.1) |
| transformers in quant image (`eugr-nightly`) | **5.12.1, `transformers.models.hy_v3` present** ✅ (hy_v3 needs ≥5.6) |
| vLLM serve support in `vllm-kvarn:sm121-5d36c05-g5fi2` | **`HYV3ForCausalLM` AND `HYV3MTPModel` both registered** (vLLM 0.23.0+kvarn.5d36c05, transformers 5.12.1 in-image) ✅ |
| Layerwise/streaming calib in fork | **EXISTS**: `layerwise` algorithm option (`model_calib.layerwise_calibrate`, `utils/layerwise_calib.py`) — per-layer skip/run/capture, per-layer **checkpoint+resume**, `persistent_materialization` explicitly supports accelerate **disk-offloaded** models, `sync_moe_expert_amax` backfills cold-expert amax | 
| MTP handling in fork | `load_mtp_weights` supports the **inlined `model.layers.{N}` convention** (GLM-5.1/DeepSeek-V3) for N ∈ [num_hidden, num_hidden+num_nextn) — exactly Hy3's `model.layers.80` (593 tensors verified on disk). Excluded from quant + carried through export via `extra_state_dict` ✅ |
| Calibration sets | `opencode-v1.jsonl` (matched arm) + `diverse-v2.jsonl` / `diverse-v3.2-modelopt.jsonl` (general arm/guard) all present in `~/dq-runs/calibration/` ✅ |
| Tiny fixture | `models--tiny-random--hy3` in local hub (from the AURA de-risk work) ✅ |
| Shared expert naming on disk | `model.layers.N.mlp.shared_mlp.{gate,up,down}_proj.weight` — matched by the recipe's `*mlp*{gate,up,down}_proj*` wildcards; transformers live name is `mlp.shared_experts` (AURA profile finding) → export-key round-trip is a dry-run gate (§4 Phase B) |

**Still open at preflight (folded into Phase B gates):** whether `hf_ptq`'s load path can be capped for a
597.6 GB model (it currently double-counts unified memory — §4.1), and whether export's `save_pretrained`
streams shards on an offloaded model (§7 R1).

---
## 2. Model facts (trusted from prior verification; dimensions re-read from config today)

hidden 4096; 80 layers (layer 0 dense, intermediate 13312; layers 1–79 MoE); 192 experts top-8 +
1 shared (`moe_intermediate_size` 1536, sigmoid router + expert bias, route_norm, scaling 2.826);
attention 64Q/8KV × head_dim 128, qk_norm, **all 80 layers full attention** (no linear-attn — KV grows
with context, unlike the 397B hybrid); vocab 120,832 untied, `enable_lm_head_fp32`; ctx 262,144;
MTP = 1 next-token layer as appended `model.layers.80` (~3.8B, full decoder layer incl. own 192-expert MoE);
**on-disk experts PER-EXPERT NUMBERED** (`experts.K.gate_proj`, K=0..191) — transformers 5.12 repacks to
`HYV3Experts` packed `gate_up_proj`/`down_proj` at load; ModelOpt's fused-expert quantizers
(`gate_up_proj_weight_quantizers.N`) handle exactly this shape (same machinery as the 35B prod run).

Parameter ledger (computed from config, sums to 298.8B ✓):

| Class | Params | Read frequency |
|---|---|---|
| Routed experts (192 × 79 layers) | **286.3B (95.8%)** | 8/192 per token |
| Attention (80 layers) | 6.04B | every token |
| MTP layer 80 | ~3.8B | drafter (own top-8 routing) |
| Shared expert (79 layers) | 1.49B | every token |
| Embeddings + lm_head | 0.99B | lm_head every token |
| Dense L0 MLP + routers + norms | ~0.23B | every token |

---
## 3. Quant recipe

### 3.1 New recipe: `huggingface/hy_v3/ptq/w4a16_nvfp4_mse-fp8_attn-kv_fp8_cast.yaml`
Clone of the qwen3_5_moe recipe importing the same shared quant_cfg, minus the qwen-specific
linear-attn rules (no-ops on Hy3 anyway — keep the import structure but document). Placement:

| Target | Format | Wildcard (verify against live names in Phase B) | Rationale |
|---|---|---|---|
| Routed experts (gate_up/down) | **NVFP4 static, MSE fp8-scale sweep** | `*mlp*gate_proj*` / `*up_proj*` / `*down_proj*` weight quantizers (covers packed `gate_up_proj_weight_quantizers.N`) | 95.8% of params carry the 4-bit budget (active-bytes law) |
| Shared expert | NVFP4 static MSE | same wildcards (live `mlp.shared_experts.*`) | always-active but only 1.49B; 35B prod formula puts shared MLP at 4-bit |
| Dense layer-0 MLP | NVFP4 static MSE | same | tiny (0.16B) |
| Attention q/k/v/o | **FP8** (weights + input) | `*self_attn*` | always-active path ≥FP8 per formula |
| lm_head | **NVFP4 static MSE** *(decision D3, §8)* | `*lm_head*weight_quantizer` re-enable | formula default; modelopt path supports quantized lm_head |
| KV cache | **FP8 constant-amax, scales BAKED** | `kv_fp8_cast` unit | B4 lesson: baked scales, serve WITHOUT `--calculate-kv-scales` (that flag caused session variance) |
| MTP (`model.layers.80.*`) | **BF16, excluded** | runtime index-based exclusion via `load_mtp_weights` (name wildcard `*mtp*` won't match — the index path is the one that fires; assert its log line in Phase B) | protect drafter acceptance (1.5–1.9× decode multiplier); keep tensors in export |
| Embeddings, norms, router gates, expert_bias | BF16 excluded | `base_disable_all` + defaults (`*router*` covers `mlp.gate`; verify `e_score_correction_bias` stays out) | structurally fragile / byte-trivial |

Algorithm block: `method: mse, fp8_scale_sweep: true`, **`layerwise: {enable: true, checkpoint_dir: /work/hy3-lw-ckpt}`**
— layerwise is what makes a 597.6 GB input feasible on a 121 GB box (§4).

### 3.2 Calibration
- **Matched arm (primary): `opencode-v1.jsonl`** — Hy3's deployment target here is the same
  agentic/coding role as prod; the winning-formula lever 3 applies unchanged.
- Size: default **256×512**. With top-8/192 routing that averages ~5.5k tokens/expert/layer; cold experts
  that see zero tokens are backfilled by `sync_moe_expert_amax` (weight-only max fallback) — acceptable
  for v1, and the per-expert token histogram we record (§6.1) will tell us if a 512×512 rerun is warranted.
- Overfit guard at eval time: code-PPL (matched) + general-PPL (diverse-v2 held-out) — ship only if
  matched improves/holds and general holds (formula doctrine).
- A/B second arm (diverse-v3.2-modelopt) is OPTIONAL and deferred — each arm costs a full Phase-C run
  (~12–30 h); recommend shipping v1 on opencode-v1 (prod pedigree) and A/B-ing only if quality gates fail.

### 3.3 What we deliberately do NOT do
- No PrismaAURA/Fisher allocation (Jason's pipeline decision). The paused AURA run's `precomputed.pt`
  (24 GB Fisher precompute on USB) is mined read-only as a **robustness signal for 2:4 selection** (§6.2).
- No REAP/expert removal (precision-only changes, router untouched).
- No hand-rolled quant_cfg — the recipe file is authoritative (red-flag rule).

---
## 4. Memory & compute staging — OOM-safe by construction

**The wall:** 597.6 GB BF16 on a 121 GB unified-memory box. Nothing may ever hold the full model.
The two recent hard-resets were both "trust a userspace monitor" failures; this plan instead bounds
peak residency structurally in every phase. On GB10, free memory is judged from the framework's own
logging, never nvidia-smi.

### 4.1 Load path (the one fork patch this plan needs)
`hf_ptq`'s loader meta-inits, then `from_pretrained` with `infer_auto_device_map(max_memory)` —
on GB10 `get_max_memory()` reports GPU 121G **and** cpu ~121G, which are the SAME physical bytes
(double-count → guaranteed UVM livelock on a 597 GB load). Also `hybridquant.sh` exports
`MODELOPT_FORCE_GPU0_GIB=110` (all-on-GPU0) — must NOT be set for Hy3.

**Patch (small, in `example_utils.py`, gated behind an env like `MODELOPT_DISK_OFFLOAD_DIR`):**
explicit `max_memory = {0: "48GiB", "cpu": "24GiB"}` + `offload_folder` on **local NVMe**
(NOT USB) + `offload_state_dict=True`. Result: weights live on disk; accelerate hooks materialize
per-module; `persistent_materialization(layer)` (already in the fork, explicitly supports
accelerate-disk-offloaded models) keeps exactly ONE decoder layer resident per calibration step.
Worst-case resident set is bounded by construction (§4.3), not by a watchdog.

**PHASE-A FINDING (2026-07-12, resolved):** accelerate disk-offload **indexes** safetensors sources
(0 bytes copied) **except** tensors transformers repacks at load — and Hy3's per-expert-numbered disk
layout is repacked into fused 3-D `gate_up_proj`/`down_proj`, which DO get written to the offload
folder (~507 GB for real Hy3 at `0=48GiB,cpu=24GiB`). That write (a) can't fit NVMe alongside the
177 GB export, and (b) repeats on every resume-reload, colliding with the USB-writeback hard-reset RCA
([[gb10-uvm-oom-reboot]]) and R6. **DECISION — pre-pack (option b):** a one-time **GPU-idle, CPU-only,
streaming** rewrite of the checkpoint into fused-expert keys → USB (RCA-safe: no CUDA/UVM, `fsync` per
output shard so dirty pages stay bounded, USB link asserted at 20000 first). After pre-pack, offload is
**pure indexing** (per-layer materialization = one bounded ~7.4 GB READ, no writes → no dirty-writeback
RCA exposure, cheap resumes). Source (packed, ~597 GB) lives read-only on USB during the run; export
(177 GB) writes to NVMe. Pre-pack keeps all non-expert keys byte-identical (router `mlp.router.gate`,
`mlp.shared_mlp.*`, `mlp.expert_bias`, attn, MTP `model.layers.80.*`); only the per-expert experts fuse.
Gate (B2 pre-experiment): confirm transformers 5.12 loads the packed checkpoint with zero repack.
The pre-pack step becomes the first action of Phase C.

### 4.2 Phase plan, peak budgets, wall-clock, checkpoints

| Phase | What | Peak resident (budgeted) | Wall-clock | Checkpoint/resume |
|---|---|---|---|---|
| **A. Authoring** (Windows → scp; no GPU) | hy_v3 recipe yaml; `hybridquant-hy3.sh` driver variant (USB hub mount `-v /mnt/usb2t/hf/hub:...`, no FORCE_GPU0, offload env, layerwise ckpt dir, `--memory` cgroup cap on the container as belt-and-braces for CPU-side allocations); loader patch §4.1; router-stats hook §6.1 | n/a | ~0.5 day | git (fork branch), files |
| **B. Dry-run gates** (GPU-light) | (1) `tiny-random/hy3` e2e quant→export→**g5fi2 load smoke** (known limitation: tiny dims may be < NVFP4 group 16 — if export balks, pad fixture or accept quant-path-only coverage as AURA did); (2) **truncated real Hy3** (first 4 layers + embeds + lm_head, assembled from real shards, config `num_hidden_layers: 4`, ~30 GB) e2e incl. serve smoke at ≤0.6 util on 1 Spark. **Gates:** bounded-RSS profile during calib; MTP index-exclusion log line fires; export key names round-trip to disk convention (`shared_mlp`, expert layout) and vLLM loads them; verify_export format histogram | ≤ 40 GB | ~0.5–1 day | rerunnable at will |
| **C. Main calibration run** (detached, nohup, markers) | layerwise MSE+fp8-sweep over 80 layers: per step = 1 layer BF16 (~7.5 GB) + MTP held (~7.6 GB) + embeds (~1 GB) + activation cache 256×512×4096×2B×2 (~2.2 GB) + MSE sweep workspace (~5 GB) + CUDA ctx (~3 GB) | **≤ ~30 GB** (hard-capped ~48 GB via max_memory) | **~12–30 h** (dominated by MSE sweep over ~400 expert quantizers/layer; Phase-B extrapolates a real number) | **per-layer checkpoint** (`layerwise.checkpoint_dir` on NVMe) — resume from last completed layer after any interruption |
| **D. Export** (same container run) | per-module compress + sharded save (10 GB shards) to NVMe (~177 GB, 555 G free ✓); MTP carried via extra_state_dict | target ≤ 40 GB — **streaming save is gate R1**, proven in Phase B on the truncated model | ~3–6 h (read 597 GB @ ~1.2 GB/s + compress) | shards written incrementally; verify_export + active_bytes.py post-gates |
| **E. BF16 reference PPL** (optional, recommended; CPU+GPU light) | reuse the streamed forward to compute held-out code-PPL + general-PPL of **BF16 Hy3 itself** — the only quality reference obtainable anywhere (BF16 *and* FP8 Hy3 both exceed 2×Spark, so serving a reference is impossible) | ≤ ~20 GB | ~1–2 h per pass (one 597 GB streamed read per eval set) | stateless, rerunnable |
| **F. Artifact placement** | hub hardlink `models--local--hy3-hybridquant-nvfp4`; second copy → USB (never-only-copy rule); ledger + provenance.json (commit the fork first — tree currently DIRTY) | n/a | ~1 h | n/a |

Edge-of-memory hygiene before C and D: kill competing memory users, `sync && echo 3 > /proc/sys/vm/drop_caches`.
All long steps: detached with `*_DONE`/`*_FAILED` markers + full unfiltered logs to NVMe files; deadman armed
AFTER the container exists (July race lesson); working dir on NVMe, never USB.

### 4.3 Why this cannot livelock the box (the by-construction argument)
- No phase ever instantiates >1 decoder layer of real weights; the 597.6 GB lives on USB/offload store,
  touched through bounded windows.
- `max_memory` caps make accelerate REFUSE (clean Python error → FAIL marker → deadman restores prod)
  rather than swell into UVM reclaim.
- The activation cache is the only O(calib-set) buffer and is 2 GB, not 24 GB (contrast: the AURA
  render-stream crash was an unbounded render buffer on the same box).
- Every phase is resumable, so even a hard failure costs hours, not the run.

---
## 5. Sizing

### 5.1 2×Spark target artifact (Phase-1, no 2:4)

| Component | Format | GB |
|---|---|---|
| Routed experts 286.3B | NVFP4 @ 4.5 bpp measured (incl. block-16 FP8 scales) | **161.0** |
| Attention 6.04B | FP8 | 6.1 |
| MTP 3.8B | BF16 | 7.6 |
| Shared experts 1.49B | NVFP4 | 0.8 |
| Embeddings 0.495B | BF16 | 1.0 |
| lm_head 0.495B | NVFP4 (D3) | 0.3 |
| Dense L0 + routers + norms | NVFP4/BF16 | 0.3 |
| **Total** | **≈ 4.74 bpp overall** | **≈ 177 GB** |

**Serve fit (PP=2, TP=1 per node — keeps the validated single-GPU kernel paths and the ct-2:4 TP=1
constraint honored):** ~88.5 GB weights/node + KV (all-80-full-attention: 164 KB/token FP8 → 2.7 GB/node
@32K single-seq) + framework/activations ~6–8 GB → **~98 GB/node ≈ gpu-mem-util 0.80**.
This is dgx-prod-topology territory (102 GB idle-stable but thin) and **violates the ≤0.6 smoke cap —
decision D2 (§8)**. Bring-up is staged: weights-load only → 8K ctx → 32K, attended, drop_caches first,
`--enforce-eager` first (cudagraph after stability), load from local disk not USB.

**Decode expectation (set it now so nobody panics later):** active bytes/token ≈ attention 6.0 +
routed 8/192-share 8.4 + shared 0.8 + lm_head 0.3 + misc 0.3 ≈ **15.8 GB/token** → ~13 tok/s
bandwidth ceiling per the active-bytes law (PP does not add bandwidth for batch-1), × MTP 1.5–1.9 →
**~20–25 tok/s conc1**. That is what a 21B-active model costs; consistent with the 397B forum duo numbers (~22).

### 5.2 1-Spark (121 GB) stretch annex — what it would additionally require
Budget: ≤ ~95 GB total artifact (util ~0.78 + KV @8K) — already past the safe line, and the 07-10
livelock was a 0.85 serve on this exact box.
- Non-expert floor ≈ 16 GB (attn FP8 + MTP BF16 + embeds + shared) → experts must fit ~78 GB
  → **≤ 2.2 bpp average over 286.3B routed-expert params**. NVFP4 stores 4.5 bpp; W4A4 does NOT
  reduce storage (§6.2). Getting to ~2.2 bpp means a sub-4 WEIGHT format on most experts:
  2:4-sparse int4 (~2.3 bpp marlin_24-class) or 2/3-bit GPTQ-class — AND dropping the MTP tensors
  (−7.6 GB) or FP8-ing them (unvalidated for a drafter), and even then it lands ~90–98 GB.
- Blockers, in order: (1) **no sub-4 fused-MoE kernel of any kind exists on sm_121** (marlin_24 M1/M2
  shelved as not-needed-for-fit; GPTQ-Triton 2/3-bit is decode-slow); (2) near-blanket coverage
  contradicts the selective-robustness doctrine — quality risk uncharacterizable without a kernel to
  serve/bench it; (3) serve headroom sits exactly in the UVM-livelock band with nobody to reset the box.
- **Verdict: not a variant of this plan — a separate kernel-first project** (same project as the §6.3
  REAP tier, taken to near-100% coverage). Estimate: weeks, GPU-heavy, high risk.

---
## 6. REAP-eligible expert tiering + the Unsloth audit (rev 2 — replaces the old 2:4 section)

**Jason's rev-1 rulings:** 2:4 sparsity is DROPPED from the quant (no kernel support today). His
replacement idea: a low-bit tier (e.g. W4A4) on layers/experts that are REAP-eligible (cold experts
that soft-REAP would demote — precision-only, never removal). §6.1–6.3 design that honestly;
§6.4 audits the Unsloth-stack suggestions against our own measurements.

### 6.1 Usage + robustness signals — collected FREE during Phase C regardless
A small hook on each layer's router during calibration records the top-8 selection histogram →
`router_stats.json` (per-layer × per-expert token counts over the 131k calib tokens). Alongside it we
keep: (a) per-tensor MSE-sweep residual from Phase C (low residual = quantization-tolerant);
(b) expert-level Fisher/h_trace mined read-only from the paused AURA run's `precomputed.pt` (24 GB on
USB — validated profile work, Jason authorized mining). **REAP-eligible set = low-usage ∩
low-sensitivity**, with hard exclusions: layer 0, MoE layers 1–2 / 78–79, shared experts, attention,
embeddings, lm_head, MTP, router/bias. This costs near-zero and also audits calib coverage (§3.2).

### 6.2 The W4A4 clarification (why it is a SERVE-time lever, not a quant-time fit lever)
W4A4 vs W4A16 changes the **activation** format, not weight storage — an NVFP4 expert weighs 4.5 bpp
either way. So W4A4 buys **compute speed in compute-bound regimes** (prefill, high concurrency),
never fit, and batch-1 decode on GB10 is bandwidth-bound (kernel-invariant, proven 07-04). Crucially,
for a `modelopt_fp4` artifact this is a **backend choice at serve time on the SAME checkpoint**:
vLLM's FlashInfer-CUTLASS NVFP4 fused-MoE path quantizes activations to FP4 dynamically (W4A4
compute), while the MARLIN path runs W4A16. Both are validated in g5fi2 (Phase-4). **Plan action:**
nothing extra at quant time; the serve matrix (§9) A/Bs both MoE backends on Hy3. Per-expert *storage*
tiering (true "low bpp on REAP-eligible experts") still requires sub-4 weight formats inside fused-MoE
— §6.3.

### 6.3 REAP-tier variant (behind SIGN-OFF-2 — future work, not this artifact)
The fit/margin upgrade Jason's idea points at: demote the REAP-eligible set (bottom 25–30% usage) to
a sub-4 **weight** tier. Reality check, unchanged from the 2:4 analysis: vLLM's fused-MoE holds ONE
weight format for all experts of a layer — per-expert format mixing needs fork work — and **no sub-4
fused-MoE kernel exists on sm_121** (marlin_24 M1/M2 unbuilt; GPTQ-Triton 2/3-bit decode-slow;
ModelOpt export can't express sparse/mixed-expert layouts). So the REAP tier is a KVarN-fork kernel +
loader project (weeks), payoff ≈ 177 → ~140–150 GB (~0.64–0.68 util/node). The §6.1 signals collected
now are exactly its input, so nothing is lost by deferring. **DECIDED (D1): Phase-1 = pure dense-NVFP4
HybridQuant; REAP tier waits behind SIGN-OFF-2.**

### 6.4 Unsloth-stack audit (bot suggestions vs our measured evidence)
We ran this experiment already: the 2026-07-11 controlled 3-way on g5fi2 (same Qwen3.6-35B-A3B base,
AURA-dv2 vs HybridQuant vs Unsloth-NVFP4 fast/non-fast — memory `g5-3way-bench-findings-2026-07-11`).

| Bot claim | Our measurement | Adopt for Hy3? |
|---|---|---|
| "Marlin backend is a 2× performance trap; use FlashInfer/CUTLASS" | **Refuted on GB10**: HybridQuant on MARLIN W4A16 decoded c1 **77.7 tok/s vs Unsloth-fast 69.9** (FlashInfer path), equal-or-better accuracy (teb 87 vs 88, GPQA 0.78 vs 0.62). Batch-1 decode is bandwidth-bound; kernels can't beat ~210 GB/s ÷ active-bytes | No backend dogma; A/B both MoE backends on Hy3 in the serve matrix and keep the winner |
| `--moe-backend flashinfer_b12x` | **No gain** (±5% vs default): g5fi2's `auto` already selects the fast Blackwell FlashInfer path | Keep `moe_backend=auto` |
| cute-DSL / `nvidia-cutlass-dsl`, `CUTE_DSL_ARCH=sm_121a` | Arch-specific targeting is already how the g5 image is built (`TORCH_CUDA_ARCH_LIST=12.1a`, sm_121a kernels throughout); the 2.5× headline is B200/HBM compute-bound territory, not GB10 batch-1 decode | Already have the equivalent; no action |
| MTP spec decode (`method: mtp`) | **Confirmed, the one real win**: +13–50% decode measured direct two-point (hybrid +18% at nspec=2, accept-len 2.2–2.35); gain inversely scales with baseline speed — Hy3 at ~13 tok/s base sits at the HIGH end of the benefit curve | Already core to this plan (MTP kept BF16, spec-config in §9); try nspec=2 then 3 |
| "Apply to FP8/BF16 models for massive leap" | The leap on our box came from placement (active-bytes law) + MTP, not kernel swaps — AURA's BF16-heavy build was 2× slower for zero accuracy on the SAME image and kernels | The formula already encodes the real lesson |

Net: the Unsloth suggestions are either already in our stack, already measured as no-ops here, or
(MTP) already load-bearing in this plan. One genuinely useful carry-over: **A/B the MoE backend on
Hy3 specifically** (HYV3 FusedMoE is a new arch on this image — the 35B result should transfer but
gets verified, not assumed).

---
## 7. Risks & remaining open questions

| # | Risk | Mitigation / gate |
|---|---|---|
| R1 | `save_pretrained` on a disk-offloaded model may gather a full state_dict (177 GB quantized > RAM) | Phase-B truncated-model export is the gate; if it gathers, patch export to stream per-shard (fork work, bounded) |
| R2 | Export key-name round-trip: transformers live names (`shared_experts`, packed experts) vs disk convention (`shared_mlp`, per-expert) vs what vLLM's HYV3 loader expects | Phase-B gate: diff exported index against source index conventions; then g5fi2 load smoke on the truncated model |
| R3 | vLLM HYV3 + `modelopt_fp4` FusedMoE path never exercised together (35B precedent was qwen3_5_moe) | Same Phase-B serve smoke; g5fi2's NVFP4-MoE MARLIN path is arch-generic via FusedMoE; per-artifact flags per `KVarN/G5-LAUNCH-MATRIX.md`; 1-Spark smoke uses `--max-num-seqs 1 --max-num-batched-tokens 2048` (flashinfer autotune OOM cap) |
| R4 | `enable_lm_head_fp32`: quantized lm_head may fight vLLM's fp32-logits codepath, or cost quality on a 120k vocab | Decision D3; Phase-B smoke covers load; quality covered by PPL gate. Fallback = BF16 lm_head (+0.7 GB artifact, ~−0.5 tok/s ceiling) |
| R5 | MSE sweep wall-clock on 192-expert layers is extrapolated (12–30 h band), not measured | Phase-B truncated run yields $/layer; if >30 h projected, options: amax fallback for cold experts only, or accept |
| R6 | Source + offload store on USB: a replug/link-drop mid-run kills the run | Checkpoints+logs on NVMe → resume; link speed check in driver preamble; mmap-alternative in §4.1 removes the offload copy |
| R7 | Serve at ~0.80 util on 2×Spark vs the 0.6 safety doctrine (07-10 livelock was 0.85 on 1 Spark) | Decision D2; staged attended bring-up; PP=2 halves per-node exposure; capped max-model-len; enforce-eager first |
| R8 | No servable unquantized reference (BF16 597 GB and FP8 ~300 GB both exceed 2×Spark) → BF16 A/B debt like the >30B-class provisional-ship precedent | Phase-E streamed BF16 PPL gives matched+general reference anchors; agentic bench gates on internal noise doctrine (n≥2 same-session + fresh-session); log the debt explicitly |
| R9 | teb saturation at this class | Use HARDMODE (397B-class doctrine) |
| R10 | MTP spec-decode on Hy3 unproven (HYV3MTPModel registered but never served here); MTP also lossy at temp0 | Bench doctrine: `spec=none` for deterministic quality runs, MTP on for perf runs; measure acceptance with direct wall-clock two-point timing (llama-benchy under-counts MTP) |
| R11 | Fork tree DIRTY (2 modified files) → degraded provenance | Commit/stash to a `hy3-hybridquant` branch in Phase A; back up to NUC per dgx-code-backups |

---
## 8. Decisions — status after Jason's rev-1 review (2026-07-12)

- **D1 — expert tiering: DECIDED.** Phase-1 = pure dense-NVFP4 now; 2:4 dropped outright (no kernel);
  REAP-eligible sub-4 tier is future fork work behind SIGN-OFF-2 (§6.3). Signals collected in Phase C.
- **D2 — serve memory ceiling: DECIDED.** ~0.80 util/node on 2×Spark, staged + attended bring-up (§5.1).
- **D3 — lm_head: DECIDED.** NVFP4 per formula; automatic BF16 fallback if the Phase-B smoke or PPL gate fails.
- **D4 — proceed scope: OPEN.** Does SIGN-OFF-1 (rev 2) authorize Phases A–F (through export +
  reference PPL, all 1-Spark-safe, no serving), or A–B only first?

---
## 9. Run templates (for post-sign-off use; NOT run today)

**Driver:** `hybridquant-hy3.sh` = `hybridquant.sh` + these deltas: mount `-v /mnt/usb2t/hf/hub:/usb-hub:ro`;
snapshot resolution accepts the USB path; DROP `MODELOPT_FORCE_GPU0_GIB`; add `MODELOPT_DISK_OFFLOAD_DIR=/offload`
(USB) or mmap mode per Phase-B finding; add `--memory 100g` cgroup cap on the container; layerwise recipe;
disk gate against NVMe for the export (need ~190 G, have 555 G); USB link-speed assert (20000) in preamble;
prod-restore deadman unchanged: `docker update --restart unless-stopped vllm-server && docker start vllm-server`.

```bash
# Phase C+D (detached; markers ~/quant-hy3-hq-v1.{DONE,FAIL}; log ~/quant-hy3-hq-v1.log)
nohup bash ~/hybridquant-hy3.sh \
  /mnt/usb2t/hf/hub/models--tencent--Hy3/snapshots/<sha> hy3-hq-v1 \
  /work/calibration/opencode-v1.jsonl \
  huggingface/hy_v3/ptq/w4a16_nvfp4_mse-fp8_attn-kv_fp8_cast &
```

**Serve smoke (SIGN-OFF-3, 2×Spark, listed not executed):** g5fi2 image both nodes; PP=2 TP=1;
`--quantization modelopt_fp4 --kv-cache-dtype fp8` (NO --calculate-kv-scales — scales baked);
`--tool-call-parser hy_v3 --reasoning-parser hy_v3`; staged `--max-model-len 8192` → 32768;
`--enforce-eager` first; gpu-mem-util per D2; drop_caches first; weights from local disk;
deterministic quality runs with spec=none; perf runs with MTP spec-config (nspec=2 then 3) + direct
two-point wall-clock (llama-benchy under-counts MTP); **MoE-backend A/B on the same artifact**
(MARLIN W4A16 vs FlashInfer-CUTLASS W4A4 compute, keep `moe_backend=auto` as the default per the
07-11 verdict); teb HARDMODE, n≥2 same-session + 1 fresh; provenance-stamped; dashboard ingest per
bench-dashboard skill.
