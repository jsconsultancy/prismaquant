# Plan: Chunked phase-1/2/3 for `incremental_probe` (remove the N×T memory wall)

**Status:** ✅ FULLY SHIPPED 2026-07-04 (v23 host-buffer + v24 memmap + v25 replay
chunking, all equivalence-tested). This doc is retained as the design record and
for the residual items in §0.5. Originally written 2026-07-04 after the 35B OOM
saga (3 probe OOMs incl. one host hang; see `backup_oom{1,2,3}_qwen35b-v32/`).

## 0.5 SHIPPED SUMMARY + residuals

| Piece | Env knob (default) | Verified |
|---|---|---|
| v23 phase-1 host buffers | `PROBE_ACT_HOST_BUFFER=1`, `PROBE_ACT_PIN_MAX_GB=32` | bit-exact (0.0, 197/197) |
| v24 memmap backing | `PROBE_ACT_MEMMAP_MIN_GB=48` (auto above) | bit-exact + loader test |
| v25 phase-3 replay chunking | `PROBE_REPLAY_CHUNK_SAMPLES=0` (off) | rank-identity 1.0; fp32 5.4e-7; bf16 1.1e-3 = accumulation rounding (fp32 discriminator proved noise, not bug) |

Wide-profile recipe (35B, 121 GB): `NSAMPLES=128 SEQLEN=4096 PROBE_REPLAY_CHUNK_SAMPLES=8`
(+ head-anchor/pad-short envs). Memmap engages automatically (~84 GiB acts).
**Residuals (small):** MTP/visual shard runners still full-batch (single-layer,
fine at any profile); autoscale still budgets phase-3 with full-N `per_layer_active`
(conservative — worst case it picks a smaller LPS than needed when chunking is on);
equivalence gate for bf16 runs is rank-identity + ≤~2e-3, NOT bit-exactness.

## 0. UPDATE 2026-07-04 — root cause found; the 64×2048 blocker is FIXED

Code reading (Fable 5) sharpened the diagnosis beyond §1's phase-level model:

- **The device-side killer was v22 "Fix E1"** in `_compute_global_precompute`:
  phase-1 retained EVERY per-layer boundary activation on device
  (`device_acts`, (L+1)·B·T·H total) and then allocated a same-sized transient
  at `torch.stack(device_acts).cpu()` — none of it accounted by the
  LayerCache/autoscale budget. At 64×2048 on the 35B: 21 GiB held + 21 GiB
  stack spike on top of an 87.8 GB LayerCache budget → the observed
  phase-1→2 boundary OOM. At 128×4096: 84 GiB held → host wedge.
- **§3's estimator question is RESOLVED — best case.** The Fisher is already
  per-token exact: the backward hooks compute `Σ_t gy_t²⊗x_t²` (see the
  "CORRECT empirical-Fisher" comment near `incremental_probe.py:1277`), so
  ANY batch chunking is mathematically additive. No estimator change ever.
- **Phase-2 is already batch-chunked** (chunked CE through lm_head).
- **SHIPPED (v23):** phase-1 now streams each boundary activation into a
  per-layer HOST buffer via an async side-stream copy (no forward stall,
  no device accumulation, no stack spike). Env `PROBE_ACT_HOST_BUFFER=0`
  restores the legacy path; `PROBE_ACT_PIN_MAX_GB` (default 32) bounds
  pinned allocation. Equivalence-tested on Qwen3-0.6B (h_trace parity,
  new vs legacy). **This alone unlocks 64×2048 on the 35B** (host cost
  ≈21 GiB of pageable/pinned RAM; device holds only the live hidden).

**What REMAINS from this plan (needed only for 128×4096-class profiles):**
1. Host-RAM bound: `activations_cpu` is (L+1)·B·T·H in RAM (84 GiB at
   128×4096) and is pickled into the precompute cache. Fix = back the
   buffers with a disk memmap (`torch.from_file`), write slices in phase-1,
   read slices in phase-3; skip pickling the tensors (cache = memmap file +
   meta). §4-§7 below still describe the test/rollout discipline.
2. Optional phase-3 replay chunking (§4 "Phase-3"): per-shard sample-chunk
   loop. Not needed at 64×2048 (per-layer active ≈6 GB); needed ≥128×4096.
3. Autoscale should account for whichever buffers remain device-side.

## 1. Problem

Probe memory scales with **N×T** (calibration samples × sequence length) because:
- **Phase-1** runs ONE full-model forward over the entire calibration batch and retains
  per-layer checkpointed activations for phase-2 (`hidden=(N,T,2048)` per retained point).
- **Phase-2** (loss+head backward) allocates gradients on top of everything phase-1 kept.
  Empirically the OOM fires at the **phase-1→phase-2 boundary** (sudden spike, not a ramp).
- **Phase-3** (per-shard reverse sweeps) is bounded by `per_layer_active ≈ N·T·width·act_mult`
  — at 128×4096 that was **25.5 GB per layer** (autoscale print), forcing `lps=1` and still tight.

Measured on Qwen3.6-35B-A3B (67 GB BF16) / 121 GB GB10:
| N×T | outcome |
|---|---|
| 128×4096 | **host hang** (UVM pressure wedged the kernel; hard reboot) |
| 128×2048 | emergency-stopped at 7 GB available mid-phase-1 |
| 64×2048 | phase-1 OK, **OOM-killed at phase-2 boundary** (inside `--memory=100g` cgroup) |
| 32×1024 | fits: phase-1 min 26 GB free, `vmhwm=14.9 GB`, LayerCache 48.6 GB resident |

Consequences of staying narrow (why we want width): per-expert Fisher coverage on a
256-expert MoE is ~1K tokens/expert at 32×1024 (mostly noise for rare experts);
decision-diverse calib rows number only ~4 of 32; long-horizon (tool_response → next
selection) signal is truncated at T=1024.

## 2. Goal / non-goals

**Goal:** probe any N×T on a 121 GB box by micro-batching the calibration through all
three phases, with memory bounded by `chunk_size` instead of N.
**Non-goals:** multi-GPU/TP support; changing the Fisher estimator (see §3 — unless
characterization forces a documented choice); touching cost/KL stages (they already
stream and their N×T knobs are separate).

## 3. ⚠️ CRITICAL design question ZERO — characterize the current estimator FIRST

The empirical Fisher diagonal is `H = Σ_i g_i²` (sum of per-sample squared grads).
`(Σ_i g_i)²` is NOT the same quantity. Everything hinges on what the current code does:

- If phase-2/3 do **one backward over the whole batch**, hooks see the batch-summed
  gradient and the current `H_trace` is effectively `(Σ g)²`-flavored. Chunking into k
  backwards then yields `Σ_k (Σ_chunk g)²` — a **different (finer, arguably better)
  estimator**. Not byte-equivalent; downstream allocations WILL differ.
- If the current code already does **per-sample or micro-batch backwards** internally,
  chunking at the same granularity is **exactly equivalent** and must be gated on a
  bit-equality test.

**Discovery procedure (do before writing any code):**
1. Read `prismaquant/sensitivity_probe.py` — `FisherAccumulator` (~lines 583–700 as of
   commit `ad562a4`; locate by class name, lines drift) — find where `.grad` (or hook
   grad tensors) are squared and summed. Count backward calls per shard in
   `incremental_probe.py` phase-3 (search `backward(`, `autograd.grad(`).
2. Decide per the matrix:
   - current = batch-single-backward → implement chunking with `chunk_size` as the NEW
     estimator granularity; document "estimator changes when chunking enabled"; gate on
     the A/B quality test (§6.3) instead of bit-equality.
   - current = per-sample/micro-batch → mirror that granularity inside chunks; gate on
     bit-equality (§6.2).
3. Also characterize **phase-2**: what are "resident stats collected" (log line) and are
   they additive across chunks?

## 4. Design

New env knobs (wire through `run-pipeline.sh` like NSAMPLES; defaults preserve today's
behavior byte-identically):
```
PROBE_CHUNK_SAMPLES=0     # 0 = legacy single-batch; else samples per micro-batch (e.g. 8)
```

### Phase-1 (global forward, activation collection)
- Wrap the existing forward in `for chunk in calib.split(PROBE_CHUNK_SAMPLES)`.
- Activation hooks: they append sampled input rows per Linear up to
  `ACTIVATION_ROWS_LIMIT`. Enforce the limit ACROSS chunks (running counter per Linear;
  first-k is fine — rows are already arbitrary sample picks). Verify the cache writer
  supports append (it should — disk-backed `--activation-cache-dir`).
- Free all chunk tensors (hidden states, checkpoint stack) before the next chunk
  (`del` + rely on allocator; do NOT call `empty_cache()` per chunk — slow).
- LayerCache stays resident across chunks (this is the whole win: model streams once,
  batch streams k times, model >> batch).

### Phase-2 (loss + head backward)
- Per chunk: forward-tail + backward; accumulate the resident stats additively.
- Zero grads between chunks (`model.zero_grad(set_to_none=True)`) — REQUIRED, else
  grads sum across chunks before squaring (silent estimator corruption).

### Phase-3 (per-shard reverse sweeps)
- Find how the shard gets its inputs (cached boundary activations per sample, or
  recompute from calib through frozen earlier layers). Chunk THAT loop the same way:
  within a shard, iterate chunks; keep the shard resident; accumulate `H_trace` and
  RouterTracker counts across chunks.
- RouterTracker: token counts and route-prob normalization are sums/ratios over all
  tokens — accumulate counts across chunks, normalize once at shard finalize
  (verify `finalize()` isn't called per-batch today).
- Autoscale: `per_layer_active` must use `min(N, PROBE_CHUNK_SAMPLES)·T` when chunking
  is on — this is what unlocks lps>1 and bigger N. Update
  `prismaquant/autoscale.py` accordingly (it currently derives act_bytes from N·T).

### Resume / artifacts
- Probe meta (`probe.pkl` meta dict) must record `chunk_samples` so a resume with a
  different value is refused (mirror the existing calibration-modality guard).

## 5. Invariants (do not break)
1. Default path (`PROBE_CHUNK_SAMPLES=0`) is byte-identical to today — the win settings
   and all published results remain reproducible.
2. `H_trace` finalization (incl. route-prob division) happens exactly once per Linear.
3. `ACTIVATION_ROWS_LIMIT` total is respected globally, not per chunk.
4. Multimodal path (`CALIBRATION_MODALITY=multimodal`) either supports chunking or
   fails fast with a clear message — no silent fallback.
5. Works inside the launch container (`--user`, mounts per `launch-template.sh`).

## 6. Test gates (all must pass before merge)
1. **Unit smoke:** gpt2 (in the DGX HF cache) — probe completes chunked (chunk=4,
   N=16, T=128) and legacy; artifacts load.
2. **Equivalence:** per §3 outcome — either bit-equality of `h_trace` per Linear
   (rtol=0) or, if the estimator changed, rank-correlation of per-Linear sensitivity
   between legacy and chunked ≥ 0.99 on gpt2 AND on one Qwen3.6-27B shard.
3. **A/B quality (only if estimator changed):** full 27B pipeline at win settings,
   chunked vs legacy at 32×1024 — final agentic score within noise (±3), measured KL
   frontier ordering unchanged.
4. **Memory:** 35B probe at 64×2048 chunk=8 completes with ≥25 GB min available and no
   watchdog trip (this is the config that OOM'd — the acceptance demo).
5. **Resume:** kill the chunked probe mid-shard, relaunch, verify reuse not restart.

## 7. Rollout
1. Land behind the env knob, default off. 2. 27B validation run (test 6.3 doubles as
the "27B rerun" control experiment — see below). 3. 35B wide run (64×2048, then
128×4096) with the mem-watchdog + `--memory=100g` guards still armed.

## 8. Context for the implementer
- Fork: `D:\Dev-Python Scripts\PrismaQuant` (branch `spark-improvements`), DGX rsync
  copy `/home/jason/prismaquant-fork` (NOT a git repo — edit on Windows or sync back).
- Key files: `prismaquant/incremental_probe.py` (~3.5k lines; ShardSchedule ~520-690,
  phase orchestration; MiniMax fast-MoE path 88-301 — do not regress it),
  `prismaquant/sensitivity_probe.py` (FisherAccumulator ~583-700, RouterTracker
  ~920-1006, route-prob division ~1535, `load_calibration` ~1629 — note the 2026-07-03
  env-gated window-anchor patch lives here), `prismaquant/autoscale.py`.
- Evidence of the failure mode: `~/dq-runs/backup_oom3_qwen35b-v32/logs/pipeline.log`
  (Killed at run-pipeline.sh:415), `backup_oom1` (the host-hang run).
- Run everything inside `ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest`; heavy steps
  detached; stop `vllm-server` first per running-prismaquant SKILL (dead-man pattern).
