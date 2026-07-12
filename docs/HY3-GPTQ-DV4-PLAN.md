# Hy3 HybridQuant — GPTQ + diverse-v4 build (v4, the tool-call A/B challenger)

*Written 2026-07-12 by Claude (Opus 4.8). **PLAN ONLY — nothing GPU-touching runs until Jason signs off (§9).**
This is the challenger to the just-completed **v1** (opencode-v1 calibration, MSE). Companions:
`HY3-HYBRIDQUANT-PLAN-20260712.md` (v1 plan of record), `HY3-HYBRIDQUANT-RUNBOOK.md` (the human-redo runbook +
every hard-won fix), `hybridquant-winning-formula.md` (recipe doctrine), skill
`quantizing-with-modelopt-hybridquant`, memories `hy3-hybridquant-plan-20260712`,
`modelopt-layerwise-oom-gb10`, `rdtand-hy3-prismaquant-reference`.*

---

## 0. What this build tests (one sentence)

Does **GPTQ Hessian error-compensation** on top of the MSE scale-search, calibrated on the **tool-call-dense
diverse-v4** corpus, improve **agentic tool-eval** over v1 (opencode-v1 + MSE) — enough to ship v4 as the tool arm?

**Why this is not a duplicate of v1** (decided by Jason, not re-litigated): under the W4A16 **MSE** recipe the
routed experts (95.8 % of params) are calibration-**independent** (pure-weight MSE sweep, no expert input
quantizer, KV constant-amax). So an MSE + diverse-v4 build would differ from v1 only in the FP8 attention input
amax — within noise, pointless. **GPTQ's Hessian error-comp is activation/calibration-driven across ALL weights**,
so diverse-v4's measured tool-call density (99 code / 80 prose / 77 tool rows; `"parameters"`≈2189 vs opencode's 0;
100 % novel vs v2) actually **moves the artifact**. GPTQ is also the single highest-leverage quality knob not yet
pulled, and the best lever specifically for tool-calls.

---

## 1. Preflight — verified live 2026-07-12 (read-only; not re-derived)

| Check | Result | Note |
|---|---|---|
| Box state | **idle**, GPU-free (only open-webui / dgx-dashboard / litellm-postgres up), 118 G avail, load ~1 | v1 done: `PLACED` marker Jul 12 18:38 |
| Fork branch | `hy3-hybridquant` @ **`a71f9c5`** ("hy_v3 GPTQ escalation variant … UNVALIDATED"), **tree CLEAN** | provenance won't flag dirty |
| **GPTQ recipe** | `…/hy_v3/ptq/w4a16_nvfp4_sharedbf16_gptq.yaml` present (2163 B) | stacked list form; imports parent `w4a16_nvfp4_sharedbf16.quant_cfg` — **no `_gptq.quant_cfg.yaml` of its own** (see R-nit §7) |
| v4 pipeline | `~/phaseC-hy3-v4.sh` (22.7 KB), **`bash -n` OK** | copy of the proven v1 `phaseC-hy3.sh`; config confirmed below |
| v4 calibration | `~/dq-runs/calibration/diverse-v4-modelopt.jsonl` — **256 rows**, row 0 = `{"text":…}` (manifest already stripped) | modelopt-ready |
| Packed source | `/mnt/usb2t/hy3-packed` — **557 G**, 90 shards | calibration-independent; **reused as-is** (no re-pack) |
| v1 artifact | NVMe `~/dq-runs/hy3-hq-v1-vllm` **167 G** (+ hub hardlink `models--local--hy3-hq-v1`, **2 links**) + USB copy `/mnt/usb2t/dq-runs/hy3-hq-v1-vllm` **167 G** | USB copy is a **separate inode** → survives an NVMe delete |
| Pre-pack markers (v1 dir) | `~/hy3-phaseC/{PREPACK_DONE, OFFLOAD_VERIFY_DONE, PLACED}` all present | copy the first two into the v4 dir so C1/C2 skip |
| v4 dir | `~/hy3-phaseC-v4` does **not** exist yet | expected |
| Tiny fixture | `~/.cache/huggingface/hub/models--tiny-random--hy3` present | for the parse-smoke |
| **NVMe free** | **225 G** free (682 G used / 916 G, 76 %) | ⚠ **tight** — see disk risk R2 / launch step 3 |
| USB free | 341 G free (1.5 T used / 1.8 T, 82 %); link **20000 Mbps** | packed source + v1/v4 copies live here |

### v4 pipeline config (confirmed from `~/phaseC-hy3-v4.sh`)
`RUN=hy3-hq-v4` · `RECIPE=…/w4a16_nvfp4_sharedbf16_gptq` · `CALIB=/work/calibration/diverse-v4-modelopt.jsonl`
`256×512` · `PD=~/hy3-phaseC-v4` · `LWCKPT=~/dq-runs/hy3-lw-ckpt-gptq` (NVMe, matches the recipe's baked
`checkpoint_dir /work/hy3-lw-ckpt-gptq`) · offload on **NVMe** (`hy3-offload-hy3-hq-v4`) · SERVE `hy3-hq-v4-vllm`
+ USB copy · deadman/prod-restore + RCA discipline (C1 GPU-idle USB write, C2/C3 no large USB writes) all present.
**Memory guards armed in C3**: `MODELOPT_GB10_MAX_MEMORY` caps (12 GiB GPU / 6 GiB CPU), `MEMLOG_ABORT_GB=100`
(host), `MEMLOG_GPU_ABORT_GB=95` (GPU), `CKPT_QUANT_ONLY=1`, per-layer memlog, router-stats. C1/C2 skip on marker.

---

## 2. The GPTQ recipe — exact form and the parse risk

```yaml
# w4a16_nvfp4_sharedbf16_gptq.yaml   (placement identical to v1 — imports the same quant_cfg)
quantize:
  algorithm:
    - method: mse                 # keep the proven MSE fp8-scale sweep …
      fp8_scale_sweep: true
    - method: gptq                # … and STACK GPTQ layerwise Hessian error-comp on top
      layerwise:
        enable: true
        checkpoint_dir: /work/hy3-lw-ckpt-gptq
  quant_cfg:
    - $import: shared_quant_cfg    # == w4a16_nvfp4_sharedbf16.quant_cfg (experts/shared/dense/lm_head NVFP4,
                                    #    attn FP8, KV FP8, MTP/router/norms/embeds excluded BF16)
```

Two things to watch, both covered by the smoke (§3):
1. **The `algorithm:` LIST form is unverified on our stack.** ModelOpt's `ptq.md`: *"applying GPTQ to MoE models is
   still an open research topic and needs extra recipe tuning,"* and GPTQ-on-NVFP4 (vs INT4-weight-only)
   *"varies model by model."* The recipe header documents the fallback: a **single `method: gptq` block** (working
   form in `general/ptq/nvfp4_default-kv_none-gptq.yaml`) — but that **loses the MSE sweep**, so v4 would then be
   pure-GPTQ, not MSE+GPTQ. That is a materially different artifact — **stop and confirm with Jason** before taking
   the single-method fallback (it is a recipe change, not a retry).
2. **`layerwise` moved inside the gptq entry** (vs top-level under the single `method` in the MSE recipe). Confirm
   in the smoke log that per-layer checkpointing + disk-offload calibration still engage for the whole stack — if
   layerwise silently does not apply, the run will try to hold the 597 GB model and wall the box.

Placement is byte-identical to v1 (same `shared_quant_cfg` import) — the tiny-fixture placement dump from v1
(experts/shared/dense/lm_head NVFP4, attn FP8, KV FP8, router/norms/embeds/MTP excluded) still holds; **only the
algorithm changes.** No new wildcard-trap exposure.

---

## 3. Smoke-test gate (MANDATORY — plan it, do NOT run it yet)

GPTQ-on-NVFP4-MoE is unvalidated on our stack. **Two-stage gate, cheapest first.** Both are GPU-light and neither
touches the real 298 B until they pass.

### Smoke A — parse + run correctness (tiny-random/hy3, ~minutes)
Run the GPTQ recipe on the tiny fixture: recipe-load + quantize a few real layers → export attempt.
**PASS criteria:**
- (a) **Stacked `mse + gptq` list parses** (`load_recipe(RECIPE)` succeeds, no schema error). If it fails →
  fall back to single `method: gptq` **only after Jason confirms** (§2.1 — it drops the MSE sweep).
- (b) **GPTQ runs on the fused 192-expert MoE** (`_QuantFusedExperts` / `gate_up_proj_weight_quantizers.N`)
  without erroring — this is the "open research" surface (fused-3D expert weight + Hessian).
- (c) **Layerwise engages** — per-layer checkpoint dir populates, disk-offload path taken (log lines).
- Export balking at the tiny NVFP4 group-16 dim wall is **expected/OK** (same as v1's B1 5/6) — we're testing
  quant-path + kernel selection, not tiny-dim export.

> ⚠ **Smoke A is blind to the memory profile** — tiny dims → tiny Hessian. It proves *correctness*, not *bounded
> memory at real dims*. That is Smoke B's job.

### Smoke B — memory SLOPE at real dims (16-layer real-Hy3 truncation, disk-spilling, ~30–40 min)
This is **Rule #1 applied to GPTQ**: validate memory on a **TALL, disk-SPILLING** truncation, never a short one.
Both v1 memory bugs were invisible to a caps-fitting 4-layer twin. GPTQ adds a **new** memory consumer (the
per-layer Hessian) that v1's MSE fixes (`writeback=False`, `_free_calibrator_tensors`) were **not** written to
free — so it must be measured, not assumed.

Build a ~16-layer real-Hy3 truncation (`build_truncated.py`, layers 0–15 from the packed source) and run the GPTQ
recipe at **low caps (`0=8GiB,cpu=4GiB`)** so it spills to disk, with the per-layer memlog on. **PASS criteria:**
- GPU-alloc **slope flat across layers** (Hessian released per layer, not accumulated like the v1 MSE-calibrator
  leak was). A rising per-layer GPU floor = the same failure class → **abort, do not launch the full run.**
- **Per-layer GPU peak stays clear of the 95 GiB abort** with margin. See the estimate in §4 — if the measured
  peak lands near 95, either lower caps further or reconsider (Jason).
- Host RSS flat (the v1 `writeback=False` fix still holds for the MSE half).

**Only if BOTH A and B pass does the full build launch.** Budget the two smokes at ~1 h wall total, GPU-light.

---

## 4. Memory risk assessment — the #1 risk (GPTQ Hessian is new)

The full run **reuses all v1 hardening**: caps 12/6, host-abort 100 GiB, GPU-abort 95 GiB, per-layer memlog,
quant-only checkpoints, streaming export, pre-pack pure-index offload. Those bounded the MSE run to a
**~68–75 GB projected peak**. **GPTQ adds a per-layer Hessian that the MSE run never allocated.**

**Order-of-magnitude estimate (to be REPLACED by Smoke B measurement — do not trust this number, trust the slope):**
GPTQ accumulates an input-activation Hessian `H·Hᵀ` per quantized weight matrix. For a fused expert layer the two
projections have input dims H=4096 (`gate_up_proj`) and I=1536 (`down_proj`):
- `gate_up`: 4096² × 4 B ≈ **64 MB** per expert;  `down`: 1536² × 4 B ≈ **9 MB** per expert.
- If held **per-expert simultaneously** across a layer's 192 experts: ~(64+9) MB × 192 ≈ **~14 GB/layer transient**.
- Worst plausible (higher precision / extra GPTQ workspace / act-order buffers): **~20–30 GB/layer transient**.

So **if** the Hessian is transient-per-layer and **released** after each layer, projected peak ≈ 75 (MSE base) +
~20–30 (GPTQ) ≈ **~95–105 GB** — i.e. **right at the 95 GiB GPU-abort and uncomfortably close to the 121 GB box
wall.** **If** it is *not* released per layer (accumulates like the v1 calibrator leak), it OOMs within a handful of
layers. **Either way, Smoke B decides it before the full run**, and the automated GPU-abort (95) + host-abort (100)
are the backstops that fail *clean* (deadman restores prod) rather than a UVM hard-reset.

**Mitigations available if Smoke B shows the peak too high:**
1. Lower caps below 12/6 (frees base residency → more Hessian headroom; offload is pure-index so holding less
   resident is nearly free).
2. Confirm/patch a GPTQ analogue of `_free_calibrator_tensors` to drop the Hessian after each committed layer
   (fork work — small, targeted; the v1 fix is the template).
3. Reduce the effective Hessian footprint (per-expert batching, or `calib_size` — note calib_size mostly affects
   *time*, since the Hessian is accumulated in place; it is a weak memory lever).
4. If none bounds it under the wall → **abandon GPTQ** for this artifact (see §7 fallback ladder).

---

## 5. Launch procedure (post-sign-off; listed, NOT executed)

1. **Confirm v1 PLACED + box idle + GPU-free** (verified above; re-confirm at launch time).
2. **Run the smokes (§3), gate on PASS.** Stop-and-report on any Smoke-A correctness fail (esp. the list-parse →
   single-gptq decision) or any Smoke-B bad slope.
3. **Disk clear (REQUIRED, not optional — see R2).** Free v1's 167 G from NVMe, keep the USB copy:
   ```bash
   rm ~/dq-runs/hy3-hq-v1-vllm/*                                  # NVMe copy (link 1 of 2)
   rm -rf ~/.cache/huggingface/hub/models--local--hy3-hq-v1      # hub hardlink (link 2 of 2)
   # USB copy /mnt/usb2t/dq-runs/hy3-hq-v1-vllm stays (separate inode). df should show ~392 G free.
   ```
   *Reversible* — v1 restores from USB. Serving needs 2×Spark (SIGN-OFF-3, not available), so v1-on-USB-only is
   functionally equivalent right now.
4. **Pre-seed packed reuse so C1/C2 skip** (packed source is calibration-independent):
   ```bash
   mkdir -p ~/hy3-phaseC-v4
   cp ~/hy3-phaseC/{PREPACK_DONE,OFFLOAD_VERIFY_DONE} ~/hy3-phaseC-v4/
   ```
5. **Launch detached:**
   ```bash
   nohup bash ~/phaseC-hy3-v4.sh > ~/hy3-phaseC-v4/phaseC.log 2>&1 &
   ```
6. **Confirm C3 GPTQ calibration progressing AND WATCH MEMORY the first ~5–8 real layers** (memlog: RSS flat,
   gpu_alloc per-layer flat, offload copies = 0). This is the live confirmation of Smoke B at full scale — abort
   on a rising GPU floor. Then let markers drive (`PREPACK_DONE`→`OFFLOAD_VERIFY_DONE`→`QUANT_DONE`→`RENAME_DONE`
   →`PLACED`); do **not** tail the container log continuously (huge, progress bars).

Ops rules honored throughout (already baked into the script): no `pkill -f` self-match, no nested-ssh heredocs
(write-local-then-scp), detached + markers + NVMe logs, deadman/prod-restore, RCA-safe (no big USB writes during
GPU phases — packed source read-only, offload/ckpt/export/logs all NVMe).

---

## 6. Timeline & expectations

| Phase | v1 (MSE) actual | v4 (GPTQ) expectation |
|---|---|---|
| Smokes A+B | — | ~1 h, GPU-light |
| C1 pre-pack | ~17 min | **SKIP** (reuse packed source) |
| C2 offload-verify | done | **SKIP** (reuse marker) |
| C3 calibration | ~2 h | **longer** — GPTQ adds a Hessian pass + layerwise error-comp per layer → est. **~3–4 h** |
| C3 streaming export | ~2 h | ~2 h (unchanged; same streaming exporter) |
| C4 rename + C5 place | ~min | ~min |
| **Total** | **~4 h** | **~6–8 h** (GPTQ-uncertain; Smoke B / first-layers give the real per-layer rate) |

**Unchanged serve-contract facts** (do not drift): MTP layer-80 stays **BF16, excluded**; **shared experts BF16**
(vLLM HYV3 can't load NVFP4-packed shared); mandatory **`fix_export_names.py`** post-step (C4:
`e_score_correction_bias`→`expert_bias`, `shared_experts`→`shared_mlp`); same **g5fi2** serve validation later
(needs 2×Spark, SIGN-OFF-3). Artifact size ≈ v1 (**≈179 GB / 4.79 bpp**) — GPTQ changes weight *values*, not the
format/placement, so bpp is unchanged.

---

## 7. Risks & open questions

| # | Risk | Mitigation / gate |
|---|---|---|
| **R1 (top)** | **GPTQ Hessian OOM / UVM-reset on the 192-expert fused MoE** (§4) — new consumer, may push peak to ~95–105 GB or accumulate across layers | Smoke B slope gate + first-5-layers watch; host-100/GPU-95 abort backstop (fails clean); mitigation ladder §4 |
| **R2 (top)** | **NVMe disk exhaustion.** 225 G free now; C3→C4 peak ≈ export 179 G + quant-only ckpts ~72 G + `next_inputs.pt` act-cache up to ~95 G ≈ **~350 G** | **Free v1's 167 G (step 3) → ~392 G, mandatory.** Watch `df` at the export/rename boundary; prune stale `next_inputs.pt` (only the last is needed) and remove `OUT_HOST` after `RENAME_DONE` if margin tightens |
| R3 | Stacked `mse+gptq` list won't parse | Smoke A; fallback = single `method: gptq` **but confirm with Jason first** (drops MSE sweep → different artifact) |
| R4 | GPTQ calibration much slower than estimated | Smoke B gives per-layer rate; if >8 h projected, decide (accept / reduce scope) with Jason |
| R-nit | **Provenance step (`phaseC-hy3-v4.sh` line ~205) hashes `$RECIPE.quant_cfg.yaml` = `…_gptq.quant_cfg.yaml`, which does NOT exist** (the GPTQ recipe imports the parent's quant_cfg) | Pre-launch: confirm the `h()` helper tolerates a missing file (returns "" vs raises). If it raises, C3 errors at provenance write — one-line patch to point at the parent quant_cfg or guard the hash. **Cheap to check; do it before launch.** |
| R5 | Calibration lever is real-but-modest even with GPTQ (experts' NVFP4 storage unchanged; GPTQ moves *values* + FP8 attn amax) | Gate on the agentic tool-eval delta vs v1 (n≥2 same-session + fresh), overfit-guard on general-PPL; ship only if tool metric improves and general holds |

### The GPTQ-fail fallback ladder (pre-authorize which rungs are autonomous vs stop-and-ask — **D1 below**)
1. **List won't parse** → single `method: gptq` (loses MSE sweep). *Recommend: stop-and-ask* (different artifact).
2. **Hessian OOM at real dims** → (a) lower caps <12/6; (b) add a GPTQ Hessian-free hook (fork, small); (c)
   per-expert batching. *Recommend: (a) autonomous, (b)/(c) stop-and-ask.*
3. **None bounds it under the wall** → **abandon GPTQ.** Then either (i) accept that MSE+v4 ≈ v1 and **do not** build
   a v4 (ship v1 as the tool arm, since calibration alone barely moves MSE experts), or (ii) build MSE+v4 anyway as
   a cheap confirm of the "≈v1" hypothesis. *Recommend: (i) — don't spend 4 h to confirm a near-duplicate.*

---

## 8. What GO does NOT include
No serving, no bench (both need 2×Spark = SIGN-OFF-3, not available). No v1 comparison bench in this build — that's
a later serve-time A/B once Spark-2 exists. Phase E (streamed BF16 reference PPL) anchors **both** v1 and v4 and is
deferred to after v4 exists. This build **produces the v4 artifact and places it**; judging it is downstream.

---

## 9. SIGN-OFF gate — the questions for Jason

**Everything above is planned, nothing has run.** To proceed I need:

- **D1 — Autonomy scope of this GO.** Which:
  - **(a)** Run smokes A+B, and **if both pass + memory slope clean, proceed autonomously** to the full build;
    stop-and-report only on smoke fail / bad slope / a fallback rung marked stop-and-ask. *(my recommendation)*
  - **(b)** Run smokes A+B, **report results and STOP** for a second GO before the full build.
- **D2 — Disk clear.** OK to free v1's 167 G from NVMe (keep the USB copy) as launch step 3? Required for headroom;
  reversible; v1 serving needs 2×Spark anyway. *(recommend yes)*
- **D3 — Fallback pre-authorization.** Confirm the §7 ladder recommendations, especially: on a hard GPTQ-parse or
  GPTQ-OOM wall, **abandon GPTQ rather than ship a pure-GPTQ or a near-duplicate MSE+v4** — or tell me you'd rather
  I build MSE+v4 as a confirm.

**I will not start the smokes or the build until you answer.**
