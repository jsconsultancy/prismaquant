# MASTER PLAN + TODO — GB10 quantization program
*Written by Claude Fable 5, 2026-07-05 evening, as the durable handoff before possible credit/model fallback. SELF-CONTAINED: any capable model (Claude or other provider) must be able to execute from this document alone. If you are a weaker model: follow this doc literally, do not improvise architecture, prefer the exact commands given, and stop to ask Jason at the marked decision points.*

---
## 0. Mission and current champions

Jason quantizes and serves large MoE LLMs on NVIDIA DGX Spark GB10 (sm_121a, 121 GB unified LPDDR5x, ~210 GB/s). Two strategic thrusts:
1. **27B/35B class**: beat public quants (PrismaAURA) decisively on a provenanced, noise-calibrated harness.
2. **397B class on 2× Spark** (second Spark available on request): first *calibrated* Qwen3.5-397B / Ornith-1.0-397B quant — the entire public field ships uncalibrated RTN there (Intel artifact `iters:0`; Pilcothink Ornith RTN).

**Production**: `vllm-server` container on DGX (`ssh dgx`), port 8082, serving `JasonW2025/Qwen3.6-35B-A3B-HybridQuant-NVFP4` — NVFP4 W4A16 MLP + FP8 attn + FP8 KV **with KV scales baked in the checkpoint** (B4 fix, 2026-07-05), NO `--calculate-kv-scales`, env `VLLM_MARLIN_USE_ATOMIC_ADD=1`, MTP-3 spec decode. Post-B4 quality: **92–94 teb** (was 89–91 pre-B4). Restore recipe if down: `docker update --restart unless-stopped vllm-server && docker start vllm-server`.

## 1. Doctrine (Jason's standing orders — apply to every task)
1. **Priority order: close gaps → consistency → calibrations → performance → speed.** Every iteration ENDS with a fresh gap evaluation that seeds the next.
2. **Lean orchestration**: main session orchestrates; engineering goes to subagents; anything >10 min runs DETACHED on the DGX (`setsid ... </dev/null & disown`) with `*_DONE`/`*_FAILED` markers + deadman prod-restore. Never let the GPU idle when a gap task is queued.
3. **Measurement discipline**: temp 0, prefix-cache OFF, thinking off, solo runs; n≥2 same-session + 1 fresh-session; provenance-stamp every result (`~/bench/bench_provenance.py snapshot/stamp`); **sign-consistency across runs = signal even inside the noise band**; env pinned per kernel family (ATOMIC=1 helps NVFP4/Marlin +2.3, hurts ct-Marlin); noise floor: final ±2, categories A/E/O flap 17–33 → low-information; **teb HARDMODE for 397B-class** (normal saturates). TCB judge key is `passed`.
4. **Never delete the only copy**: park to NFS with sha256-verify-before-delete + ledger entry (`/mnt/nuc-park/PARK-LEDGER.md`); anything shipped needs HF or a second home. NFS budget is finite — record free-after.
5. **Serve-script hygiene** (each cost a real failure once): full UNFILTERED `docker logs -f` to file before any teardown; CPU-preflight (config+tokenizer+processor load in the exact image) before GPU serve; never mount a snapshot dir alone (symlinks → mount hub root); `sudo chown -R jason:jason` container-written dirs before hardlinking; never heredoc-over-nested-ssh (write local + scp); never `pkill -f` a pattern matching your own ssh line; after `systemctl daemon-reload` → `docker restart` GPU containers; `prompt_logprobs` BANNED (host-OOMs the box); edge-of-memory serves need `sync && echo 3 > /proc/sys/vm/drop_caches` first.
6. **Upstream strip rule**: don't re-add components upstream removed (AgentWorld rev 60d2b043 dropped visual+reasoning tokens). MTP graft is the validated exception.

## 2. Infrastructure map
- **DGX Spark** `ssh dgx` (gx10-6d9f, 100.83.107.78): the GPU box. Builds allowed for THIS project. Disk 916 G (~63 G free before P0 cleanup). Key dirs: `~/bench/` (harness+results+reports), `~/dq-runs/` (quant work), `~/.cache/huggingface/hub`, `~/MODELS-LEDGER.md`, status boards `~/day-20260705.status`, `~/overnight-20260705.status`, `~/kvarn256.status`.
- **NUC** `ssh dgx "ssh jason@192.168.108.232 ..."` (no direct route from Windows; NO passwordless sudo): bench dashboard `http://192.168.108.232:8888/` (`~/bench-dashboard/`, ingest per bench-dashboard skill / SKILL.md), NFS park store export (`/mnt/nuc-park` on DGX), `~/hf-venv` for downloads.
- **Windows** (this box): SOURCE ONLY — never build/install here. Repos: `D:\Dev-Python Scripts\PrismaQuant` (docs+tools, branch spark-improvements), `D:\Dev-Python Scripts\KVarN` (working dir).
- **Images**: prod/bench `ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest` (vllm 0.23.1rc1.dev701); KVarN fork `vllm-kvarn:sm121-7586257` (+modelopt overlay).
- **Key docs** (all in `PrismaQuant\docs\`): `ornith-397b-w4a16-kvarn-plan.md` (THE 397B plan, field-updated), `forum-recon-397b-20260705.md` (field intel + KVarN fix diffs), `hybridquant-winning-formula.md`, `hybridquant-gaps-and-optimizations.md` (§B4), `ornith-vs-agentworld-forensics.md`, `quant-roadmap-sub4bit.md`, `bench-reports\` (generated). Memory dir (Claude-only): `C:\Users\Jason\.claude\projects\D--Dev-Python-Scripts-KVarN\memory\`.

## 3. In flight RIGHT NOW (check these before starting anything)
| What | Where to check | Then |
|---|---|---|
| **T6: PrismaQuant 27B diverse-v3.2 quant** (the calib A/B challenger) | `docker ps` for `pq-qwen27b-stock-pq52-dv32`; log `~/dq-runs/qwen27b-stock-pq52-dv32/logs/pipeline.log`, marker PIPELINE_DONE/FAILED | On DONE → TODO A1 |
| **Day executor's gated bench+report chain** (may already cover A1 — check `~/day-20260705.status` before duplicating) | status board + `~/bench/reports/` | |
| **Intel 397B baseline download** (226 GB, NUC-side) | `nuc:~/dl-intel397.log`, marker DL_INTEL397_DONE; `/mnt/nuc-park/dl-intel397.status` (DGX-visible) | needed at P2 smoke |
| **KVarN head_dim-256 executor** (branch kvarn-hd256) | `~/kvarn256.status` (classification Triton-vs-CUDA lands first), patch → `docs\kvarn-hd256-20260705.patch` | gate for 397B KVarN |
| Ornith BF16 on NFS scratch; AgentWorld BF16 hub copy; pq52 restored artifact | disk-manager notes in `~/day-20260705.status` | P0 cleanup inputs |

## 4. TODO — phased, in priority order
**A. Close the 27B question (GPU, ~today)**
- [ ] **A1. dv3.2 bench + FULL bench report** when T6 exports: serve compressed-tensors, ATOMIC=1 noted, 2× full-69 same-session + 1 fresh, TCB with per-case transcripts, TTFT p50/p95 + conc1/conc4 + MTP accept via `/metrics`, provenance-stamped → `report_bench.py` → `benchreport-*.md` + dashboard ingest. **Decisive vs AURA = ≥93 env-matched** (AURA band 89–91). *(The day executor was already briefed for exactly this — check its status before re-doing.)*
- [ ] **A2. Verdict + iteration-closing gap evaluation**: dv1-vs-dv3.2 calibration verdict; update dashboard notes; write 5-line verdict into this doc's log (§6).
**B. P0 cleanup (disk, no GPU) — after A1**
- [ ] **B1.** Delete (HF-backed, verify first): AgentWorld-BF16 hub copy (66 G), local Ornith BF16 if NFS-scratch copy verified (65 G), pq52 restored artifact (21 G); docker prune (~62 G); target ≥250 G free on DGX. Ledger anything parked.
**C. 35B Ornith head-to-head (GPU, next)**
- [ ] **C1.** Bench Ornith-1.0-35B BF16 reference (2+1 runs, per §1.3 protocol) — teb + TCB + report. NOTE: chat template may need `unsloth.jinja`-class fix; NO reasoning parser assumptions; check tokens first.
- [ ] **C2.** HybridQuant it (`~/hybridquant.sh` — fixed version emits provenance) with opencode-v1 AND the winner calib from A2; bench both arms.
- [ ] **C3.** Head-to-head vs `rdtand/Ornith-1.0-35B-PrismaAURA-4.75bit` (download, bench SAME harness, env-matched, its ct stanza + no atomic). Decisive win = sign-consistent margin > noise band. If margin thin → C4.
- [ ] **C4 (lever).** PrismaQuant Fisher route on Ornith-35B at 4.75–5.2 bpp with validated-surrogate + winner calib (running-prismaquant skill: win settings table). Also candidate: QAT-lite LoRA recovery on the quantized base (fits one Spark).
- [ ] **C5.** MTP: Ornith ships 0 MTP tensors; embeddings differ from Qwen3.6 base (cos 0.9989) → graft is UNVALIDATED here. Test graft accept-rate empirically; if <60% acceptance, drop it (EAGLE-3 for Ornith doesn't exist yet — see F3).
**D. Specialty benches (#26, CPU-light, parallel)**
- [ ] **D1.** AgentWorldBench for AgentWorld-family artifacts (dataset `Qwen/AgentWorldBench`, judge needs OpenAI key — DECISION POINT: Jason provides key). Pin judge model in provenance.
- [ ] **D2.** Terminal-Bench-class harness feasibility for Ornith family (their card: TB 64.2, SWE-V 75.6). If too heavy, note and skip.
**E. 397B execution (the plan doc: `ornith-397b-w4a16-kvarn-plan.md` — READ IT; it has fit math, stanzas, risks)**
- [ ] **E1 (#25).** Adopt-validate calibrated sequential quant: llm-compressor GPTQ (M3 recipe precedent: W4A16 g128, g64 embeddings, agentic-rollout calib) and/or AutoRound with iters>0. GATE: 35B streaming-vs-full equivalence + bench parity before any 397B spend.
- [x] **E2 (#28) — head_dim-256 DE-RISKED (2026-07-05).** Already implemented in fork (commit 7b68cea) AND in the built serving image `vllm-kvarn:sm121-7586257` — recon issue #10 was stale. Unit-validated (branch `kvarn-hd256`, 14 gates, 256 as exact as 128); `KVARN_FA_SCRATCH_CAP_TOKENS` fix added (1M-ctx 7.7→2.0 GiB). Preset: `kvarn_k4v2_g128` only (k4v4 +87% bytes @256). REMAINING before real serve: chunked windowed-KV FA continuation (LSE-merge), e2e 397B hybrid smoke (15/60 spec + Sinkhorn JIT #15 under dynamic batching) — do AFTER quant container exits. Fallback still fp8 KV if e2e surprises. **Net: KVarN ctx-multiplier available NOW.**
- [ ] **E3.** Calib set for Ornith-397B: generate ~400+ agentic-coding rollouts (~8M tok) from OUR served Ornith-35B (C-phase artifact) + diverse-v3.2 core. (M3 precedent validates this recipe.)
- [ ] **E4.** P2 smoke when Spark-2 arrives (**DECISION POINT: Jason cables it after E1 gate**): RoCE/NCCL bring-up, TP2 serve of Intel baseline artifact (stanza in plan §2.5; fastsafetensors bug → plain safetensors load-format; drop_caches first), measure vs forum numbers (37–94 tok/s 4-node reference; duo ~22).
- [ ] **E5.** Quantize Ornith-397B calibrated (E1 pipeline + E3 calib + Fisher protection; expert-avg ~4.2 bpp v0), bake KV scales, verify_export, serve TP2, bench HARDMODE + report. **This is the field-first deliverable.**
- [ ] **E6 (#27).** Soft-REAP v0→v1 for margin: per-LAYER demotion today (ct config groups: cold layers → marlin_24 2:4-sparse int4 ≈2.3 bpp fast, or GPTQ-Triton 2/3-bit slow), per-EXPERT demotion in fork v1 (cold-expert dequant-on-hit). Target: ~29 G/node margin → stable 256K+ ctx.
- [ ] **E7.** KVarN unified-memory long-ctx validation at 397B (the 1M-thread failure we can fix; a3refaat diffs in recon doc).
**F. Standing/background**
- [ ] **F1.** Every bench → `report_bench.py` full report (TCB transcripts, false-positive audit, TTFT, MTP accept) + dashboard ingest. Never publish n=1.
- [ ] **F2.** Iteration closer: gap evaluation after each phase (subagent), findings → new TODO items here.
- [ ] **F3.** Watch: EAGLE-3 draft for Ornith/Qwen3.5-family (none exists — training one is a future differentiator); `spark-arena/recipe-registry`; vllm#40898 (DFlash hybrid-attn, blocks DFlash everywhere here); aquaman164 mixed-bit for sm121 reports.

## 5. Cost-fallback protocol (why this doc exists)
If Fable credits run out: (1) this doc is the plan of record — weaker models execute A→F in order, no improvisation; (2) heavy thinking already done — designs live in the referenced docs; (3) prefer detached DGX scripts with markers (survive any session death); (4) at DECISION POINTS ask Jason; (5) other-provider models: you have no Claude memory — everything needed is in THIS doc + referenced docs + status boards on the DGX; (6) verify before any delete; when uncertain about a destructive step, don't.

## 6. Running log (append verdicts here — one line each)
- 2026-07-05: B4 baked KV scales → prod 92–94 (+~3). Variance: ATOMIC=1 +2.3 on NVFP4. 27B ranking AURA 89–91 > HQ-MSE 87–89 > PQ52-dv1 85–88; dv3.2 = live challenger (T6). Ornith=sibling not clone (3.9% ident, embed cos .9989). Field: 397B artifacts all RTN; 2:4 cold-expert demotion = preferred sub-4 tier.
- 2026-07-05 late: **KVarN head_dim-256 was NEVER a blocker** — already in fork commit 7b68cea + in the built image 7586257 (recon issue #10 stale). Unit-validated + FA-scratch-cap fix added. KVarN k4v2_g128 ctx-multiplier for 397B is available NOW. Remaining fork work is e2e smoke only. This removes weeks from the 397B critical path.

## 2026-07-06 UPDATE (autonomous, Opus-orchestrated)

### A. ORCHESTRATION SHIFT
Fable access ending ~Jul 7 (credit limits). From 2026-07-06 the program runs FULLY AUTONOMOUS: Opus = main orchestrator + hard-engineering subagents (CUDA/kernels, root-cause); Sonnet = mechanical subagents (scripts, docs, benches, ingest); Fable only for planning/advanced-eval while still available. Opus degrades at large context, so ALL state must live on disk (task list, this doc, memory) — a fresh or compacted session must recover in one read. One agent per job, sequential; long work runs detached on the DGX with markers+deadman.

### B. KERNEL-REALITY CORRECTION (load-bearing)
You CANNOT compute sub-4 MoE fit or decode speed on paper; only a built+served kernel yields real bpp/footprint/tok-s. Stock Marlin has NO 2:4-sparse FUSED-MoE kernel on sm_121 (fused-MoE Marlin is dense int4/int8 only; dense sparse-marlin/cutlass 2:4 not validated on sm_121 anyway). Therefore 397B commits to KVarN-fork kernel work ("if we have to, we have to"). The 35B ship artifacts stay on STOCK vLLM (NVFP4 + MTP, as rdtand demonstrates) — fork spend is 397B-only. (See memory sub4-moe-needs-kernel-not-paper.)

### C. 397B PATH — reframed KERNEL-FIRST
Milestones (also in task list): M1 (#31) marlin_24 2:4-int4 COMPILE for sm_121a + expert-shaped microbench → measured bpp/GB-s (currently halted at disk pre-flight, auto-resumes ≥85G free); M2 (#32) wire the measured 2:4 tier into fused-MoE expert serving; M3 (#27) soft-REAP demotion of cold experts (bottom 25-30%) to the measured 2:4 tier, router-safe (precision-only, no expert removal); M4 (#33) measured-recipe fit gate for 2×DGX-Spark → GO (Jason brings up Spark-2, serve PP=2/TP=2) or NO-GO (true sub-2.3bit decision). Dependency chain: M1→M2→M4 and M1→M3→M4.

### D. rdtand RECON → task #21 bar
Target artifact: rdtand/Ornith-1.0-35B-PrismaAURA-4.75bit-vllm-MTP = 4.75 bpp, KL 0.0143, top-1 98.6%, ~23 GB, MTP head grafted from BASE Qwen3.5-35B-A3B (BF16, shared embeds) giving only 77.3% overall acceptance @k=3 / 91.3% pos-0 (self-limited: base-distribution head), 184 linears left BF16, NO FP8 KV, NO published tok/s. BEAT PLAN: HybridQuant NVFP4 + FP8-attn placement + baked KV FP8 (B4 recipe) to undercut bpp/size at equal-or-better KL; our MTP graft + SHORT SELF-DISTILL calibration of the head on Ornith's own outputs to beat 77.3% (donor stays Qwen3.5-lineage); publish first credible GB10 tok/s/TTFT/acceptance; judge on agentic bench prefix-cache OFF, env-matched. Ecosystem: Ornith MTP grafts already commodity (SC117 32k DLs, s-batman 33k); rdtand ships community requests in ~15h — publish speed matters.

### E. DISK DOCTRINE (new, mandatory)
Overnight the DGX root hit 100% and ENOSPC killed the dv3.2 quant (T6). Recovered round-1 (0→95G); dipped to 67G during validate-KL; round-2 recovery in progress (DELETE ComfyUI ~88G [Jason: formally abandoned], PARK nemotron-omni 21G to NFS with sha-verify+ledger [Jason ruling]). RULE: every quant launch must pass a pre-flight disk gate (free ≥ source-export headroom + margin); a persistent Monitor now warns at <40G free instead of <15G.

### F. IN-FLIGHT SNAPSHOT (2026-07-06)
dv3.2 quant resumed (shards 0-43 reused), in validate-KL (allocator target 5.249 bpp achieved, KL 0.2188, counts NVFP4:339/FP8:111/BF16:54, preloading 43.73 GiB prod cache) → export ~25G → PIPELINE_DONE → dv32-autochain.sh fires dv32-bench-chain.sh → VERDICT (dv3.2 vs AURA 89-91 / HQ-MSE 87-89 / PQ52-dv1 85-88). Self-driving on DGX (deadman restores prod; autochain lock-guarded). Monitor task bhyckxk18 watches. Intel/RTN Ornith-397B baseline downloading on the NUC.

### G. 397B FIT-GATE VERDICT (fits w/ existing kernels; 2:4 NOT needed)
Fit-gate analysis (measured bpp) closes M4 (task #33) on paper: Ornith-1.0-397B FITS on 2×DGX-Spark using ONLY existing sm_121 kernels — the 2:4-sparse MoE kernel (M1/M2, tasks #31/#32) is NOT required for fit. Architecture is `qwen3_5_moe`, HYBRID attention (only 15/60 layers full_attention, other 45 linear/GDN → no per-token KV; KV@32k = 0.5GB total); experts = 96% of params (386.5B/~397B). Measured NVFP4 = 4.5 bpp incl. block-16 FP8 scales — WORSE than dense int4's 4.125 bpp, so NVFP4 expert-tiering costs memory here, don't use it. Recipe that fits: ALL experts dense-int4 (`moe_wna16_marlin`, 4.125 bpp) + FP8 attn/embeds + BF16 router/LN + FP8 KV + `gpu_mem_util 0.85` → 110.2 GB/node (2 nodes, PP=2), +7% under the 118GB(0.85) cap. Scenarios: S1 all-int4 = 110.2 GB/node (fits, chosen); S2 NVFP4-tiered = 112.9 GB/node (worse, rejected); S3 2:4-sparse = 105.2 GB/node (best margin but requires building the not-yet-existing kernel — optional headroom for longer context/batch, not a gate). THIN MARGIN CAVEAT: hinges on one estimated (not measured) term — real per-node framework+activation+GDN-state overhead, assumed flat 5GB; at strict 110GB usable this is close to a coin-flip, the 0.85 lever is what makes it safe. Tasks #27 (soft-REAP) and #32 (build 2:4) are now NOT-NEEDED-for-fit (remain valid as optional perf work only). DECISIVE NEXT STEP (empirical, before Spark-2 GO/NO-GO): measure actual resident bytes when vLLM loads a real dense-int4 build at 0.85 — true test needs Spark-2 (2-node); single-Spark proxy = serve dense-int4 Ornith-35B (same hybrid arch) and measure per-node overhead directly. See memory `ornith-397b-fits-existing-kernels`.

## 2026-07-10 UPDATE — NVFP4_2of4 GO (Jason)

Jason: GO on the NVFP4_2of4 (dense-Linear W4A4 2:4) stack, with hardware
fastpath wherever remotely possible and support at BOTH locations: PrismaAURA
(quantizer/allocator) and vLLM + custom serving stacks. **Plan of record:
`docs/gb10-lowbit-sparse-optimization.md` §1.6** (hardware truth table for
8/16-bit 2:4 on sm_121a, code-audit findings, phases). This conditionally
supersedes the 2026-07-04 "2:4 dead end" verdict in `quant-roadmap-sub4bit.md`
— retired only if G4 passes. §G above is UNCHANGED: 2:4 is still NOT needed for
the 397B fit; this is a perf/size/prefill track. The separate marlin_24
fused-MoE 2:4 milestones (M1–M3, tasks #31/#32/#27) remain optional and
distinct from this dense-Linear scheme.

New TODO group (execute in order; details + file:line anchors in gb10 §1.6):
- [ ] **G1. Upstream sync**: FF main→origin/main (9b27cd8); merge into
  spark-improvements (hotspots: export_native_compressed.py, format_registry.py,
  incremental_probe.py); cherry-pick fix-issues-4-6 correctness batch
  (d7d3e2c h_trace-inflation fix is load-bearing for 2:4 pinning; plus 7d45bb4,
  7191a7b, f0f80ec, 6f5760c, 8588036, 833b6b5+d392af9, ed44077; 6648c08 last).
- [ ] **G2. Serving fastpath completion**: fix stale gpu_test/export diagnostics
  to the no-transpose layout, commit STEP6; K%32 guard; red CPU test; cache
  getenv + CUTLASS plan; cudagraph/torch.compile validation in a real vLLM
  decode loop; profile-then-fuse activation quant.
- [ ] **G3. PrismaAURA support**: implement the KL-guard (bottom-K% by
  h_trace×mean-sq-weight, `PIN_2OF4=auto:<pct>`); route 2:4 candidates to
  measured-KL (surrogate over-predicts 2:4); FORMATS ladder entry; stale
  registry comments.
- [ ] **G4. THE GATE**: twin 27B/35B export (± pinned 2:4 set), serve both on
  the nvfp4-2of4 image, llama-benchy conc 1–16 + teb/TCB, deterministic
  harness. Accept: prefill ≥1.5×, decode ≥1.0×, tool-eval within noise, size
  ≤0.9×. Fail → 7/04 verdict stands, re-archive, stop.
- [x] **G5. Serving consolidation into the KVarN fork (Jason, 2026-07-10) — DONE**:
  MXFP6 Tier-2 codes8 + Tier-3 CUTLASS W6A8 AND nvfp4_2of4 (post-STEP6-commit)
  ported into the KVarN fork + image as the single custom-stack home,
  shape-dispatched (decode → codes8 / sparse GEMM; prefill-M → Tier-3 / sparse).
  Ran in a dedicated session (cwd = KVarN repo). Depended on G2 items 1–4.
  - **Image**: `vllm-kvarn:sm121-5d36c05-g5` (built from `Dockerfile.kvarn-g5`,
    full 3-stage build). **Supersedes + replaces** the now-DELETED derived images
    (`dgx-vllm-eugr-nightly-mxfp6`, `dgx-vllm-eugr-nvfp4-2of4`) and all prior
    `vllm-kvarn:*` tags — only `eugr-nightly:latest` + this g5 image remain on the DGX.
  - **Fork commits** (branch `g5-serving-home` on the DGX, cut from `931542d`):
    `a1cf265` (port MXFP6 W6A16 + NVFP4 2:4-sparse serving stacks) + `5d36c05`
    (marlin tile-padding backport; = HEAD). PrismaQuant STEP6 committed as
    `a73dae0` (branch `spark-improvements`).
  - **Validation** (`dgx:~/g5-validate/RESULTS.md`, all `--enforce-eager`): MXFP6
    Tier-2 PASS (22/80 MoE groups run MXFP6_E2M3, `fused_moe_kernel_mxfp6` fires;
    ~28 tok/s warm), Tier-3 PASS (`[mxfp6-patch] TIER3 grouped W6A8 path active`),
    HybridQuant PASS (NVFP4 MoE on MARLIN; tile-padding backport proven via
    `marlin_utils.py:238`), AURA dv2 PASS (32K ctx, needle from 15,447-token
    context), KVarN KV combo PASS (`KVARN` backend + `_kvarn_fused_decode_stage1`).
    NVFP4 2:4 SKIPPED at serve (no full servable artifact; covered by Phase-4a
    in-image e2e PASS). Per-artifact serve flags/envs: `KVarN/G5-LAUNCH-MATRIX.md`.
  - **[follow-up]** The image's default FlashInfer CUTLASS NVFP4 fused-MoE is
    broken (`MoERunner.init` 8-vs-7 arg mismatch) → every NVFP4-MoE artifact needs
    `VLLM_USE_FLASHINFER_MOE_FP4=0` + `VLLM_DISABLED_KERNELS=FlashInferCutlassNvFp4LinearKernel`,
    and `VLLM_TEST_FORCE_FP8_MARLIN=1` must NOT be set (FP8-Marlin `orig_dtype`
    bug). cudagraph serving is UNVALIDATED (the crash was in the compiled path) —
    validate before dropping `--enforce-eager`.
- **Priority note**: KVarN e2e smoke (E2 remainder) ranks AHEAD of G2–G4;
  G1 (upstream sync) benefits every track and can run first regardless.
- 8/16-bit 2:4 verdict (researched 2026-07-10): FP16/BF16/INT8 sparse = PTX-legal
  but NO CUTLASS SM120 path, cuSPARSELt GB10-immature → do NOT build.
  FP8/MXFP8_2of4 via CUTLASS sm120_blockscaled_sparse = optional post-G4 tier.
- **External-bot review triage (2026-07-10)**: its upstream port-list is
  SUBSUMED by G1 — UCB_Z, --hook-harvest/--gradient-checkpointing, xlayer
  additivity, MoE-GPTQ renders, damp=1.0+GCV, fused-sibling coherence, NVFP4
  padding all arrive with the origin/main merge; Gemma/fla fixes #4/#6 are
  ALREADY in our fork (9f4a86b). Its offer to build a separate merge plan is
  redundant. Its AURA improvement ideas: joint weight+KV allocation ADOPTED
  (gb10 §1.6 Phase 4, KVarN×AURA research); multimodal visual-tower Fisher =
  valid but deferred (BF16 vision override is deliberate today); ILP-for-DP,
  exact [E,M,N] Fisher streaming, block-Hessian off-diagonals = REJECTED for
  now (DP+7191a7b solver fixes suffice; d7d3e2c + upstream
  expert_empirical_cost.py close most of the MoE cost-accuracy gap at far
  lower cost).
