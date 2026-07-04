# Quant roadmap: quality + performance below ~4.5 bpp on GB10 (sm_121a)

Handover doc for the post-July-7 executor (Opus 4.8). Written 2026-07-04 after
the diverse-v3.2 35B run. Grounded in measured results; nothing speculative is
presented as fact. Companion: `plan-chunked-probe.md` (probe infra, SHIPPED),
`beating-quant-baseline-lessons.docx` (27B win), KVarN handover in the KVarN repo.

## 1. Where the quant effort stands (2026-07-04)

| Artifact | Score (teb full-69) | Notes |
|---|---|---|
| prod HybridQuant-NVFP4 (~5.0 bpp, ModelOpt) | **91** | K Safety 81 (weak), ±1-scenario noise (Marlin atomics) |
| PrismaQuant v3.2 @ 4.87 | 88 — REJECTED | **K 88 (+7!)**, but L −12 (guard), G −33/J −17/O −17; bit-stable 100³; tools 16/16 |
| PrismaQuant v3.2 @ 5.15 (sibling) | benching now | more-protected allocation (270 vs 251 BF16) from the SAME run's artifacts |

Standing facts: K-Safety wins are now twice-reproduced by PrismaQuant placement
(27B +11.5, 35B +7) — treat as a property of the method. Compressed-tensors
serving is bit-stable (no Marlin atomic adds) — a reliability WIN vs prod.
Probe infra (v23/v24/v25) removed the N×T memory wall: 64×2048 & 128×4096
probes now run on this box (`PROBE_ACT_HOST_BUFFER/…MEMMAP_MIN_GB/…REPLAY_CHUNK_SAMPLES`).

## 2. THE RATCHET — standing iteration protocol (prevents regression whack-a-mole)

Every iteration must climb, not roll:
1. **Best-known artifact + full scorecard is the baseline** (currently prod@91;
   scorecards in `~/bench/results/teb_*.json`).
2. New candidates bench under the IDENTICAL deterministic recipe
   (`postquant-bench.sh` pattern) → per-category diff, never headline-only.
3. Promotion gate: Pareto-dominance on {A,L guards; targeted axes; no
   untargeted regression > noise (±1 scenario ≈ 12-17% in small categories;
   final ≤3 points)} — or an explicitly signed-off tradeoff.
4. **Reuse before re-run**: a pipeline run yields 7 Pareto candidates; export+
   bench siblings from cached artifacts (`sibling-5p15.sh` is the template —
   filter validated_frontier_kl.json → select converter → recache → export).
5. **Pin-and-reallocate** for targeted fixes: diff the winner/loser allocations
   (config.json config_groups; expand fused projections), take the disagreement
   set, pin suspects ≥FP8 via fixed-format assignment, re-run allocator+export
   ONLY (probe/cost cached). This is how you keep K+7 while repairing G/J/O.
6. **Wire agentic scoring into selection** (highest-leverage open item): the
   bench costs ~13 min; score the top-2/3 KL-frontier candidates agentically
   inside the pipeline instead of trusting the KL kneedle. TODO below.

## 3. Coding capability — close the eval gap FIRST

Tool-calls got the attention; coding regressions (J 100→83, G, O) were caught
only by teb categories. Actions:
- [ ] Add `agentic_eval.py` (its CODE leg executes generated code against
      asserts) to `postquant-bench.sh` and to the promotion gate. Baselines:
      prod = 100/100 (2026-07-03, `ae_qwen35b_prod.json`).
- [ ] Track J/G/O as first-class gate axes alongside A/L/K.
- [ ] If coding regresses persistently at low bpp: raise code+opencode calib
      share (v3.2 = 0.10+0.16) — but per the v2 lesson, diff per-category after.

## 4. Sub-4-bit: honest assessment + the plan for sm_121a

**What competitors do:** Unsloth/DwarfStar sub-4-bit = aggressive MIXED
precision with calibration-driven per-layer bit selection. That is exactly
PrismaQuant's architecture (Fisher × MSE cost → DP allocator → measured-KL
selection). We are not missing a magic format; we're missing the ladder rungs
below NVFP4 being USED well on this box.

**Format inventory on sm_121a (all in the fork already):**
| Format | eff bpp | Serving status on GB10 | Verdict |
|---|---|---|---|
| NVFP4 (W4A4) | ~4.5 | native compressed-tensors kernel, proven | the floor format today |
| NVFP4_2of4 (2:4 sparse) | ~3.5 | **shipped end-to-end** (96fbfd6+8175bcd; sparse mma.sp sm_121a kernel) | allocator never picks it — must PIN |
| MXFP6 tiers | 6 | Tier-2/3 Triton validated but NOT inference-efficient | do not serve; research only |
| MXFP3 / 1-2 bit kernels | 3/1-2 | kernels exist (62b1722), unproven quality | last rung, pin-only |
| W4A16 (GPTQ-style) | 4+ | tried, failed on this stack (`_w4a16_probe`, manifests in `_reclaimed-manifests/`) | deprioritize; NVFP4 dominates it here |

**⚠ 2026-07-04 CORRECTION (Jason): 2:4 sparsity is a DEAD END on this stack.**
Upstream vLLM removed 2:4 sparsity support, and measured serving never
exceeded dense NVFP4 on GB10. Post-mortem on why the theory didn't transfer:
the "sparse mma ≈ 2× dense" figure is compute-bound; DECODE is memory-bound,
where 2:4's real ceiling is the byte ratio (3.5/4.5 ≈ 1.16×), and metadata
decode + ordered-layout overhead consumes it. Carrying custom sparse patches
against a vLLM that dropped the plumbing = permanent divergence tax for a
losing format. → Do NOT invest further; `vllm_patches/nvfp4_2of4` is archive
material (keep committed for the record, do not extend).

**Reframe: what sub-4 is FOR on a 121 GB box.** On the 35B, 4.87→3.8 bpp saves
~4-5 GB — marginal (KVarN KV's 1.56× gives more headroom). Sub-4's real value
is **fitting the next model class up**: a 70-100B-A~10B MoE at ~3.6-4.0 bpp
lands in 32-50 GB and serves comfortably. Aim sub-4 work at that target.

**The revised sub-4 recipe** (mixed, not uniform — uniform sub-4 is how quality dies):
```
TARGET_BITS 3.6–4.2 with formats {BF16, FP8, NVFP4, MXFP3(pinned)}
+ per-expert width levers (the MoE-native path, below)
```
- [ ] **Step 0 — measure MXFP3 Tier-2 serving viability** (the gate for the
      whole ladder): the fork has MXFP3 kernels + throughput tuning
      (commit 62b1722), and Tier-2 dense Triton inline-dequant is
      production-proven on GB10 for codes8 (db2c54c). One bench answers
      whether MXFP3 decode ≥ NVFP4 decode × (3.5/4.5 bytes). If not — stop;
      the ladder below NVFP4 has no serving-fast rung on sm_121a today, and
      sub-4 waits for kernels (or runs on the per-expert levers only).
- [ ] **Step 1 — per-expert, frequency-weighted allocation (MoE-native sub-4,
      needs NO new kernels):** with wide probes (v25) giving real per-expert
      Fisher + routing counts, allocate RARE experts to the lowest servable
      format and hot experts higher. On a 256-expert MoE the routing tail is
      long — effective bpp can cross below 4 while tool/coding quality holds.
      Extension: **expert pruning** — never/rarely-routed experts dropped
      outright (verify router renormalization at serve time first).
- [ ] **Step 2 — MXFP3 pin-set via consensus** (only if Step 0 passes):
      (low h_trace×msw decile) ∩ (small measured MXFP3-ΔKL) ∩ (4-bit in the
      validated allocation); never pin what the reference protected; measured
      binary search with the 13-min bench (surrogates rank, MEASUREMENT decides).

**Why this can beat Unsloth/DwarfStar-class results here:** (a) measured-KL +
agentic-scored selection (they select on proxies); (b) per-expert granularity
+ routing-frequency weighting on a 256-expert MoE — a pinning surface their
uniform-per-layer schemes don't touch; (c) the ratchet prevents shipping a
regression; (d) honest scoping: sub-4 targets bigger-model enablement, where
the quality bar per GB actually pays.

## 5. Generalization to other models (explicit objective)

The pipeline is already model-profile-driven (`model_profiles/`: Qwen3.x,
MiniMax, DSv4, Nemotron-H skeleton). Per-model checklist to reuse everything:
- [ ] Profile exists? (fused-sibling groups, MoE scheme, MTP handling) — else
      write one; validate with `profile.validate()`-style shape checks (gap:
      no such method yet — small TODO).
- [ ] Calibration: reuse diverse-v3.2 builder — swap `--tokenizer` and rebuild
      (audit gate reruns automatically; toy-tool disjointness is universal).
- [ ] Probe scale: 32×1024 floor; widen with v23-25 envs per box RAM
      (memory math: acts = (L+1)·B·T·H·2 bytes; the 121 GB box fits 35B@64×2048).
- [ ] Bench: teb + agentic_eval are model-agnostic (OpenAI API).
- [ ] Nemotron-H profile is a stub — finish before quantizing nemotron models.

## 6. Priority queue for Opus (in order)

1. Read `sibling-5p15` 3-way result → promote/iterate per the ratchet (§2).
2. Wire agentic scoring into frontier selection (§2.6) + coding eval (§3).
3. If 5.15 didn't close G/J/O: pin-and-reallocate (§2.5) from the diff.
4. 27B A/B (PrismaQuant+v1 vs +v3.2, all else equal) — isolates the
   calibration variable scientifically; doubles as chunking validation.
5. Sub-4 ladder (§4 steps 1-3).
6. KVarN handover list (other repo) — G1 long-context matrix pairs with any
   promoted artifact.

## Ops discipline (hard-won; do not relearn)

- Probe OOM guards: `--memory=100g` on pq containers + host RAM watchdog
  (cgroups DON'T contain UVM allocations on GB10).
- Deadman: arm `docker wait <name>` only AFTER the container exists.
- Markers: test file EXISTENCE (`[ -f ]`), never `cat` (empty files match nothing).
- pgrep from ssh: bracket the pattern (`[p]attern`) or you match your own
  command line — this masked a 4.5 h monitor outage.
- Pipeline swap watchdog: `SWAP_GROW_LIMIT_MB` (2048 default) counts growth
  from stage start — co-resident loads (prod restarts!) trip it spuriously.
- `free`-vs-reality on GB10: vLLM's unified-memory allocation shows as "used"
  but releases on container stop; judge by `available` after stopping.
