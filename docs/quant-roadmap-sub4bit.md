# Quant roadmap: quality + performance below ~4.5 bpp on GB10 (sm_121a)

Handover doc for the post-July-7 executor (Opus 4.8). Written 2026-07-04 after
the diverse-v3.2 35B run. Grounded in measured results; nothing speculative is
presented as fact. Companion: `plan-chunked-probe.md` (probe infra, SHIPPED),
`beating-quant-baseline-lessons.docx` (27B win), KVarN handover in the KVarN repo.

## 1. Where the quant effort stands (2026-07-04)

| Artifact | Score (teb full-69) | Notes |
|---|---|---|
| prod HybridQuant-NVFP4 (~5.0 bpp, ModelOpt) | **91** | shorts 100/93/93 |
| PrismaQuant v3.2 @ 4.87 | 88 — rejected | K 88, G 67, J 83, L 88, O 83; shorts 100³ |
| PrismaQuant v3.2 @ 5.15 (sibling) | 87 — rejected | G/J back to 100, K back to 81, D 67; **L 88 / O 83 AGAIN**; shorts 100/93/100 |

**The 3-way lesson (2026-07-04, the most important eval finding of the effort):**
per-category single-run deltas of 1-2 scenarios are NOISE — G swung 67↔100 and
K 88↔81 between siblings of the SAME run. Only cross-sibling-consistent deltas
are signal: **L 88 / O 83 in both → the v3.2 family has a real ~3-4 point
deficit vs prod concentrated in Toolset Scale + Structured Output.** Because
it's allocation-independent, the cause is calibration/format/serving-path.
**Top lead:** prod's MoE is W4A16 (Marlin, fp16 activations); candidates are
W4A4 NVFP4 (4-bit activations) — activation error plausibly damages long
structured outputs while short tool calls stay at 100. Isolate with an
NVFP4A16-variant export (format exists in the registry per the June notes).
RETRACTED accordingly: "K-Safety wins are a placement property" (27B n=1 +
35B n=1, and the sibling reverted it). Compressed-tensors bit-stability is
also NOT absolute (5.15 shorts flipped once) — treat ±1 scenario as universal
noise floor; per-category gates need ≥2 full runs per candidate.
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

## 6. Priority queue for Opus (in order — REVISED after the 3-way result)

1. **Chase the L/O systematic deficit** — two-step, and mind the W4A16 flavor trap
   (Jason, 2026-07-04: "W4A16 is still stuck at a performance wall"):
   - **Flavor disambiguation first**: the wall applies to INT4/GPTQ-style
     `wNa16` (256-expert MoE falls off Marlin's fast path). It does NOT apply
     to W4A16-**NVFP4** — prod itself is ModelOpt `W4A16_NVFP4` via
     marlin_utils_fp4 and is the fastest measured config on this box
     (92 tok/s). The Jul-1 nightly has W4A16-FP4 refs in BOTH the ct linear
     and ct MoE schemes. Verify at serve time which kernel engages (startup
     log: MARLIN NvFp4 backend line); do not assume.
   - **Step A (quality diagnostic, speed irrelevant)**: export 4.87
     layer_config with NVFP4→NVFP4A16 (`format_registry.py` act_bits=None
     variant; flip exportable_to_vllm if gated) via the sibling template;
     bench 2× full-69. L/O recovery ⇒ activation precision confirmed as cause.
   - **Step B (ship path if confirmed)**: prefer **FP8_DYNAMIC on the
     implicated layer classes** inside an otherwise-W4A4 allocation
     (FlashInfer FP8 GEMM is native+fast here — no wall risk, already in
     FORMATS) — or full NVFP4A16 IF Step A's artifact demonstrably serves at
     prod-class speed. Never ship a W4A16 flavor without a measured tok/s
     gate ≥ prod−10%.
2. Make per-category verdicts statistical: 2× full-69 per candidate in
   `postquant`/sibling scripts (cheap now), gate on consistent deltas only.
3. Wire agentic scoring into frontier selection (§2.6) + coding eval (§3).
4. 27B A/B (PrismaQuant+v1 vs +v3.2, all else equal) — isolates the
   calibration variable scientifically; doubles as chunking validation.
5. Sub-4 ladder (§4: Step 0 MXFP3 gate; per-expert levers) — aimed at the
   70-100B class, not the 35B.
6. KVarN handover list (other repo) — G1 long-context matrix pairs with any
   promoted artifact.

## Prod-vs-PrismaQuant: what prod actually does "right" (2026-07-04 synthesis)

Not calibration sophistication — ModelOpt's recipe is blunt (uniform W4A16 MoE
+ FP8 linears; no Fisher, no measured selection). Its edge is ONE conservative
format-class choice: **it never quantizes MoE activations** (W4A16), and the
allocation-independent L/O deficit in our W4A4 family points at exactly that
discriminator. Prod also pays for it: ~0.15-0.3 bpp larger, K Safety 81,
±1-scenario nondeterminism (Marlin atomics), TC-42/TC-60 safety criticals.
"Prod is luck" is half-right: it flipped no coins, it just declined the one
risky bet (act4) we took. If the A16 A/B confirms, PrismaQuant placement +
act16 formats should strictly dominate ModelOpt (same conservatism where it
matters + provably better weight placement + smaller + bit-stable) — that is
the hypothesis under test, not an assertion.

**PrismaAURA comparison status:** no AURA Qwen3.6-35B-A3B exists (checked
2026-07-04: rdtand ships only the 27B — beaten in June, 94/93, layer-verified
— and Ornith-1.0-35B, a different base). On the 35B, prod's ModelOpt is the
strongest external reference available.

## Load-hang RCA (prod, 2026-07-04) — mitigation was upgraded to diagnosis

Evidence from the current container's full log history: compile caches WORK
(AOT load, torch.compile 4.5 s/0.15 s; cache dirs populated — the Jul-3
persistence fix held), and **weight loads are bimodal: 7.2 s warm vs 131 s
cold page-cache** for the same 21 GB artifact. Under NVMe contention (quant
render caches write ~90 GB on the same disk) a cold load plausibly stretches
to 15-20+ min and *looks* hung. Historical hang(s) are best explained by the
since-fixed stack-up: cold torch.compile (~7 min, now cached) + nemotron
co-residency (memory pressure, now off) + IO contention + one OOM-kill
mid-load (exit 137, dead-man race, fixed). No unexplained hang exists in the
post-fix evidence. **Watchdog v2** accordingly restarts only on a confirmed
STALL (API≠200 AND container log frozen ≥10 min, 40-min backoff, captures
log tail + free + iostat for the next RCA) — never on slow-but-progressing
loads. Cron every 5 min; log `~/dq-runs/prod-watchdog.log`.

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
