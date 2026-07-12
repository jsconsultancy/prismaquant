# Quant roadmap: quality + performance below ~4.5 bpp on GB10 (sm_121a)

Handover doc for the post-July-7 executor (Opus 4.8). Written 2026-07-04 after
the diverse-v3.2 35B run. Grounded in measured results; nothing speculative is
presented as fact. Companion: `hybridquant-winning-formula.md` (the prod
recipe + repeatable ModelOpt workflow + active-bytes pre-flight — the baseline
every challenger here must beat), `plan-chunked-probe.md` (probe infra,
SHIPPED), `beating-quant-baseline-lessons.docx` (27B win), KVarN handover in
the KVarN repo.

## 1. Where the quant effort stands (2026-07-04)

| Artifact | Score (teb full-69) | Notes |
|---|---|---|
| prod HybridQuant-NVFP4 (~21.2 GiB stored, ModelOpt) | **91 / 92 / 91** (n=3) | 92 tok/s conc1; categories flap ±1 scenario (A hit 67 once, E 67 once, H 100 once) but the TOTAL is stable |
| PrismaQuant v3.2 @ 4.87 (23.4 GiB stored) | 88 / 89 / 88 / 89 / 89 (n=5, same weights, 3 serve sessions, 2 kernel paths) | 53-55 tok/s; L/O/G/J/K all flapped across sessions — no per-category deficit survives; the ~2.7-pt TOTAL gap vs prod is consistent: ~2 extra scenario drops per run, different ones each time (shallow-margin fragility, not a broken capability) |
| PrismaQuant v3.2 @ 5.15 (sibling) | 87 (n=1) | superseded by the 4.87 analysis |

**Ship verdict (2026-07-04): prod stays.** It dominates on speed (92 vs 54,
active-bytes — see below), storage (~21.2 vs 23.4 GiB), and holds a small but
statistically consistent ~2.7-point quality edge (8 runs, no overlap). The
candidate's path forward is the frequency-weighted reallocation (§6 item 1),
which attacks speed and storage directly and may also close the quality gap
(the BF16 budget freed from always-active layers can buy expert protection).

**The eval lesson, hardened twice (2026-07-04):** per-category single-run
deltas of 1-2 scenarios are NOISE — G swung 67↔100, K 88↔81 between siblings.
We then promoted "L 88 / O 83 consistent across both siblings" to signal and
hypothesized W4A4 activation error. **That is now REFUTED**: the a16-chase
accidentally re-benched the byte-identical 4.87 W4A4 artifact (see the A16
postmortem below) and got **L 100 / O 100 in both full runs** (89/88). So even
cross-sibling consistency at n=1 each is not signal. Doctrine now:
- ≥2 full-69 runs per artifact **per serve session** before any per-category claim;
- the gold-standard noise probe is re-benching identical weights in a fresh
  serve session — costs one serve + 2 runs, settles model-vs-measurement;
- suspect **session-level** variance: `--calculate-kv-scales` derives KV scales
  from early traffic, so numerics can differ per serve session (K went 88 in
  session A → 73/73 in session B on identical weights — consistent *within* a
  session, flipped *between* them). TODO: export static kv-scales or calibrate
  them deterministically, then recheck K.
RETRACTED earlier: "K-Safety wins are a placement property". Compressed-tensors
bit-stability is NOT absolute; ±1 scenario is the universal noise floor.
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

**2026-07-10 (Jason): conditionally SUPERSEDED — GO on NVFP4_2of4.** Re-targeted
at prefill/batch + footprint (not single-stream decode); the fastpath gaps that
consumed the byte-ratio win (per-forward host CUTLASS setup, unfused activation
quant, getenv in hot path) are being fixed, and PrismaAURA gets a real KL-guard +
measured-KL routing. Decisive twin A/B gate defined in
`gb10-lowbit-sparse-optimization.md` §1.6 (accept: prefill ≥1.5×, decode ≥1.0×,
tool-eval within noise, size ≤0.9×). **If the gate fails, this dead-end verdict
stands and the stack re-archives.**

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

1. **L/O chase — EXECUTED 2026-07-04; read the A16 postmortem section.** Net:
   L/O deficit was noise (refuted by byte-identical re-bench); the REAL gap vs
   prod is **decode speed** — W4A4 FlashInfer-Cutlass serves at 53 tok/s conc1
   vs prod's Marlin W4A16 ~92. Standing work items that came out of it:
   - **Chase-2 (launched 2026-07-04, `~/bench/marlin-a16-chase.sh`)**: serve
     the existing 4.87 artifact with nvfp4 kernels pinned to Marlin
     (numerically W4A16, prod's kernel class — knobs in the postmortem).
     Ship gate: tok/s ≥ prod−10% AND 2×full-69 within noise of prod.
   - **Re-baseline prod**: prod's 91 is n=1. Run 2 more full-69 against live
     prod (port 8082, no exclusive GPU needed) before ANY ship verdict.
   - **Real NVFP4A16 export is a pipeline gap** (a16-chase silently produced
     W4A4): `layer_config.py:32 canonicalize_format` maps `nv_fp/bits=4 →
     "NVFP4"` without reading `act_bits` — the a16 transform was discarded at
     recache, export, and config emission. Fixing it properly means threading
     an `"NVFP4A16"` fmt through export_native_compressed.py: FORMAT_SCHEME
     (~:6477, scheme = NVFP4_SCHEME minus `input_activations`), the 2D and
     packed-MoE emit paths (~:4192/:4495 — same tensors, skip
     `input_global_scale`), joint-global + cache-candidate sites
     (`fmt == "NVFP4"` at ~:965, :1291, :5577, :5602, :5618, :5920, :6061,
     :6107 → family-set membership), and the vLLM side needs a ct
     W4A16-NVFP4 scheme the Jul-1 nightly DOES NOT HAVE (see postmortem) —
     so this is only worth doing if chase-2's env-pin route is rejected as a
     ship config, or via `vllm_patches/` backport of upstream's scheme.
   - **FP8_DYNAMIC-mixed fallback** stands if chase-2 fails both gates:
     FP8_DYNAMIC on the former-NVFP4 layer classes (FlashInfer FP8 GEMM is
     native+fast here), at a bpp cost.
2. Make per-category verdicts statistical: 2× full-69 per candidate in
   `postquant`/sibling scripts (cheap now), gate on consistent deltas only.
3. Wire agentic scoring into frontier selection (§2.6) + coding eval (§3).
4. 27B A/B (PrismaQuant+v1 vs +v3.2, all else equal) — isolates the
   calibration variable scientifically; doubles as chunking validation.
5. Sub-4 ladder (§4: Step 0 MXFP3 gate; per-expert levers) — aimed at the
   70-100B class, not the 35B.
6. KVarN handover list (other repo) — G1 long-context matrix pairs with any
   promoted artifact.

## A16-chase postmortem (2026-07-04) — what actually happened, and the knobs it found

The chase was designed as an activation-precision A/B (export the 4.87
allocation as NVFP4A16, bench 2×). It silently didn't happen: the exporter
discarded `act_bits=16` (`layer_config.py:32`) and re-produced the SAME W4A4
artifact — verified byte-identical (tail sha256 of shards 1/3/5; only the
shard-1 header's embedded recipe path differs). What we got instead was more
valuable: **a byte-identical re-bench in a fresh serve session scored 89/88
with L/O/G/J at 100 in both runs** — refuting the L/O-deficit signal — plus
the first candidate decode datum: **53.0 tok/s conc1 / 132 agg conc4** on the
FlashInfer-Cutlass W4A4 path (vs prod Marlin W4A16 ~92). Quality is already
prod-class within noise; **speed is the ship blocker.**

Serving-stack facts established (Jul-1 eugr nightly, verified in-image):
- ct scheme inventory has **NO W4A16-NVFP4**: linear = `w4a4_nvfp4`,
  `w4a4_mxfp4`, `wNa16` (INT trap); MoE = `w4a4_nvfp4`, `wna16(_marlin)`,
  `w4a16_flydsl`, fp8/int8 variants. Prod gets W4A16-NVFP4 only via the
  **modelopt** config path. (An earlier line in this doc claiming ct had
  W4A16-FP4 refs was wrong.)
- BUT Marlin execution is reachable for ct-W4A4 artifacts by kernel pinning
  (Marlin dequants weights to bf16 and ignores act-quant → numerically W4A16):
  - Linear: `VLLM_DISABLED_KERNELS=FlashInferCuteDslNvFp4LinearKernel,`
    `FlashInferCutlassNvFp4LinearKernel,CutlassNvFp4LinearKernel` — Marlin is
    4th in `_POSSIBLE_NVFP4_KERNELS[CUDA]` (kernels/linear/__init__.py:407).
  - MoE: `VLLM_TEST_FORCE_FP8_MARLIN=1` forces the nvfp4 MoE oracle to MARLIN
    (fused_moe/oracle/nvfp4.py); in THIS fork fp8 paths do not read that env,
    so FP8_DYNAMIC layers keep Cutlass FP8.
  - Do NOT use `--moe-backend marlin` / `--linear-backend marlin`: global,
    breaks the unquantized BF16 MTP drafter (same failure as flashinfer_b12x)
    and FP8 kernel selection respectively.
  - `use_a16` linear autoroute exists (`init_nvfp4_linear_kernel`, :881) but
    only engages for weight-only schemes, which ct can't express for fp4 here.

### The 92-vs-53 gap RESOLVED (2026-07-04, same day): active-path bytes, not kernels

Chase-2's Marlin pin decoded at **54.9 tok/s — statistically identical to
FlashInfer's 53.0**. Kernel-invariance was the tell that the bottleneck is
memory, and prod's 92 is real (provenance verified: Jul-3 probes
`marlin-kvscales` 91.9, `prod-fixed` 87.9, `b12x-nomtp` 77.2 conc1, same
probe.sh). The cause is the ALLOCATION SHAPE, measured from safetensors
headers (`active_bytes.py` method — stored bytes, so packed fp4/fp8/scales
counted true):

**CORRECTED 2026-07-04 (the first measurement was against an incomplete hub
snapshot missing shard 1 — model-00001-of-00003, 9.37 GB — which undercounted
prod by ~8.7 GiB; caught while size-checking prod for the HF upload). Numbers
below are from the COMPLETE flat serve-mount dir and the full candidate export:**

| per decoded token | prod | v32 candidate |
|---|---|---|
| always-active (attn/dense/norm) | 1.55 GiB | **3.07 GiB** (BF16) |
| lm_head (read fully each token) | 0.27 GiB | 0.95 GiB (BF16) |
| experts × 8/256 | 0.53 GiB | 0.53 GiB *(identical)* |
| **bytes/token** | **2.34 GiB** | **4.54 GiB** |
| BW ceiling @~210 GB/s | **~90 tok/s** | ~46 tok/s |
| measured (MTP on) | 88-92 | 53-55 |

The prod ceiling (~90) landing on the measured 92 is the tell the model is
right. **The sharpest fact: expert stored bytes are IDENTICAL (16.88 GiB
each — both quantize experts to 4-bit NVFP4 with fp8 scales; A4 vs A16 adds
no stored bytes).** PrismaQuant's Fisher allocation bought NOTHING on the
experts vs ModelOpt's uniform recipe, and spent its whole BF16 budget on the
always-active + lm_head path — exactly the bytes read every token. The entire
speed AND size gap is those 2.2 GiB.

**Size story corrected (was wrong in prod's favor, now only mildly):** true
stored bytes prod **~21.2 GiB** vs candidate **23.4 GiB** (not 12.5 vs 23.4).
Prod ≈ 4.85 bpp-equiv (the original "~5.0 bpp" belief was right; my "~3.1 bpp"
correction was the artifact of the missing shard — retracted). Prod is
smaller by ~2.2 GiB and faster by ~1.7×; both trace to the same 2.2 GiB.

**The allocator gap this exposes (top new work item):** PrismaQuant optimizes
quality per STORED bit with no concept of read frequency. On a MoE,
always-active layers are read EVERY token (256/8 = 32× an expert's
amortized rate), yet the allocator parked BF16 exactly there while matching
prod's expert budget. Fix: price each layer's bits by activation frequency
(a per-token-byte budget or a second constraint), or cheaply approximate with
a format floor.

**Ratchet move EXECUTED and REJECTED (fp8aa, 2026-07-04):** pinned all 240
BF16 always-active/shared entries → FP8 + lm_head FP8, recache+export from
caches (layer_config_fp8aa.json; render cache retains the FP8 renders for
cheap re-export). Results:
- quantized-lm_head export **fails engine init** on the ct path (vLLM rejects
  quantized ParallelLMHead — as the exporter's own `--ignore` docstring warns);
- BF16-head fallback: active 3.58 GiB/token → predicted ~59, **measured 60.1
  tok/s** (active-bytes law, third exact hit) — fails the ≥82 gate; conc4 also
  collapsed 0/8 (unexplained, not pursued);
- root limit: **FP8 storage cannot match prod's 4-bit shared-experts +
  lm_head** (2.10+0.47 vs prod 1.55+0.27 GiB), and the ct stack has no
  servable W4A16 4-bit scheme to close it.
**Conclusion — the ct-track PrismaQuant lane cannot win the 35B serving crown
on this stack.** Its remaining lanes: (a) dense models (active=stored, no
placement trap), (b) backport upstream ct W4A16-NVFP4 via `vllm_patches/`
(then re-run this exact pin with NVFP4A16 on shared+lm_head), or (c) teach
the exporter to emit modelopt-format checkpoints (bigger lift). The 35B
crown holder is HybridQuant/ModelOpt — formula in
`hybridquant-winning-formula.md`, now the default recipe for new MoE models
(first application: Qwen-AgentWorld-35B-A3B, 2026-07-04).

## Prod-vs-PrismaQuant: what prod actually does "right" (2026-07-04 synthesis, REVISED after postmortem)

Not calibration sophistication — ModelOpt's recipe is blunt (uniform W4A16 MoE
+ FP8 linears; no Fisher, no measured selection). The earlier claim that its
act16 conservatism bought QUALITY died with the L/O refutation: on quality,
candidates are within noise of prod (91 n=1 vs 88/89/88). Prod's real,
measured edge is that its blunt uniformity **quantizes the always-active
path** (attn/dense/embed/lm_head all fp8/fp4) — which on a memory-bound MoE
buys BOTH decode speed (2.34 vs 4.54 GiB/token → 92 vs 54 tok/s) AND storage
(~21.2 vs 23.4 GiB), while its experts cost the SAME 16.88 GiB as ours. See
"92-vs-53 RESOLVED" above. "Prod is luck" is now
precisely false: uniform low-bit everywhere is accidentally the right
active-bytes policy; our Fisher-guided BF16 protection was placed exactly
where decode pays 32× the amortized expert rate. Prod still loses on: K
session variance (like us), TC-42/TC-60 criticals, no audit trail. The path
to dominance is unchanged in kind but relocated: keep PrismaQuant placement
WITHIN the experts, force the always-active path to ≤FP8, re-bench. Quality
risk of that squeeze is the open question the next ratchet iteration answers.

**PrismaAURA comparison status:** no AURA Qwen3.6-35B-A3B exists (checked
2026-07-04: rdtand ships only the 27B — beaten in June, 94/93, layer-verified
— and Ornith-1.0-35B, a different base). On the 35B, prod's ModelOpt is the
strongest external reference available.

## Jul-1 nightly CANNOT load >~30 GiB of BF16 weights (found 2026-07-04, AgentWorld validation)

Serving BF16 Qwen-AgentWorld-35B (64.6 GiB, 21 shards) dies **silently at
shard 9-10 (~30 GiB loaded) in 4/4 configs**: util 0.66/0.70/0.80/0.85,
with/without `--enforce-eager`, with/without page-cache drop, with/without
the June env set (TORCH_CUDA_ARCH_LIST etc.). All 21 shards sha256-verified
against LFS. No Python traceback, no host oom-kill; kernel log shows NVRM
`NV_ERR_NO_MEMORY` from `_memdescAllocInternal` when allocations stack.
June's stack served 66 GiB BF16 (Qwopus baseline) at util 0.7. Elimination
matrix (8 rounds, 2026-07-04): util 0.5-0.85 ✗, enforce-eager ✗, page-cache
drop ✗, June env set ✗, `--cpu-offload-gb 45` ✗ (dies EARLIER — pinned
buffers hit the wall sooner), **KVarN image (upstream-0.23.0 loader) ✗**,
**no expandable_segments ✗**. Driver binary unchanged since April
(580.159.03; dpkg shows no nvidia package changes). Conclusion: **platform
BOOT-STATE regression** — the box was rebooted 2026-07-03 09:55 (post-OOM
recovery) and every known-good >30 GiB BF16 load predates it. Largest
successful post-reboot load: ~25 GiB (quantized). NVRM emits
`NV_ERR_NO_MEMORY` from `_memdescAllocInternal` once model allocations
accumulate past ~25-30 GiB. **No serving workaround found.**
**Opus TODO (needs Jason for the reboot):** compare GB10 carveout/module
state pre/post boot (`nvidia-smi -q` memory sections, `/proc/driver/nvidia`,
kernel cmdline, `nvidia-smi conf-compute`/carveout settings, dmesg boot
lines mentioning carveout/UVM sizes); a controlled reboot may restore June
behavior — verify with a 40 GiB dummy load BEFORE relying on it.

Two ops rules earned the hard way today: (1) after `docker stop vllm-server`,
WAIT for `free -g` available ≥90 G before serving big (UVM reclaim lags the
stop by tens of seconds; a 6 s sleep left 47 G and killed a load); (2) any
big-model download must be disk-gated AND serialized against concurrent
export/render writers (a 65 G download died at 96%-full and nearly wedged a
live run).

**Rule 3 (2026-07-04 evening, cost: a full host OOM-wedge + reboot):
NEVER send `prompt_logprobs` requests with long prompts to a vLLM server on
GB10.** A single 128 K-token `prompt_logprobs` completion against live prod
forced full-vocab logits materialization per 16 K prefill chunk (~10 GB fp32
each) + host-side accumulation of 128 K logprob entries on top of prod's 85 G
→ NVRM NO_MEMORY spam (19:33) → `sshd invoked oom-killer` (19:46, box
unreachable) → reboot. Same wedge signature as the June incident. Safe
alternative for positional-quality curves: **decode-logprob curve** — generate
a few tokens with `logprobs` (not `prompt_logprobs`) at increasing context
lengths; the engine then computes one vocab-row per generated token only.
Plain long-prompt generation WITHOUT prompt_logprobs is safe (last-position
logits only). Post-reboot note: GPU boot-state changed again — re-test the
>30 GiB BF16 load wall on THIS boot before assuming it persists.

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
