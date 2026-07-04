# ModelOpt: further optimization levers + Qwen3.5-397B-A17B on a 2× DGX Spark cluster
(evaluation 2026-07-04; grounded in HF metadata pulled today + this week's measured GB10 physics)

## Part A — how the ModelOpt/HybridQuant track can be optimized further

Ranked; ★ = unexplored modelopt-native feature, likely biggest wins.

1. ★ **`auto_quantize` (modelopt's per-layer format search).** We run a FIXED
   recipe (uniform NVFP4 MLP + FP8 attn). modelopt can search per-layer formats
   against an effective-bits budget — the modelopt-native version of what
   PrismaQuant's allocator does, but emitting artifacts vLLM's fast modelopt
   path serves natively (no ct-lane serving traps). This merges the two tracks'
   ideas inside the supported tool. First experiment: 27B/35B auto_quantize at
   prod's effective bits, bench vs the fixed recipe under the ratchet.
2. ★ **AWQ-family scale search (`nvfp4_awq` recipes exist upstream).** We chose
   MSE-sweep over amax and won; AWQ-lite pre-scaling is the next rung on the
   same ladder (protects salient channels using activation statistics). Cheap
   A/B on the 27B: mse vs awq arms, same calib, same harness.
3. **Materialize KV scales at EXPORT (the proper B2 fix).** The recipe's
   `kv_fp8_cast` calibrates constant amax but the export ships no k/v_scale
   tensors → serving falls back to first-batch dynamic scales (session
   nondeterminism, measured). Tonight's capture-and-bake closes it after the
   fact; the durable fix is at modelopt export level (the 3 archived local
   patches already touch `unified_export_hf.py` — extend there, or adopt a
   newer modelopt if it ships kv-scale emission).
4. **Long-context calibration (gap A1).** calib_seq 512 vs 262 K serving is a
   real blind spot at 35B; at 397B (bigger activations, more layers) the FP8
   saturation risk grows. Add an 8-32 K calibration arm once measurable.
5. **Per-expert calibration coverage (gap A2) — CRITICAL at 512 experts.**
   topk-10/512 ≈ 2% expert sampling per token: at calib 256×512 the cold
   experts of a 397B see effectively ZERO calibration; their MSE scales are
   noise. Fix ladder: log per-expert hit counts → frequency-weighted calib →
   or leave cold experts at higher precision (pairs with #1's auto search).
6. **Expert pruning (REAP-style) as a first-class lever.** Public REAP-28
   builds of the 397B prove ~28% expert removal survives. modelopt has prune
   tooling; for Spark-class memory ceilings pruning buys more than any extra
   0.3 bpp of quantization finesse.
7. **Speculative decode as part of the artifact.** MTP-3 measured optimal on
   GB10 (76→93-98 tok/s; MTP-4 hurts under PIECEWISE). DFlash drafts exist
   ready-made for the big Qwens; modelopt can train EAGLE3 drafts when none
   exist. Ship the draft config WITH the quant (card + serve stanza).
8. **QAD/QAT (quantization-aware distillation)** for sub-4: cloud-scale only,
   but it is the honest route to 3.5 bpp-class quality if 2-Spark serving of
   full 397B is the goal (see Part B math).
9. Process (done this week, keep enforcing): verify_export gate, provenance
   stamping, pinned modelopt + archived local patches, exact calib bytes in git.

## Part B — Qwen3.5-397B-A17B on 2× DGX Spark

### The memory law (the only number that matters first)
Per-Spark usable for weights+KV ≈ 121 GB × util 0.85 − ~5 GB runtime ≈ **~98 GB
→ ~196 GB across two Sparks**. The model at NVFP4 (~4.6 bpp): 397 B × 0.575 B
≈ **228 GB weights — DOES NOT FIT comfortably.** Options that DO fit:

| route | est. weights | fits 2×98 GB? | notes |
|---|---|---|---|
| official `nvidia/...-NVFP4(-V2)` as-is | ~225-230 GB | **NO** (≈15% over) | would need util >0.95 + tiny KV — fragile |
| **REAP-28 expert-pruned NVFP4** (public) | ~165-175 GB | **YES, comfortable** | quality cost = pruning, benched by others; fastest path |
| our sub-4 ladder (MXFP3/frequency-weighted experts ~3.5 bpp) | ~175-185 GB | YES | quality risk higher; needs QAD to be honest (Part A #8) |
| full NVFP4 + 3rd Spark | 228 GB / 294 GB | 3 nodes | out of scope |

### Can we QUANTIZE it ourselves? Not on Sparks — and we don't need to.
`hf_ptq` calibration forward-passes the BF16 model: 751 GiB doesn't fit one
Spark (121) or two (242; and modelopt PTQ is not multi-host). Realistic paths:
1. **Start from NVIDIA's official NVFP4(-V2)** — skip weight quantization
   entirely; apply OUR levers on top: capture-and-bake KV scales on the
   cluster (tonight's tooling works on any served model), DFlash/MTP config,
   provenance-stamped eval. This is the recommended path.
2. If the HybridQuant formula (matched calibration + MSE) must be applied to
   the weights: rent one 8×H100/2 TB node for a few hours (modelopt PTQ of
   400B-class is routine there), bring the artifact back. Our recipe, pinned
   modelopt, and committed calib bytes make that a reproducible remote job.
3. Streaming weight-only NVFP4 on one Spark (read-shard→quantize→write) is
   feasible for RTN/MSE weights but cannot calibrate FP8-attn input scales —
   only worth building if (1) and (2) are both unavailable.

### Can we SERVE it on 2 Sparks? Yes in principle — vendor-blessed topology.
Dual-Spark clustering over the built-in ConnectX-7 (200 GbE) link is NVIDIA's
documented use case for ~400B-class FP4 inference. The right topology is
**pipeline parallelism (PP=2)**, not TP: per-token cross-node traffic is one
hidden-state handoff (~8 KB) vs TP's per-layer allreduces (latency-dominated
over any NIC). vLLM supports multi-node PP via Ray.

**Expected decode (active-bytes law, A17B):** ~17 B active × ~0.58 B ≈ 10 GB
reads/token, split ~5 GB/node, pipelined → ~20 tok/s raw single-stream;
with MTP/DFlash at healthy acceptance → **~40-60 tok/s conc1** — genuinely
usable; batch throughput scales further. KV at fp8 ≈ tens of KB/token →
128 K contexts fit in the per-node margin IF the REAP/sub-4 route is taken
(that's WHY the ~15% weight headroom matters).

**Unproven pieces to de-risk (in order):**
1. Physical: second Spark + QSFP cable + NVIDIA dual-node playbook (nccl-tests
   over RoCE between the two CX-7s).
2. vLLM multi-node on the eugr aarch64 image: Ray cluster + PP=2 with a SMALL
   model first (the 35B split 2-way as a smoke test — pointless for perf,
   perfect for plumbing).
3. Then REAP-28-NVFP4 (or official NVFP4 if pruning is rejected) + measured
   bring-up: KV-scale capture-bake, MTP acceptance, provenance-stamped bench.

### Bottom line
- ModelOpt still has real headroom, and the two biggest levers (auto_quantize,
  AWQ arms) are modelopt-native — no ct-lane risk.
- 397B on 2 Sparks: **serving yes (PP=2, vendor-blessed), quantizing no (start
  from NVIDIA's NVFP4 or rent big iron for our recipe)** — and the full-size
  NVFP4 does NOT fit two Sparks; plan around **REAP-28-pruned NVFP4** (exists,
  fits, fastest) or our sub-4 ladder (slower, riskier, more "ours").
- Everything transfers: active-bytes pre-flight, KV-scale bake, MTP tuning,
  provenance discipline — the formula's serving half applies unchanged; only
  the weight-quantization half needs bigger iron than a Spark.
