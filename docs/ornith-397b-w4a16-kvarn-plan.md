# Ornith-1.0-397B on 2× DGX Spark — W4A16 + KVarN detailed plan
*2026-07-05. Owner: Jason. Status: PLANNED — gated behind current 27B cycle + cleanup.*
*Goal: first 397B-class agentic-coding model served on consumer-class GB10 hardware, quantized entirely on our own Sparks (no rented iron).*

## 0. Architecture facts (fetched from the repo config, not assumed)

| Fact | Value | Consequence |
|---|---|---|
| Arch | `Qwen3_5MoeForConditionalGeneration`, 60 layers | same family as our 35B stack — recipes/tooling transfer |
| Attention | **15 full-attn layers** (interval 4), **45 linear-attn** | DFlash blocked (hybrid attn, vllm#40898); KV exists on only 15 layers |
| KV heads | **2** (GQA-2) × head_dim 256 | KV/token is TINY: 30.7 KB BF16, 15.4 KB FP8, ~6.5 KB k4v2_g64 |
| Experts | 512, top-10, moe_int 1024 + shared 1024 | ~386B of 397B params (~97%) live in experts → expert bpp decides fit |
| Active/token | ~12–13B params (10+shared experts + attn + head) | active-bytes law governs decode speed |
| Vocab / ctx | 248,320 / 262,144 | embed+head ≈ 2×1.0B params; 256K native ctx |
| Vision tower | present (1152) | upstream ships it → keep it (do NOT strip; strip-rule is about *re-adding*) |
| MTP tensors | Ornith: **0** (per 35B-family pattern) | spec decode = graft question; base Qwen3.5-397B MTP existence = **open item O1** |

## 1. Memory budget (the fit math)

Per node: 121 GB unified; engine budget at util 0.85 ≈ **103 GB**. Two nodes, PP=2, layers split 30/30.

**Weights (the dominant term).** Experts 386B × bpp/8 + always-active ~10B near-FP8 + embed/head ~4 GB:

| Expert avg bpp | Total weights | Per node | Node margin left | Verdict |
|---|---|---|---|---|
| 4.5 (straight NVFP4 W4A16) | ~228–250 GB | ~114+ GB | **negative** | **field-confirmed failure** ("250GB just for weights… no memory left for KV" — 397B duo thread) |
| ~4.2 (GPTQ W4A16 int4-g128) | ~208–215 GB | ~105 GB | ~10 GB | **field-proven at 428B (MiniMax-M3, TP-2)** — but "not stable… absolute limit of system memory" |
| 3.5 (Fisher sub-4 ladder) | ~183 GB | ~92 GB | ~23 GB | fits with real margin |
| **3.2 (ladder, deeper cold tier)** | **~171 GB** | **~86 GB** | **~29 GB** | **target — the margin that turns edge-demo into stable 256K server** |

→ **HONESTY GATE (added after allocator review):** the Fisher ALLOCATOR is proven (5.2bpp-class artifacts, validated-KL selection, exportable gate) but **no fast sub-4 weight kernel exists in our serving stack** — mainline vLLM Marlin MoE = int4/int8/NVFP4 only. Provable-today floor ≈ **4.125–4.25 bpp** (GPTQ-g128 ct-Marlin, Fisher deciding FP8/BF16 protection placement) = fits at M3-style edge, NOT with the margin below.
→ **R1 — "soft-REAP" expert demotion (Jason 2026-07-05), the sub-4 unlock:** reuse REAP-style expert saliency (activation frequency/Fisher from calib) but DEMOTE not delete — bottom ~25–30% of experts to 2–2.5 bpp, rest int4/NVFP4. Same ~25–30 GB saving as REAP-28, zero router breakage. Kernel gap dissolves by design: **cold experts are rarely activated → a slow dequant-on-hit w2 path (KVarN-fork addition) costs ~nothing in tok/s per the active-bytes law** — hot path stays on proven kernels. This is the differentiator project; until it lands, the 3.2–3.5 ladder rows above are ASPIRATIONAL.
→ **Routes by readiness: (today)** GPTQ/ct-W4A16 ~4.2 bpp Fisher-protected, edge-fit; **(R1)** soft-REAP demotion ladder → real ~29 GB margin. **REAP pruning: REJECTED** (router mis-routing on pruned distributions; field proves unnecessary).
Field reality check (2026-06/07, NVIDIA dev forums): MiniMax-M3 428B GPTQ-W4A16 on 2×GB10 TP-2 = 36 t/s w/ EAGLE-3, teb-hardmode 77 ≈ API baseline, KV ladder fp8→131k / nvfp4-KV→196k / **KVarN→262k (370k observed)** — KVarN's capacity thesis confirmed at scale. Ops cost at that bpp: headless + page-cache clears between launches.

**KV + state (where KVarN plays).** Honest correction to the premise: with 15 KV-layers × 2 heads, KV is small — KVarN doesn't make the model fit; **weights do**. KVarN's real value = concurrency capacity in the margin:

| KV mode | KB/token | 1× 256K session | Sessions per ~8 GB node-margin @128K |
|---|---|---|---|
| BF16 | 30.7 | 8.0 GB | ~4 |
| FP8 (baked scales, B4-style) | 15.4 | 4.0 GB | ~8 |
| **KVarN k4v2_g64** | **~6.5** | **~1.7 GB** | **~19** |

Plus linear-attn state ≈ 94 MB/seq (constant, both nodes) — bounds max concurrency independent of ctx length.
**KV scales get BAKED at export** (B4 lesson — no `--calculate-kv-scales`, portable checkpoint).

## 2. Decode speed estimate (active-bytes law, honest)

Active ≈ 12–13B params/token → at mixed bpp ≈ **~8.5 GB read/token** total, ~4.3 GB/node pipelined.
- **TP-2 over RoCE is the field-proven mode** (M3 thread; the RoCE thread reports 2× inference throughput from RDMA tuning + an **SM121 CUTLASS patch** for NVFP4 multi-node — acquire both). TP-2 halves per-node active-bytes → higher single-stream than PP, at the cost of per-layer allreduce over the 200GbE link. A/B TP-2 vs PP-2 at P2 smoke.
- Single stream raw: ~25–45 tok/s depending on TP efficiency; **M3 comparison point: 36 t/s at 428B with EAGLE-3**
- **Spec decode route = EAGLE-3** (field-proven combo; M3 used an RTN-INT4 EAGLE-3 draft; diminishing returns at long ctx). MTP graft demoted (Ornith ships 0 MTP; embeddings differ from any base we hold); DFlash dead on hybrid attn. Open: obtain or train an Ornith-397B EAGLE-3 draft (community may ship one; training a draft head is not Spark-feasible — watch the forums).
- KVarN k4v2 dequant overhead: measured slower than fp8-KV on 35B; at 397B we are bandwidth-bound so relative cost shrinks — **A/B fp8 vs k4v2 at bring-up (G-bench both, keep per use-case: k4v2 for fleet/capacity, fp8 for latency)**

## 2.5 Field recon updates (2026-07-05 evening — full detail in forum-recon-397b-20260705.md)

- **Fast-start baseline exists:** `Intel/Qwen3.5-397B-A17B-int4-AutoRound` + published TP2 stanza (util 0.91, `kvarn_k4v2_g128`, YaRN×4). Use it for P2 smoke with the REAL model class + as the quality baseline our calibrated build must beat. Measured at 900k ctx: 10.56 tok/s, TTFT 381 s — "1M" is aspirational.
- **KVarN unified-memory bug on Spark** (1M-thread author, patch promised never posted) → new gap: we own an sm121 KVarN fork; fixing it unblocks long-ctx and is the community patch. 
- **Ornith-397B window:** only quant published is uncalibrated RTN (called "virtually useless" by a tool author; scored 92 on NORMAL teb → normal-mode saturates at this scale — **use teb HARDMODE for 397B-class**, M3 precedent 77). No EAGLE-3 draft exists. Base chat template broken → serve with `unsloth.jinja` swap (wolttam post #9: TP2, util 0.88, fp8 KV). One serious calibrated-AutoRound effort is days away (author awaiting fiber) — **our first-mover window**.
- **Calibration validation:** M3's recipe = 427 agentic rollouts (~8M tok) from the target's own API — externally validates the diverse-v3 philosophy. For Ornith-397B: generate agentic-coding rollouts from OUR served Ornith-35B.
- **Ops:** mandatory `sync && echo 3 > /proc/sys/vm/drop_caches` pre-launch at edge-bpp (M3, required not optional).
- **Live lead RESOLVED (recon follow-up):** `aquaman164/MiniMax-M3-AutoRound-3.2bit-longctx` — mixed 2/3/4/8-bit, ~176 GiB ≈ 3.3 bpp, **serves on vLLM 0.23.1 (TRITON_ATTN fallback path)** → mixed-bit ct checkpoints load/serve TODAY. Caveats: sm_120-only tested, **13 tok/s (≈3× slower — whole-model mixed puts HOT layers on slow Triton dequant)**, PPL-only validation, "longctx"=30k. Confirms R1's mechanism AND its thesis: saliency-gated COLD-ONLY demotion is the speed fix nobody has.
- **The field baseline is soft:** Intel's official 397B int4 artifact has **`iters: 0` — RTN, zero calibration** (28.7k downloads, and the 1M-ctx headline rides on it). Same method class as the "virtually useless" Ornith RTN. → A properly calibrated Fisher-protected build should beat the ENTIRE public field on both base-397B and Ornith-397B. Also: actual size 226.4 GB (incl. 13.2 GB undocumented `model_extra_tensors.safetensors`, fp16 shared-expert paths all 60 layers), rev `5d1728a2`; known loader bug: duplicate qweight across shards 39/40 breaks fastsafetensors → use plain `safetensors` load-format. Resource: `github.com/spark-arena/recipe-registry`.
- **O3 ANSWERED — POSITIVE (recon issue #10 was STALE for our fork).** KVarN head_dim-256 (+512, GQA, hybrid) was **already implemented** in our checkout — commit `7b68cea` (2026-06-10, philippebich), and HEAD `7586257` == the already-built serving image `vllm-kvarn:sm121-7586257` (sha-verified) → **the 256 kernel is already in the deployed image, no rebuild needed for correctness.** Unit-validated 2026-07-05 (branch `kvarn-hd256`, 14 gates on GB10: 256 rel_l2 0.00121 ≈ 128's 0.00148 — as exact; k4v2 quant error @256 within 4% of @128). **Serving preset: `kvarn_k4v2_g128` is the ONLY sane 256 preset** (pow2 slot padding at D=256 costs k4v2 +22% but k4v4 +87% bytes/block). Also DONE: `KVARN_FA_SCRATCH_CAP_TOKENS` env fix (the a3refaat-class unified-memory issue) — 1M-ctx Hk=8/D=256 FA scratch **7.7 GiB → 2.0 GiB**, default sizing bit-identical when unset. REMAINING for real 397B serve (task #28, downgraded): chunked windowed-KV FA continuation w/ LSE-merge (so capped chunked-prefill continuations avoid the slow path), end-to-end 397B hybrid smoke (15/60 spec plumbing + Sinkhorn JIT issue #15 under dynamic batching), image rebuild only if baking the env knob. **Net: KVarN ctx-multiplier for 397B is available NOW, not weeks out.**

## 3. Source acquisition — resolve before anything (open item O2)

FP8 repo (`Ornith-1.0-397B-FP8`) reports **810 GB usedStorage — suspicious** (expected ~400 GB). Step 0: pull the file manifest, sum actual safetensors sizes.
- If ~400 GB real → download **on the NUC directly** into the park store (NFS free ~430–495 G; leaves <100 G — accepted, source is deletable/re-downloadable after quant). ~2.5 days at observed ~45 MB/s → **start early, it is the long pole**.
- If genuinely ~810 GB or BF16-only (751 GB) → nothing we own holds it → **hub-streaming mode**: the streaming quantizer reads shards straight from HF with prefetch-and-drop (slower, zero storage). This capability goes into the streaming-calib design regardless (Task #25).
- Quality note: quantizing FROM the FP8 checkpoint (dequant per layer) ≈ near-lossless intermediate; calibration reference = FP8-dequant, stated in provenance.

## 4. Phases, gates, and who/what runs where

**P0 — Drain + cleanup (now → tonight, single Spark).** Finish T6 dv3.2 + bench + reports. Then reclaim local disk (63 G → ~250 G+): delete AgentWorld-BF16 hub copy (66 G, re-downloadable, anchor done), dedupe Ornith-35B local-vs-NFS-scratch copy (65 G), drop restored pq52 (21 G, lives on HF), docker prune (~62 G), stale work dirs. NFS: keep ledger discipline.
**P1 — Streaming quantizer: ADOPT-then-extend, not build (1–2 days, single Spark, Task #25 revised).** The ecosystem already ships low-memory sequential quantization: **llm-compressor GPTQ sequential pipeline** and **AutoRound×llm-compressor with NVFP4/W4A16 MoE support** ("all experts receive data during forward passes"), exporting compressed-tensors that vLLM serves directly. Plan: (a) validate llm-compressor sequential GPTQ-W4A16 + AutoRound-NVFP4 on Ornith-35B on one Spark (memory ceiling + teb vs our HybridQuant 35B numbers); (b) layer our **Fisher allocation on top** via llm-compressor's per-layer scheme maps — Fisher tiers drive which layers get which scheme = the sub-4 ladder with community-maintained plumbing; (c) keep the render-stream/ModelOpt port as fallback only if (a) hits a wall. **GATE unchanged: 35B result must be servable + within noise of the full-load route before any 397B spend.**
**P2 — Spark-2 bring-up + PP=2 smoke (0.5 day, needs 2nd Spark).** Cabling (ConnectX direct), NCCL/RDMA env, Ray cluster inside the serving image, PP=2 smoke with prod-35B artifact; measure inter-node overhead vs single-node baseline. Image parity: build/pull **vllm-kvarn:sm121-7586257 + modelopt overlay on node 2** (KVarN+PP=2 is the untested combo — smoke it here, fallback eugr+fp8-KV).
**P3 — 397B streaming quant (overnight+, single Spark, parallel with P2).** Recipe: Fisher probe (widened, diverse-v3.2 lineage calib) → sub-4 ladder allocation targeting expert-avg 3.2–3.5, always-active ≥FP8, baked KV scales, exportable-to-vllm gate, verify_export + active_bytes gates. Provenance: source revision + FP8-source note + recipe + calib sha.
**P4 — Serve + bench on the pair (1 day).** Stanza: PP=2, W4A16 kernels, ATOMIC=1 (NVFP4/Marlin family, per variance finding — pin in provenance), kv k4v2_g64 vs fp8 A/B, 128K→256K ctx ladder, no reasoning-parser assumptions (check tokens first — Ornith lineage). Bench: full-69 ×2 + fresh session, TCB w/ transcripts, TTFT/tok-s battery via report_bench.py, **capacity test** (max concurrent 128K sessions — KVarN headline), Terminal-Bench-class specialty (Task #26). Compare: nothing else exists at this size on this hardware — the baseline is Ornith-35B quality per watt/$.
**P5 — Iterate per doctrine:** gap eval → (likely) QAT-lite LoRA recovery on the quantized 397B is NOT feasible on-Spark; recovery lever at this scale = calibration/allocation iteration only.

## 5. Risks (ranked)

1. **O2 source size/layout** — resolves in 10 min of manifest reading; drives storage plan.
2. **KVarN + PP=2 untested** — P2 smoke de-risks; eugr+fp8-KV fallback loses capacity headline but not the launch.
3. **Sub-4 quality at 3.2 bpp** on a coding model — mitigations: Fisher placement (our best-understood lever), REAP-28 fallback, bpp ladder bench at 3.2/3.5.
4. **No spec decode** if base-397B MTP absent/graft fails (O1) → single-stream ~23 tok/s stands; still usable, fleet throughput unaffected.
5. **Pipeline bubble** worse than modeled → mitigate with micro-batching ≥2 streams.
6. NFS/network as quant-time bottleneck → hub-streaming prefetch depth tuning; accept longer wall.

## 6. Open items
- **O1:** does base Qwen3.5-397B ship `mtp.*` tensors? (embeddings-compat check vs Ornith before graft hopes)
- **O2:** FP8 repo true manifest (810 GB anomaly)
- **O3:** KVarN k4v2 kernel coverage for head_dim 256 / GQA-2 shapes (grep KVarN kernels before P2)
- **O4:** Ray/NCCL env knobs for GB10 pair in the eugr image (vendor doc pass)

## 7. Decision points for Jason
- **Bring up Spark-2:** not needed until P2 — recommendation: after P1 gate passes (~1–2 days), which matches "wait for this to finish and clean up."
- **Sub-4 ladder vs REAP-28** if bench disappoints at 3.2 bpp.
- **OpenAI key** for specialty-bench judge (Task #26), when we get there.

*Timeline if unblocked: P0 tonight, P1 +2d, P2 +0.5d, P3 overnight, P4 +1d → first 397B tokens on the pair in ~4–5 days; the FP8 download (~2.5d) overlaps P0–P2 if started immediately after O2 resolves.*
