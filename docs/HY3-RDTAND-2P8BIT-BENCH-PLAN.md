# Bench Plan — rdtand `Hy3-295B-A21B-PrismaQuant-2.8bit-gguf-vllm`

**Status: PLAN ONLY — awaiting Jason sign-off. No download, no serve, no GPU job started.**
Date: 2026-07-12. Author: Opus-4.8 session (KVarN). Competitor reference bench for our Hy3 HybridQuant work.

Companion docs: `HY3-HYBRIDQUANT-PLAN-20260712.md` (our v1), `HY3-GPTQ-DV4-PLAN.md` (our v4).
Memory: `[[rdtand-hy3-prismaquant-reference]]`, `[[g5-3way-bench-findings-2026-07-11]]`, `[[hy3-hybridquant-plan-20260712]]`.
Skills applied: `evaluating-quantized-models` (harness), `bench-dashboard` (publish).

---

## 1. Model-card extract (fetched 2026-07-12)

| Field | Value |
|---|---|
| Base | `tencent/Hy3`, 295B total / 21B active MoE, 80 layers, 192 routed experts, top-8, Apache-2.0 |
| Format | **GGUF, mixed-precision.** Routed experts IQ2_XS / IQ3_XXS / IQ4_XS; attn+shared Q5_K/Q6_K/Q8_0; embeddings Q4_K; norms/router **F32** |
| Method | PrismaQuant (rdtand's) from BF16 source: knapsack over measured per-tensor error + Fisher-probe weighting + **imatrix-weighted** quant + GPU codeword search |
| Size / bpp | **103.7 GB** across 3 shards (44.7 + 44.8 + 14.1 GB); **2.80 bpp** over quantizable weights |
| Target HW | **Single DGX Spark (128 GB unified)** — fits 1 Spark, KV headroom in byte budget |
| **MTP** | **NOT included.** `model.layers.80` dropped — "GGUF serving does not use speculative decoding here." → **no MTP acceptance bench possible; no MTP throughput lever** |
| Quality claims | **NONE.** Only validation = "vLLM loads, greedy+chat coherent on smoke prompts" + bit-exact packing. "Community measurements invited." |
| Repo files | `README.md`, `LICENSE`, 3× `.gguf`, dirs `config/`, `serving/`, `allocation/` |
| `config/` | `config.json` (1.2 kB), `tokenizer.json` (9.53 MB), `tokenizer_config.json` (166 kB), `chat_template.jinja` (10.2 kB), `generation_config.json` |
| `allocation/` | `layer_config.json` (per-tensor precision map — mine for placement comparison) |

## 2. THE serve path (the gate) — resolved from the card + serve.sh + patches

**It is vLLM-only, via an external plugin + live monkeypatches. llama.cpp is explicitly NOT supported for this architecture.** There is therefore **no alternate harness** — if this vLLM path won't stand up on our infra, the bench is blocked (see §8 risk R1).

`serving/serve.sh` (verbatim behavior) runs a Docker container that:
1. `pip install --quiet gguf regex`
2. installs the plugin from a **mounted `/plugin` dir**: `pip install --quiet --no-build-isolation --no-deps --no-cache-dir .`
3. checks `HyV3GGUFAdapter.get_unquantized_modules` exists (adapter currency)
4. runs `container_patches.py` (edits site-packages live)
5. serves:
```
vllm serve /models/hy3.gguf --tokenizer /cfg --served-model-name hy3 \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 12288 --max-num-seqs 2 --gpu-memory-utilization 0.94 \
  --kv-cache-dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser hy_v3 --reasoning-parser hy_v3 \
  --enforce-eager
```

`serving/container_patches.py` monkeypatches **two site-packages files** (hardcoded `python3.12/dist-packages`):
- `vllm/model_executor/models/hy_v3.py` — passes `quant_config` into `VocabParallelEmbedding` so **quantized GGUF embeddings load** (stock vLLM omits it → embed load fails). Plus two debug hooks on `layers.4.mlp.shared`.
- `vllm_gguf_plugin/quantization/utils.py` — debug logging around the skip-check assertion.

**Two hard dependencies the repo does NOT ship:**
- **`vllm-gguf-plugin`** — external package (mounted at `/plugin`); only the thin `hy_v3_gguf_adapter.py` adapter (3.97 kB) is in the repo. **We must source the plugin ourselves** (rdtand's or upstream `vllm-gguf-plugin`); its vLLM-version compatibility is unknown.
- A **stock/pip-layout vLLM** at `/usr/local/lib/python3.12/dist-packages/vllm`. **Our `vllm-kvarn:sm121-5d36c05-g5fi2` is a custom KVarN build** — the module path and internals may differ, so the two monkeypatches may not apply cleanly. HYV3 support exists in g5fi2 (`HYV3ForCausalLM` registered), but **GGUF + the gguf-plugin adapter path is unproven on our image**.

→ **The serve path is real and vLLM-native, but it is NOT drop-in on g5fi2.** It needs the external plugin + patch-path reconciliation. **This must be settled in a GPU-free preflight (§4) before we commit download or GPU time.**

## 3. Coordination / environment (verify, don't re-derive)

- DGX `ssh dgx`, GB10, 121 GB unified, sm_121a. **Prod down by choice.**
- Box **currently running Phase E (BF16 ref PPL)** on the single Spark. **This bench runs AFTER Phase E** — do not contend GPU/USB with it.
- **RCA-safe USB rule:** no large USB writes during any concurrent GPU phase (the [[usb4-enclosure-usb2-fallback]] + dirty-writeback-vs-UVM collision that caused [[gb10-uvm-oom-reboot]]). The ~104 GB download happens **only in a GPU-idle window**.
- Ops rules: no `pkill -f` self-match, no nested-ssh heredocs, detached + markers + NVMe logs, deadman/prod-restore.
- Images: serve `vllm-kvarn:sm121-5d36c05-g5fi2`; quant image not needed here.

## 4. Phase 0 — GPU-FREE preflight (decision gate; do this before anything else)

Cheap, no GPU, no full download. Resolves the §2 serve path. **Stop-and-report after this** if it fails — do not proceed to download/GPU.

1. **Fetch only the small stuff** (~10 MB): `config/`, `serving/`, `allocation/layer_config.json`, `README.md` via `huggingface-cli download --include`. No GGUF yet.
2. **Read the shipped code:** `serve.sh`, `container_patches.py`, `hy_v3_gguf_adapter.py` — confirm exact patch targets and the plugin-install contract.
3. **Locate `vllm-gguf-plugin`:** find the upstream/rdtand source + a version compatible with the vLLM inside g5fi2 (or that we can install `--no-deps` alongside it). **Open question O1 — if we can't source a compatible plugin, the bench is blocked.**
4. **Patch-path reconciliation:** in g5fi2, check where `vllm/model_executor/models/hy_v3.py` actually lives and whether the `VocabParallelEmbedding(quant_config=…)` edit applies to our build's source. Decide: reuse their container recipe as-is (mount plugin + patches into a *plain* vLLM container) vs. graft onto g5fi2.
5. **CPU-only config/tokenizer load** in the chosen container: load `config.json` + `tokenizer.json` + `chat_template.jinja`, confirm HYV3 arch parse + `hy_v3` tool/reasoning parser registration — **no GPU, no weights** (mirrors our standard CPU-preflight).
6. **Decision D-serve — DECIDED (Jason, 2026-07-12): option (b), graft plugin + patches into `g5fi2`.** Rationale: keeps the 2.8-bit on the SAME serve stack as our other benches (max apples-to-apples). **Accepted trade-off = risk R3 (patch-path drift):** `container_patches.py` targets a stock pip `python3.12/dist-packages/vllm` layout; g5fi2 is a custom KVarN build, so Phase 0 must (i) locate g5fi2's real `hy_v3.py` path, (ii) re-point/adapt the `VocabParallelEmbedding(quant_config=…)` edit to our build's source, (iii) confirm `vllm-gguf-plugin` installs `--no-deps` against g5fi2's vLLM version without breaking HYV3. **Fallback if the graft won't take cleanly = option (a)** (rebuild rdtand's plain-vLLM+plugin container) — escalate to Jason before switching.

**Gate:** only if Phase 0 yields a container that CPU-loads the config + registers the parsers do we proceed to download + GPU.

## 5. Phase 1 — Download plan (GPU-idle only)

- ~104 GB, 3 GGUF shards. **Runs only when the GPU is idle** (after Phase E).
- **Target:** disk-check first (`df` NVMe + `/mnt/usb2t`). NVMe is tight (v1 artifact ~167 GB + packed source live). **Prefer USB `/mnt/usb2t`** if the [[usb4-enclosure-usb2-fallback]] link is confirmed at **20 Gbps** (`lsusb -t` FIRST; replug if it enumerated at USB-2.0) — else NVMe if ≥ ~120 GB free.
- **Resumable + marker:** `huggingface-cli download … --local-dir <target>/hy3-rdtand-2p8 --resume-download`; write `HY3_RDTAND_DL_DONE` marker + sha check on completion. Detached + NVMe log.
- **RCA-safe:** no concurrent GPU job during the write; fsync; if USB, verify link speed before and re-check after.

## 6. Phase 2 — Serve config (single Spark)

CPU-preflight (config+tokenizer load in the chosen container) **again on the real artifact metadata** before GPU serve.

- **Start conservative, then match their recipe.** Our doctrine smoke = `--gpu-memory-utilization 0.6 --enforce-eager`, MoE-autotune caps `--max-num-seqs 1 --max-num-batched-tokens 2048`. Their shipped recipe is `0.94 / max-num-seqs 2 / max-model-len 12288 / --enforce-eager`. Plan: **smoke at 0.6** first (load + coherent greedy), then raise mem-util as needed for KV headroom at the bench context length. Watch [[vllm-gmu-real-free-memory-gotcha]] — trust vLLM's own "Free memory" log line, not nvidia-smi math.
- **Flags:** `--kv-cache-dtype fp8` (native, as shipped), `--enable-auto-tool-choice --tool-call-parser hy_v3 --reasoning-parser hy_v3`, `--no-enable-prefix-caching` (harness Rule 1), `--enforce-eager` (GGUF path unproven under cudagraph; also our MoE-autotune-OOM guard).
- **NO MTP / spec-config** — the GGUF ships no MTP layer. (This removes MTP from the battery; see §7.)
- **Max-model-len:** their 12288 is fine for tool-eval; confirm ≥ our longest scenario + expected output.
- **KV dtype note:** GGUF ships imatrix-quant weights; whether it bakes KV scales is unknown. Serve **native fp8** as shipped (per [[mtp-lossy-and-fp8-kv-better]] "serve each model its native KV") — do NOT force bf16.

## 7. Phase 3 — Bench battery (our deterministic harness)

Same recipe/harness as `[[g5-3way-bench-findings-2026-07-11]]` so it is apples-to-apples with our own artifacts. Prefix-cache OFF, temp 0, thinking OFF, solo/parallel-1. **≥2 same-session runs + 1 fresh session** (noise doctrine + session-variance probe). Provenance-stamp every result.

| Bench | Config | Notes |
|---|---|---|
| **tool-eval-bench full-69** | `--backend vllm`, temp 0, `enable_thinking:false`, `--tool-call-parser hy_v3`, prefix-cache off, parallel-1 | **Assert `scenario_count == 69`** before any comparison. Headline = Planning/Safety + coding axes G/J/O. Run `agentic_eval.py` (executes generated code). |
| **MMLU** | tool-eval-bench `--mmlu`, pre-cached `~/data/mmlu/`, n=100, no-think | Do NOT use lm_eval mmlu_pro (truncates). |
| **GPQA-diamond** | n=50 | Matches 3-way methodology. |
| **Throughput** | llama-benchy: decode **c1 + c16**, TTFT c1 | eager (GGUF path); record backend. |
| **MTP acceptance** | **SKIP — N/A** | GGUF has no MTP layer. State explicitly in results. (For our own models we'd use direct two-point wall-clock, not llama-benchy — [[llama-benchy-undercounts-mtp]] — but there's nothing to measure here.) |
| **PPL (optional)** | spec OFF (already off), prefix-cache off | Only if we want a cross-check vs Phase-E BF16 ref; gate the *verdict* on agentic, not PPL. |

**Harness trust gate (Rule 2):** before trusting any number, validate a **known-good reference in-session** on the SAME box/session (e.g. a small already-published model, or our hy3-hq-v1 once co-benchable). If the reference fails its own published gates, the harness is broken — fix it, don't report.

**Publish** (bench-dashboard skill): stamp `_provenance` (image digest, vLLM+plugin version, driver, full serve argv, gguf shard sha), relay DGX→NUC, `ingest_bench.py --key hy3-rdtand-2p8 --family "Hy3" --teb <all runs> …` with `noise_range` from ≥2 runs. Cross-harness rows are not comparable — only publish results from this deterministic recipe.

## 8. Comparison framing (be explicit about the tiers)

- **This is a standalone competitor point, NOT like-for-like with our hy3-hq-v1.** Different bit tiers = size-vs-quality tradeoff:
  - rdtand 2.8-bit GGUF: **103.7 GB, 2.80 bpp, 1 Spark, no MTP, imatrix-GPTQ-family**.
  - our `hy3-hq-v1`: **~179 GB, ~4.79 bpp, 2 Spark, MTP kept, NVFP4/FP8 modelopt_fp4**.
  - rdtand 5.3-bit: ~190 GB, 5.28 bpp, 2 Spark — **also unbenched by them**.
- **Co-bench caveat:** hy3-hq-v1 needs 2×Spark; the 2.8-bit fits 1. They **cannot be served concurrently on 1 Spark** — comparison is sequential/paper until Spark-2 is online. Report the 2.8-bit as its own row; overlay against hy3-hq-v1 numbers when those land.
- **Expected shape:** 2.80 bpp << 4.79 bpp → expect the 2.8-bit to trail on quality; the interesting questions are *how far* it trails for ~1.7× fewer bytes, and whether imatrix-GPTQ-family recovery closes the gap our MSE recipe leaves (relevant to our v4 GPTQ decision).
- **Placement diff:** mine `allocation/layer_config.json` vs our manifest — per §2/§9 of `evaluating-quantized-models`, check whether a tensor they protect (attn Q6/Q8, F32 norms/router) is one we quantize, and vice-versa.
- **Differentiator:** rdtand publishes **zero** quality/throughput numbers for any Hy3 quant. Credible numbers on our trustworthy harness are the publish-first edge (same as Ornith-35B).

## 9. Risks & open questions for Jason

- **R1 (blocking) — GGUF-MoE-in-vLLM may not stand up on our infra.** Serve path needs external `vllm-gguf-plugin` + patches pinned to a stock pip vLLM layout; g5fi2 is a custom build. llama.cpp is explicitly unsupported → **no fallback harness**. Phase 0 preflight decides this before we spend download/GPU.
- **R2 — plugin sourcing (O1).** The repo does not ship `vllm-gguf-plugin`. We must find a compatible version. If none works with a vLLM that also has HYV3 + `hy_v3` parser, bench is blocked.
- **R3 — patch-path drift.** `container_patches.py` hardcodes `python3.12/dist-packages/vllm/...`; may not match g5fi2. Likely cleaner to rebuild their plain-vLLM+plugin container (D-serve option a).
- **R4 — box contention with Phase E.** Bench runs after Phase E; download only in a GPU-idle window; RCA-safe USB.
- **R5 — no MTP.** No spec-decode throughput lever, no acceptance metric — the 2.8-bit's throughput is decode-only; note when comparing to our MTP-enabled models.
- **R6 — is it worth GPU time?** If Phase 0 shows the serve path is llama.cpp-only or plugin-incompatible, escalate to Jason rather than burning GPU on a wedge risk.

## 10. Sign-off question

**Primary (serve-path gate):** Approve **Phase 0 (GPU-free preflight)** — fetch the ~10 MB config/serving/allocation, source `vllm-gguf-plugin`, reconcile the patch path, and CPU-load the config in a candidate container — to determine whether this serves at all on our infra, **before** committing the ~104 GB download or any GPU time? And which serve container do you prefer if both work — **(a) rebuild rdtand's plain-vLLM + gguf-plugin container** (recommended, matches what they validated) or **(b) graft plugin+patches into g5fi2**?

Secondary: confirm this bench runs **after Phase E** and (if plugin works) the full §7 battery on the deterministic harness, published to the dashboard as a standalone 2.8-bit competitor row.
