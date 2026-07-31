# DSv4 single-Spark quant — handover (session A, 2026-08-01 ~01:20)

**Objective:** CB-quantize DeepSeek-V4-Flash-0731 with Gridbook so it fits on **one** DGX Spark
(121 GiB unified) and serves on vLLM. Base = upstream `RobTand/gridbook` main, fork only where
measurably better.

> A second session is running concurrently. At handover it owned container `reverent_borg` on
> **dgx** running `capture_moe_acts_dsv4.py --layers 4-4 --nsamples 32 --seqlen 1024` — activation
> capture, which is step 4 of the plan below. Do not kill it; reconcile with that session's notes.

---

## 1. Done and verified

### G2 — gridbook plugin now installs the stacked-CB wrap on DSv4 ✅
Branch `dsv4-support`, commit `a9e6017`, in `dgx2:~/gridbook-serve` (upstream HEAD 1677cf4).
Patch backed up: `dsv4-build/0001-gridbook-plugin-dsv4.patch`. Clean cherry-pick / PR candidate.

Two corrections to the earlier audit, both verified **inside** the container:
- The package is `vllm.models.deepseek_v4` (NOT `model_executor.models.…`), **and its `__init__`
  only re-exports**. Registering the package path silently no-ops against the `__module__` guard in
  `_install_on_module_classes`. The three leaf modules must be named:
  `…deepseek_v4.nvidia.{model,mtp,dspark}` (amd.* added as harmless no-ops).
- `DeepSeekV4DSpark` matches **none** of the four existing `_TOPLEVEL_CLASS_SUFFIXES` → added
  `"DSpark"`, else the drafter loads unwrapped.

Verification: all three leaf paths import and the wrap resolves `DeepseekV4ForCausalLM`,
`DeepSeekV4MTP`, `DeepSeekV4DSpark` (3 classes).

### G1 — MXFP4→BF16 fused-stack loader written and validated ✅
`dsv4-build/dsv4_base.py` (also at `dgx:~/cb-work/dsv4_base.py`). Drop-in for
`cb_encode_295b.Base`; provides `stack(layer, which)` → `(E,2I,H)` gate_up / `(E,H,I)` down, bf16,
dequantizing MXFP4 on the fly (a materialised bf16 checkpoint would be **~554 GB**).

**Nibble order is settled, do not re-litigate.** torch 2.11 has `float4_e2m1fn_x2` and the *view*
works, but **neither CPU nor CUDA convert kernel exists in this build** (CUDA raises a device-side
assert). No statistic can decide the order — swapping a byte's nibbles permutes elements 2i/2i+1
which share a 32-wide scale group, so all group stats are identical. Taken from the engine source:
`vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py:524` — *"E2M1 4-bit values
packed two per byte (low nibble first, then high)."*

**Validated by invariant**, not eyeballing: MXFP4 + E8M0 power-of-2 scales force
`amax(group)/scale ∈ (3,6]`. Measured on `layers.5.ffn.experts.0.w1`: **100%** of groups in range,
45.5% exactly 6, absmax 0.125, mean|W| 0.0194, 12.9% zeros. 0.01 s/expert.

---

## 2. Hard-won facts — do NOT re-derive

**The writer exists.** `dgx:~/hy3-295b-build/cb_encode_295b.py` (2,097 lines) is the "external hy3
encode/pack chain" PrismaQuant's `format_registry.py:777-781` names. It produced two *served,
gated* artifacts (HY3-295B, Laguna-S-2.1). Phases: `codebook → encode → mask → assemble →
configtest`. Its emitted config matches gridbook's loader exactly (`quant_method:"prismaquant"`,
`format:"mixed-precision"`, `codebook_file`, `config_groups[].scheme`, `ignore`, `provenance`).

- `exportable_to_vllm=False` is **not** a blocker — single read site `allocator.py:460-475`, a
  candidate-menu filter that only fires for `target_profile` starting `"vllm"`. Never at export.
- **DANGER:** a CB assignment reaching `export_native_compressed.py` is *silently rewritten to
  BF16* by `_coerce_runtime_legal_assignment:1353` — a ~16 bpp artifact, not an error.
- Do **not** use branch `origin/claude/nvfp4-cb`: its `nvfp4_cb_formats.py` has a near-disjoint
  private API vs HEAD (branch `_lloyd`/`_build_lattice`; HEAD `_cb_gptq`/`_fit_v2_scales`).

**PrismaQuant tree to use = Windows** `D:\Dev-Python Scripts\PrismaQuant`, branch `moe-2of4`,
HEAD `22613fd`. The NUC copy (`spark-improvements`) **lacks the CB encoder entirely**. Synced to
`dgx:~/PrismaQuant` (6.7 MB, no .git/.claude/archive).

**Learned codebooks are mandatory.** Measured on real DSv4 weights on GB10:

| Rung | bpp | lattice NMSE | learned NMSE |
|---|---|---|---|
| K13 | 1.906 | 1.721 | **0.168** |
| K16 | 2.281 | 1.418 | **0.102** |
| K20 | 2.781 | 0.397 | **0.051** |

Lattice NMSE > 1 = worse than emitting zeros → **the "fast tier as a cheap first artifact"
shortcut produces garbage.** Codebook fitting itself is cheap (0.3–1.2 s/tensor); the 80–716 s/layer
cost is CB-GPTQ.
**`encode_tier="quality"` silently degrades to `fast` if no `H`/`X` is passed** — no warning.
Independently reproduced by a second agent: K16 = 1.0116e-1 (mine: 0.102).

**Size (recomputed from all 48 safetensors headers, exact vs disk):** total **155.418 GiB**;
routed experts 137.063 + MTP 10.117 (there are **three** MTP blocks, each a full 256-expert stack)
+ attention 5.030 + shared 1.008 + embed/head 1.973 + other 0.228. Shipped bpw = **4.3895**.
33,024 expert matrices (43×256×3).

| k | bpp | drop MTP | CB the MTP | MTP raw |
|---|---|---|---|---|
| 13 | 1.906 | 69.72 | **74.56** | 79.83 |
| **16** | **2.281** | 81.81 | **87.50** | 91.93 |
| 20 | 2.781 | 97.93 | 104.75 | 108.05 |

**Target = K16, CB the MTP: 87.50 GiB weights + ~5 framework + 1.6 KV@32k ≈ 94 GiB → fits 121 with
~27 GiB headroom.** K20 (~111) is too tight for one box. K24 (122.0) does not fit at all.

**Quality risk (unresolved).** K16 measures **10.2% NMSE, 16.5× worse than NVFP4-RTN@4.5bpp**, of
which **1.53× is specifically the double-quantization penalty** (fitting over subvectors already on
an E2M1 lattice) — never previously measured. Pooling codebooks across experts buys only **0.7%**
(so pooling is fine for *tractability*, useless for quality). CB-GPTQ must close ~16×; GPTQ-class
methods typically buy 1.5–3×. **This is the gap the whole plan rests on and it is not yet measured.**

**Two coexisting quant schemes** — routed experts are MXFP4 `[1,32]` E8M0 (4.25 bpw) governed by
top-level `expert_dtype:"fp4"`. `quantization_config`'s `weight_block_size:[128,128]` +
`scale_fmt:ue8m0` applies **only** to F8_E4M3 tensors (attention, shared experts). Checkpoint uses
`.scale` suffixes; **`weight_scale_inv` appears nowhere (0 hits)**.

**Time budget** (cost scales with routed bytes/layer; DSv4 = 1.78× HY3): C16 ≈ 142–171 s/layer →
**1.7–2.0 h for all 43 layers on one Spark**; dual-Spark ≈ 1 h. C20 ≈ 11.7 h, C24 ≈ 15.2 h.

**Uniform tier skips most of the pipeline:** `make_tier_spec.py --synth-layers 43 --synth-experts
256 --allow-guard-violation` → S1/S2/S2b/S3 (Fisher, cost, allocate, REAP) **all skippable**, and
per R18 an all-CB MoE needs **no S4 NVFP4 export**. Build = recipe → synth tier → activations →
codebook → encode → assemble → serve.

**Calibration:** `diverse-v4.jsonl`, 257 rows, sha256[:16] `0cc0f6b0e7601b90` — verified at
`dgx:~/dq-runs/calibration/`. ⚠️ **NUC copy is LF-normalized and hash-mismatched (`07b17f61…`) —
do not use.** Row 0 is a `__manifest__`; PrismaQuant's loader skips it, ModelOpt's does not.
Activations are captured layer-by-layer on `meta` from the model's **own** `inference/model.py` —
no serving required (chicken-and-egg does not bite). Traps: send only `nn.Parameter` to meta
(meta-ing rope `inv_freq` → silent garbage); close every `safe_open` handle (leaks ~4.7 GiB/layer).
**Expert starvation is the real risk:** 6-of-256 routing wants ~87,381 module tokens/layer; defaults
give 32,768 → ~768 rows/expert vs Kin=4096 → rank-deficient Gram → Cholesky failure → **silent RTN
fallback**. Mitigate via `--expert-token-budget`, `h_shrinkage` λ>0, and gate on the coverage dict's
`min_rows`/`empty_experts`/`rtn_fallbacks`. Do **not** naively raise `NSAMPLES` — it OOM-rebooted a
121 GB box three times.

**Adversarial verdicts (both red-teamed, evidence in session log):**
- **`cb_gemv_v2` → DROP, use upstream.** The "+2.5 tok/s" is a *projection* (operator's own notes
  say "R2 PROJECTION"); only 30.1% of the token is measured, the other 69.9% is an assumed constant
  implying 79.7% of peak with zero overhead. Against upstream's measured 295B anchor the delta
  collapses to +1.72. The smem-dictionary mechanism is **off in 5 of 6 R2 cells** by the kernel's
  own policy (`cb_gemv_v2.cu:468-472`). Header claim is wrong: v2 reads the activation row from
  *global* while upstream's rowpack already stages it in *shared*. Provenance defect: attested
  sha256 is a 569-line file; shipped artifact is 699 lines. Bit-identity re-verified 12/12, but
  against a schedule upstream marks **measured-negative, opt-in-off**.
- **CB fitting prototypes → REFUTED on reproducibility.** `cb_ladder.py:28` points at
  `/models-s2/` which **no longer exists on dgx2**, and dereferences at *import* — taking
  `cb_run.py` and `verify_decode.py` with it. dgx2 host has no torch. All four untracked. **No
  result artifact exists on either box or in backup.** "Bit-exact" is actually `rel <= 1e-2`.
  All measurements were Qwen3.6-35B from BF16/FP8 sources — never a 256-expert MoE, never an
  already-fp4 source. Backed up to `D:\Dev-Python Scripts\Gridbook-JS\encoder-proto-backup\`
  (6 files incl. `cb_gemv_v2.cu`) — they were untracked on one box with no backup, the biggest
  single risk found.

**CB buys fit, not speed.** Active bytes/token only drop 9.2 → 7.6 GB (17%) because dense fp8
attention dominates. Hy3-295B measured **14.6–16.1 tok/s** on GB10, *trailing* GGUF's ~18; ncu says
compute-bound (SM 71% / mem 44%) — "not a bandwidth problem better staging can fix."

---

## 3. Open gaps (must-have to serve at all)

| # | Gap | Where |
|---|---|---|
| **G3** | `quant_method:"gridbook"` disables `DeepseekV4FP8Config`, but gridbook has **zero** block-scale FP8 handling (`weight_scale_inv` 0 hits, `weight_block_size` 0, `scale_fmt` 0, `Fp8Config` 0). Need either CB-quantize every block-FP8 Linear, or add a third delegation arm building vLLM's `Fp8Config` (mirror `_build_ct_config`). | `gridbook/config.py:195-213`, `:389-393` |
| **G4** | `wo_a` reads `.weight`/`.scale` **raw** into `torch.ops.vllm.deepseek_v4_fp8_einsum` — **no plugin can intercept it**. Must stay source-FP8 ⇒ forces G3(b). Same for `nvidia/dspark.py:534` and b12x WO `attention.py:324-332`. | `vllm/models/deepseek_v4/attention.py:530-541` |
| **G5** | `nvidia/model.py:~1024` subscripts `config.quantization_config['scale_fmt']` → our emitted config has no such key → KeyError at model build. Carry the key through the emitter. | `cb_encode_295b.py:1878` |
| **G6** | Namespace: checkpoint `layers.N.ffn.experts.{e}.w{1,2,3}` (no `model.` prefix) vs gridbook's `…mlp.experts.gate_up_proj.cb_qweight` with a load-bearing `.experts.` anchor. | `moe_toplevel_loader.py:114-119` |
| **G7** | `cb_codebooks.pqcb` must be **real bytes, not a symlink**; gate at assemble. | assemble |
| **MEM** | `phase_encode` does `base.stack(...).float()` = **17.2 GB fp32** for a 256-expert fused gate_up (8.6 GB bf16) — against a 20 GB cap plus Hessians. **Needs chunking.** Not yet done. | `cb_encode_295b.py:772` |

**Recommended order:** G5 (minutes) → MEM chunking → G1 one-layer dry run (layer 0, verify fused
shapes + dequant identity) → recipe + synth tier → activations → codebook+encode → assemble → serve
with `PRISMAQUANT_DEBUG_PREFIXES=1` and audit **every** `no-scheme` line before trusting the memory
figure. Gate on **loadability before spending on a full encode** — cheapest possible kill.

Quality (later): down-stack Hessian is *wrong-space* if shared (valid for gate/up only —
`nvfp4_cb_formats.py:686-706`); use `h_shrinkage` λ>0 for rare experts. Do **not** CB the shared
expert or attention (2-D CB lane runs 11.0 GB/s vs 66.6 on grouped MoE; LAG2 lost 8 teb and 15%
decode doing exactly that).

---

## 4. Operational / safety

- **OOM guard installed and PROVEN on both Sparks**: `~/oom-guard.sh`, kills containers prefixed
  `dsv4- gridbook- ab- quant- cb-` when MemAvailable < 9 GB for 3 consecutive 5 s samples. Tested
  end-to-end (killed a guarded container, logged it). **Name every container with one of those
  prefixes** — the stray `reverent_borg` would NOT have been protected.
- Spark-02 was OOM-bricked once this session (sshd could not complete a banner exchange; needed a
  physical power cycle). Cause: an idle 115 GB container + an engine init on the ~5 GB remainder.
- Disk: `dgx:/mnt/usb2t` 781 GB free (**build output goes here**; dgx `/` has only 105 GB and must
  never take it). dgx2 `/` 210 GB free. Budget the **peak** — stage + artifact coexist and an
  artifact cannot span filesystems.
- Container recipe that works: `--gpus all --user 1000:1000 -e HOME=/tmp -e USER=cb -e LOGNAME=cb`
  (getpass fails on uid 1000 otherwise), `-v ~/dsv4-cache:/cache` (image `/cache` is root-owned →
  torchinductor PermissionError), and for multi-proc `-e VLLM_WORKER_MULTIPROC_METHOD=spawn`.
  The image bakes `NCCL/GLOO/TP_SOCKET_IFNAME=enP7s7` which does **not** exist in the container
  netns — override to `lo` for single-node.
- Model: `dgx:/mnt/usb2t/models/DeepSeek-V4-Flash-0731` (full, 48 shards + index + tokenizer);
  identical copy `dgx2:~/models/DeepSeek-V4-Flash-0731` (rsync'd over the 200GbE link, 338 MB/s).
- Engine image `vllm-dspark-runtime:dspark-nvfp4-stage-c` present on **both** Sparks.
- 2-node PP=2 serve plan (if single-box quant fails) is fully specified in the session log:
  vLLM native `mp` multi-node, no ray, `--nnodes 2 --node-rank {0,1} --master-addr 172.16.88.1`,
  PP=2/TP=1, `--kv-cache-dtype fp8` **mandatory** (model asserts), 111 Gb/s measured on the link.

## 5. Side result (not the objective)

ArenaBench on `nuc:8090` is green: 490 tests / 68 must-fail / 69 features / schema 6, launch UI
live, CSRF enforced (F-078) after an adversarial pass found a real login lockout. DeepSeek-V4-Flash
**cloud** benched 84.78/83.33/83.33 (mean 83.82, sd 0.84) — but at temp 0 / `reasoning_effort:none`,
which is **not** the vendor's recommended config (they publish temp 1.0, top_p 0.95, `max` effort).
Qwen3-30B on Spark-01: 81.16/78.26/78.26 (mean 79.23, sd 1.67). 5/69 items flip between identical
repeats — that is the instrument noise floor for any comparison.
**Rotate the DeepSeek API key** (`sk-1429f5…`) — it was in plaintext chat and on disk.
