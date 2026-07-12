# HybridQuant — gaps & optimizations (evaluation 2026-07-04)

Critical review of the production HybridQuant track (ModelOpt NVFP4 + FP8 attn +
FP8 KV) — both the quant workflow/scripts and the vLLM serving config. Grounded
in the actual recipe (`w4a16_nvfp4_mse-fp8_attn-kv_fp8_cast.quant_cfg.yaml`),
`~/hybridquant.sh`, `~/build-opencode-calib.py`, `~/bakeoff.sh`, and the LIVE
prod serving args. Companion to `hybridquant-winning-formula.md` (what works);
this doc is what's missing. Ranked by impact within each half.

Legend: **[H]** high / **[M]** medium / **[L]** low impact · effort in parens.

---
## A. Quant workflow / process / scripts

### A1 [H] Calibration length (512) is 512× shorter than the serving context (262 K) (small)
`--calib_seq 512`, and the OpenCodeInstruct corpus median is ~376 tokens. FP8
attention `input_quantizer` amax and the FP8-KV constant-amax are therefore
estimated on ≤512-token sequences, then deployed at up to 262 144 tokens. Long-
context activation magnitudes (softmax-attn scores, the linear-attn recurrent
state) are simply not represented in calibration → possible FP8 saturation/clip
at high context that **no current test would catch** (teb scenarios are all
short; the only long-context check is a needle, which passed at 120 K but only
probes retrieval, not generation quality). We calibrate at 512, validate at
<2 K, serve at 262 K — the middle is a blind spot.
**Action:** add a long-context calibration arm (a handful of 8 K–32 K samples),
or at least `CALIB_SEQ=4096`, and re-measure long-context *generation* quality
(not just needle) at 128 K/256 K. Cheap to test, potentially the biggest
quality lever nobody has pulled.

### A2 [M] MoE rare-expert calibration coverage is unmeasured (medium)
256 experts, top-k 8, `--calib_size 256` × 512 tok ≈ 131 K token-routings →
~512/expert *average*, but routing is skewed: cold experts may see <50
calibration tokens, so their NVFP4 static (MSE-swept) scales are estimated from
noise. This is the MoE analog of the PrismaQuant "calibration keyhole." The
render/quant never reports per-expert hit counts, so we don't know how bad it is.
**Action:** add a routing-hook that logs per-expert calibration token counts;
raise `calib_size` until the coldest expert clears a floor (e.g. 128 tok), or
adopt frequency-aware calibration. First: just measure the distribution.

### A3 [M] No BF16 (or FP8) reference gate is actually runnable → quant cost is unmeasured (medium)
The validation doctrine's gold standard is quant-vs-its-own-reference, but the
box currently can't load >~30 GiB BF16 (the post-reboot NVRM wall — see
`quant-roadmap-sub4bit.md`). So AgentWorld shipped with scores that can't be
split into "model level" vs "quant cost." **Action:** (a) fix the boot-state
wall (needs a reboot experiment), and/or (b) build a **W8A8-FP8 reference**
(~35 GiB, near-lossless, loads fine) as a standing proxy anchor. Wire whichever
into `bakeoff.sh` as the delta baseline instead of assuming a bare score is
interpretable.

### A4 [M] The active-bytes pre-flight is documented but not a driver gate (small)
`tools/active_bytes.py` predicts decode ceiling from the export, but it's run by
hand. A BF16 always-active layer that should be FP8 (the exact PrismaQuant
failure) ships silently. **Action:** have `hybridquant.sh` run it post-export,
print predicted GiB/token + ceiling, and WARN if any always-active tensor is
> FP8. Would have flagged the visual-tower bloat (A5) automatically.

### A5 [M] Visual tower is unconditionally BF16 → dead weight for text serving (small)
The recipe does `*visual* enable:false` / `*vision_tower* enable:false`, leaving
~2 GiB BF16. For a **text-only** deployment that is pure storage + resident-
memory waste (it inflated AgentWorld's always-active 1.55→2.14 GiB vs prod).
**Action:** offer a `VISUAL=nvfp4|strip|bf16` knob — NVFP4 it (multimodal-lossy
but small) or strip it entirely for a text-only export variant. Saves ~1.5–2 GiB.

### A6 [M] `.quant_summary.txt` is written but never validated (small)
modelopt emits a ~20 K-line per-layer quant report; nothing consumes it. A
post-export parser asserting the format histogram matches recipe intent
(N NVFP4 / M FP8 / visual+MTP BF16) would catch export drift — the class of bug
that bit the ct/PrismaQuant path (`act_bits` silently dropped).
**Action:** add a `verify_export.py` gate to the driver: parse the summary +
`hf_quant_config.json`, assert counts, fail loudly on mismatch.

### A7 [M] Calibration A/B + overfit guard are manual, not in the driver (medium)
Lever 3 of the formula (matched calib + general-metric overfit guard) is
prose; `hybridquant.sh` runs ONE arm. **Action:** optional `--ab` mode that
builds both arms (generic + opencode), runs `value_ppl` (matched code-PPL AND
general-PPL) on each, and prints the "ship the arm that improves matched
without regressing general" verdict automatically.

### A8 [L] Misc: `calib_size 256` uses only 256 of the 600-sample file; each run
re-streams OpenCodeInstruct (no cache); `hf_ptq.py` full-loads BF16 (fine at
35B/121 GB, won't fit >70B — parameterize device_map/offload before scaling up);
no fast post-export PPL smoke to fail-fast before serve+bench.

---
## B. vLLM serving

### B1 [H] cudagraph_mode is forced to PIECEWISE (spec-decode + FlashInfer) (medium)
Live log: `CUDAGraphMode.FULL_AND_PIECEWISE is not supported with spec-decode
for attention backend FlashInferBackend … setting cudagraph_mode=PIECEWISE`.
PIECEWISE has materially higher per-step launch overhead than FULL — a standing
decode-latency tax on the production path. **Action:** measure the tax and the
alternatives: (a) an attention backend that supports FULL graphs *with*
spec-decode (test TRITON_ATTN / FLASH_ATTN), (b) spec-decode-off + FULL graphs
vs spec-decode-on + PIECEWISE — MTP gives +45 %, FULL might give +X %; find the
winning combination empirically. Highest-leverage untested serving lever.

### B2 [H] The recipe's "FP8-KV constant amax" never reaches the checkpoint → forced dynamic (nondeterministic) KV scales (medium)
**Verified 2026-07-04:** the export declares `kv_cache_quant_algo: FP8` but
carries **ZERO baked k_scale/v_scale tensors** (0 kv-scale entries in the
weight map). So the recipe's `kv_fp8_cast` "constant amax" calibration is NOT
materializing static scales — which is *why* prod runs `--calculate-kv-scales`
(without it there are no scales at all). Those dynamic scales are recomputed
from early traffic each session → K Safety flapped 88→81→73→81→88 on
byte-identical weights, costing days of phantom-regression chasing. This is a
genuine **recipe/export gap**, not just a serving flag.
**Action:** get static KV scales BAKED at quant time — check whether modelopt
needs an extra export flag for kv-scale emission, or add a post-quant pass that
computes per-tensor k/v amax on the calibration set and writes `*.k_scale`/
`*.v_scale` into the checkpoint. THEN drop `--calculate-kv-scales` → determinism
+ reproducible evals + the noise doctrine's root cause gone. (Also fixes the
"Checkpoint does not provide a q scaling factor → setting to k_scale" path.)
Highest-value single fix in this doc.

### B3 [M] `VLLM_MARLIN_USE_ATOMIC_ADD=1` trades bit-stability for speed (small)
Non-deterministic accumulation order → the ±1-scenario temp-0 noise floor.
Real speed win, real reproducibility cost. **Action:** with B2 fixed, A/B this
flag off; if the speed delta is small, prefer determinism for the prod eval
lane (keep atomic-add for the latency-critical serve lane if it matters).

### B4 [M] Attention backend FLASHINFER auto-selected; TRITON_ATTN never A/B'd (small)
On sm_121a the optimal decode attention backend is unverified. Pairs with B1
(backend choice gates cudagraph mode). **Action:** ~1 h A/B of decode tok/s +
long-ctx across FLASHINFER vs TRITON_ATTN.

### B5 [M] MTP `num_speculative_tokens=3` untested vs 2/4 (small)
Per-position acceptance 0.95 / 0.84 / 0.72 — token 3 still net-positive;
AgentWorld's higher acceptance (0.92/0.84/0.75, up to 0.99) suggests 4 could pay
there. **Action:** cheap sweep {2,3,4} per model; acceptance-weighted, it's a
free decode win if 4 holds.

### B6 [L] KV headroom is enormous → not a bottleneck (info)
util 0.70 → 57.9 GiB KV, **18.66× concurrency at 262 K**. Confirms (a) KVarN's
capacity play is unneeded here, and (b) util is a free knob: lower it to give
co-resident services headroom without hurting prod, OR raise it only if you
expect >18 concurrent max-context streams. Don't optimize KV capacity.

### B7 [L] Misc: `max-num-batched-tokens 16384` chunks a 200 K prefill into ~13
serial pieces (raise if long-ctx TTFT matters, memory permitting);
structured-output backend is `auto` (pin xgrammar if guided tool-decoding
latency matters); FP8-attn q-scale defaulted (see B2).

---
## Top 5 to action first (impact × cheapness)
1. **B2** — bake static KV scales at quant time, then drop `--calculate-kv-scales` → kills the eval nondeterminism that has polluted every per-category verdict. *Hours to a half-day.*
2. **A1** — long-context calibration arm + long-ctx *generation* quality check (we calibrate 512, serve 262 K). *Half a day.*
3. **B1** — quantify the PIECEWISE-cudagraph decode tax; find a FULL-graph-compatible spec-decode config. *Half a day.*
4. **A6 + A4** — `verify_export.py` in the driver (format-histogram assert + active-bytes ceiling gate). *Hours.*
5. **A2** — measure per-expert calibration coverage; raise calib_size if cold experts starve. *Hours.*

None of these are known to be *wrong* in the current prod build — it wins on
every measured axis. They are the unmeasured risks (A1, A2), the reproducibility
fixes (B2, B3), the decode-perf headroom (B1, B4, B5), and the process
guardrails (A4, A6, A7) that would make the NEXT quant faster to trust and the
formula safer to generalize. Prioritize B2 and A1 — they are the two places
where a real, currently-invisible quality or reliability problem could be
hiding.

## B4: static KV scales — root cause + fix plan (2026-07-05)

**Root cause (confirmed in source, read-only):** our recipes' KV unit
`configs/ptq/units/kv_fp8_cast.yaml` sets `*[kv]_bmm_quantizer` to FP8 with
`use_constant_amax: true` ("FP8 KV cache with constant amax", per recipe
metadata). Constant amax = maxbound (448 for E4M3) → scale ≡ **1.0**, and no
`_amax` buffer is registered on the k/v bmm quantizers. Export
(`unified_export_hf.py:991-994` → `quant_utils.py postprocess_state_dict:975`)
emits KV scales **only** by renaming `k_bmm_quantizer._amax` →
`k_proj.k_scale` / `v_bmm_quantizer._amax` → `v_proj.v_scale` (value = amax/448);
with no `_amax` there is nothing to rename → checkpoint ships
`kv_cache_quant_algo: FP8` with ZERO scale tensors. Not an export bug, not our
dirty patch (which is Nemotron-experts/GB10-placement only) — a recipe-semantics
consequence.

**Worse than nondeterminism:** serving with `--calculate-kv-scales` derives
non-1.0 scales from the first batch, but the quant was calibrated with the cast
at scale 1.0 — so every serve session so far has been a slight
calibration/serving MISMATCH on top of the session noise (K-Safety
88/81/73/81/88 flap).

**Fix (no capture hook, no requant):** bake constant scales that state what the
recipe already assumed: add fp32 scalar tensors
`model.layers.<N>.self_attn.k_proj.k_scale = 1.0` and
`...v_proj.v_scale = 1.0` for every softmax-attention layer (linear_attn layers
have no KV) to the exported safetensors + index. vLLM loads them via
`maybe_remap_kv_scale_name` → `attn._k_scale/_v_scale` (KVarN
`layers/quantization/kv_cache.py:104-106` prefers checkpoint scales when > 0);
drop `--calculate-kv-scales` from all serve stanzas. Result: deterministic
across sessions AND numerically faithful to calibration.

**Execution checklist (next GPU-free window, ~30 min):**
1. Bake script: enumerate `*.self_attn.` layers from the index; append the two
   scalars per layer to the last shard (or a new small shard) + index entries;
   run on prod 35B, AgentWorld, both 27B arms.
2. Verify before serve: `verify_export.py` kv-scale detector flips to PASS.
3. Two pre-checks in the serve smoke: (a) confirm modelopt fp8 constant amax is
   448 (grep `use_constant_amax` handling in modelopt/torch/quantization) so
   scale is exactly 1.0; (b) confirm our CUDA path doesn't hit the `k_scale *= 2`
   branch in kv_cache.py (line ~109 — appears ROCm/fp8-variant-specific).
4. Serve WITHOUT `--calculate-kv-scales`, 2× K-category runs same session +
   1 fresh session: K-flap should collapse; then roll the flag out of prod
   stanza and re-bench prod (n≥2).
5. Longer-term (optional quality lever): switch recipe unit `kv_fp8_cast` →
   calibrated KV amax so scales reflect real K/V ranges (likely small win on
   long-context); requires requant + A/B.
