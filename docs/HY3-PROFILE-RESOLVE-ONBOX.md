> **2026-07-08: ALL ITEMS BELOW RESOLVED.** Verified against the real 597.6 GB
> `tencent/Hy3` checkpoint (downloaded to `/mnt/usb2t/hf`, 99 shards, 47,138-key
> index) + in-container transformers/vLLM source. 32/32 new unit tests green,
> 63/63 full model_profiles regression suite green, validator 7/8 on the real
> checkpoint (the 1 expected "failure" is documented below, not a bug), 8/8 on
> `tiny-random/hy3`. `autoscale` ran clean: `LAYERS_PER_SHARD=1` forced (80
> layers × ~6.26 GB/layer weight, ~16 GB/layer active vs ~31.5 GB budget — lps=2
> would need ~32 GB, doesn't fit). The checklist below is kept as the historical
> record of what had to be verified and how; nothing further to resolve.

# Hy3 profile + serve — RESOLVE-ON-BOX checklist

Source-only authoring is done (Windows repo). These items **cannot be pinned
from the HF source alone** — they need the in-container transformers HYV3 source,
the vLLM registry, or the checkpoint key dump. Resolve each on the DGX/NUC
**before** the 597 GB run. The profile + tests already encode the contract; these
steps fill the blanks and turn the xfail tests green.

**Cheap fixture for all of this:** `tiny-random/hy3` (exists on HF) is a tiny
random-weights HYV3 with the *same* naming as the real model. Pull it on the NUC
and use it to (a) inspect the live module, (b) run the profile tests, and (c)
smoke the streaming install + a 1-layer probe — all without touching 597 GB.

## 1. vLLM has `HYV3ForCausalLM` (serve + auto-derivation gate)
Tencent's README serves Hy3 on vLLM built from main. Confirm the **container's**
vLLM has it (the KVarN image's vLLM must be rebuilt from an hy_v3-capable base):
```bash
python3 -c "from vllm.model_executor.models.registry import ModelRegistry as R; \
  print('HYV3ForCausalLM' in R.get_supported_archs())"
# and read the class attrs the profile auto-derives from:
python3 -c "from vllm.model_executor.models.hunyuan_v3 import HYV3ForCausalLM as C; \
  print(C.packed_modules_mapping); print(getattr(C,'hf_to_vllm_mapper',None))"
```
If the expert leaf names in `packed_modules_mapping` differ from
`experts.{i}.(gate|up|down)_proj`, update `specs/hy_v3.json` `moe.per_expert_regex`
+ `fused_groups`.

## 2. Live HYV3 experts container (packed vs per-expert)
```bash
python3 - <<'PY'
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained("tiny-random/hy3", trust_remote_code=True)
for n, mod in m.named_modules():
    if n.endswith("mlp.experts"):
        print(type(mod).__name__, [p for p,_ in mod.named_parameters(recurse=False)]); break
PY
```
- If it exposes packed `gate_up_proj` / `down_proj` params → set
  `packed_experts.module_class_names` to that class name in `specs/hy_v3.json`
  (drops the `test_packed_expert_module_class_declared` xfail).
- If experts are per-expert `nn.Module`s (no packed param) → the packing bridge
  is a no-op and the probe runs per-Linear (slower, still correct); note it.

## 3. Exact key strings (shared expert / expert bias / MTP)
```bash
python3 - <<'PY'
import json
idx = json.load(open("/path/Hy3/model.safetensors.index.json"))["weight_map"]
ks = list(idx)
def show(pat):
    import re; print(pat, [k for k in ks if re.search(pat, k)][:4])
show(r"layers\.1\.mlp\.(gate|shared)")   # router + shared-expert leaf name
show(r"bias")                              # expert-bias buffer name
show(r"(nextn|mtp|layers\.80)")            # MTP prefix + whether it's MoE
PY
```
- Fix the shared-expert leaf in `fused_groups` (`shared_experts` vs
  `shared_expert`) and the expert-bias pin in `pinned_names`.
- If MTP keys are `mtp.layers.0.*` the spec defaults hold; if they're appended
  as `model.layers.80.*`, set `mtp_layer_prefix`/`mtp_extra_linear_names`.
- If the MTP block carries `experts.{i}.*`, set `moe.per_expert_mtp_regex`.

## 4. HYV3 MTP forward + class names
`build_mtp_module` mirrors Qwen3.5's forward and imports
`transformers.models.hy_v3.modeling_hy_v3.{HYV3DecoderLayer,HYV3RMSNorm}` (the
provisional constants in `hy_v3.py`). Confirm the module path + class names and
that HYV3's MTP forward matches `cat([e,h]) -> fc -> layer -> norm`; adjust and
drop the `test_mtp_module_builds_structurally` xfail. Low-risk while
`MTP_FORMAT=BF16` keeps the head as passthrough.

## 5. Validate before the big run
```bash
# On the NUC, in the container:
pytest tests/test_hy_v3_profile.py -q          # all green except intended xfails

# Built-in validator: 8 consistency checks against a REAL checkpoint (matches /
# vLLM class / fused siblings / name remap / serving profile / packed experts /
# passthrough / MTP) — the right tool once items 1-4 are resolved:
python3 -m prismaquant.model_profiles.validate --model /path/to/tiny-random/hy3
#   EXPECTED ✗ on "packed_expert_param_names cover actual 3D params": Hy3 ships
#   PER-EXPERT on disk (experts.0.gate_proj), so experts.gate_up_proj is absent
#   until the load-time packing bridge runs — same as LFM2.5, NOT a bug. The MTP
#   + name-remap checks go green once items 1-4 land.

# Streaming-install + 1-layer probe smoke on tiny-random/hy3 (proves the packer
# bridge fires end-to-end) BEFORE launching COST_MODE=production-render-stream
# on the real 597 GB source.
```

## 6. Serve prerequisites (`KVarN/serve_hy3_2spark.sh`)
- Rebuild the KVarN image on an hy_v3-capable vLLM (KVARN-RECIPE.md incremental
  Dockerfile pattern) + GB10 NVML patch.
- Cluster the 2 Sparks over ConnectX; `ray start` head+worker; `ray status` = 2
  nodes / 2 GPUs. Set `SPARK_A_IP`/`SPARK_B_IP`/`MODEL_DIR`.
- `eval` mode (fp8 KV, prefix-cache OFF, spec=none) for scoring; `deploy` mode
  (KVarN KV, spec on) for the long-context deployment. Score full-69 vs
  `tencent/Hy3-FP8`, identical `scenario_count` + serve session.
