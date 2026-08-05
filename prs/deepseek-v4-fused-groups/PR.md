# deepseek_v4: declare the two merged Linears in `fused_groups`

**Not filed. Prepared locally for Jason to submit if he chooses.** Target would be
`RobTand/prismaquant`. Our own tree is fork-only (`jsconsultancy/prismaquant`), where this is
already committed as `64290ff` on `fork/packed-loader`.

## Summary

`prismaquant/model_profiles/specs/deepseek_v4.json` declares `fused_groups: []`. DeepSeek-V4 merges
two Linear pairs at serve time, so the allocator prices halves of one merged Linear independently
and can assign them different quantization families. The resulting artifact **cannot be served** —
the runtime refuses at weight load, after the full probe + cost + export.

## Reproduction

Any `COST_MODE` run of DeepSeek-V4-Flash-0731 through `run-pipeline.sh` to `[4/4]`, then serve the
artifact under gridbook. Observed on vLLM **0.21.1** and **0.26.1** identically, so it is not
version-specific:

```
RuntimeError: prismaquant CB tensor 'layers.0.attn.wkv.weight_scale' resolved to plain bf16
parameter 'model.layers.0.attn.fused_wqa_wkv.weight'. Gridbook requires a native CB Linear ...
Decode-to-bf16 serving fallback is forbidden.
```

On our run, scheme agreement across the merged pair held in 38 of 43 layers and broke in **5**
(layers 9, 10, 11, 12, 42), which came out `nvfp4_cb` / `fp8_e4m3`. A second merge,
`shared_experts.gate_proj`/`up_proj`, was mixed-family in layer 42.

The allocator log states the problem plainly and is easy to miss:

    [alloc] fused-sibling aggregation: 0 groups

## Cause

gridbook 0.8.0 documents the merge in `gridbook/config.py:120-124`:

> DeepSeek-V4 MLA: the q-LoRA down-projection and the joint KV projection are ONE
> `MergedColumnParallelLinear` … `"fused_wqa_wkv": ["wq_a", "wkv"]`

`deepseek_v4.json` is the only spec in the tree that declares no fused groups:

| spec | `fused_groups` |
|---|---|
| `hy_v3` | 3 |
| `qwen3_moe` | 3 |
| `gemma4` | 2 |
| `laguna` | 1 |
| **`deepseek_v4`** | **0** |

`structure.py:308` reads the field and `allocator_candidates`' `_FUSED_SIBLING_MARKER` aggregation
prices a declared group as one DP unit with one format. With nothing declared, that aggregation
never runs.

## Fix

```json
"fused_groups": [
  {"target": "self_attn.fused_wqa_wkv",
   "members": ["self_attn.wq_a", "self_attn.wkv"]},
  {"target": "mlp.shared_experts.gate_up_proj",
   "members": ["mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"]}
]
```

Data-only; no code change.

## Evidence after the fix

    [alloc] fused-sibling aggregation: 86 groups        (43 layers x 2 pairs)

    fused_sibling_group() resolution:
      ...self_attn.wq_a                -> ...self_attn.fused_wqa_wkv
      ...self_attn.wkv                 -> ...self_attn.fused_wqa_wkv
      ...shared_experts.gate_proj      -> ...shared_experts.gate_up_proj
      ...shared_experts.up_proj        -> ...shared_experts.gate_up_proj
      ...shared_experts.down_proj      -> None    (plain w2 rename, correctly not a group)
      ...mlp.experts.7.gate_proj       -> None    (packed group, already whole-group priced)

Scheme agreement `wq_a`/`wkv` **38/43 → 43/43**; shared `gate`/`up` **42/43 → 43/43**.

**The constraint costs nothing.** Same run, same budget:

| | before | after |
|---|---|---|
| `achieved_bits` (target 2.28) | 2.278 | 2.279 |
| predicted Δloss | 1.371e+05 | **1.371e+05** |

Identical objective value to four significant figures — the freedom the DP was exploiting had no
value, it only produced an unservable artifact.

## Suggested follow-up (not in this change)

Assert the aggregation actually happened. `fused-sibling aggregation: 0 groups` on an architecture
whose serving code declares merges is a defect, and today it is indistinguishable from a model that
genuinely has none. A preflight that cross-checks declared merges against the serving contract would
catch this class before the run rather than after the export.
