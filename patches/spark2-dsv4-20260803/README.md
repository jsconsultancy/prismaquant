# Spark-2 DSv4 CB pipeline fixes — 2026-08-03

Three changes that existed **only on Spark-2** (`dgx2:/home/jason/prismaquant-051/`, an unversioned
checkout of PrismaQuant v0.5.1) captured here so a Spark rebuild does not lose them. Sparks get
rebuilt; nothing on them is durable.

They were needed to make upstream's own `run-pipeline.sh` produce a graded CB artifact for
DeepSeek-V4-Flash-0731. Without all three the pipeline refuses to start.

## 1. `run-pipeline-stdout-capture.diff` — a real upstream bug

`run-pipeline.sh:167` resolves the serving profile with command substitution:

```bash
if ! TARGET_PROFILE_RESOLVED="$( ... python3 ... )"
```

The Python block intends exactly **one** line of stdout — the final
`print(resolve_target_profile(...))`. But `detect_profile()` imports the vendored DSv4 config, and
transformers' docstring linter prints `[ERROR] \`n_group\` is part of ...` lines **to stdout** at
import time. Command substitution captures those too, so the resolved value became nine lines of
lint with the profile name glued on the end and never compared equal to any real profile.

Symptom: the pipeline refuses with *"requires the nvfp4_cb serving profile ... resolved to
'[ERROR] `n_group` is part of ...'"*, and **setting `TARGET_PROFILE=nvfp4_cb` does not help**,
because the captured value is corrupt regardless of what you ask for.

Fix: keep only the last line. This is architecture-specific in a nasty way — it bites only models
whose vendored config trips the linter, which is exactly DSv4.

**This one is worth upstreaming.** A more robust variant would have the Python write the answer to
a dedicated fd, or send the lint to stderr, rather than relying on last-line discipline.

## 2. `dsv4-declare-nvfp4_cb-lane.diff` — a judgement call, not a clean fix

`model_profiles/specs/deepseek_v4.json` had `supported_lanes: None`, which resolves to
`['compressed-tensors']`, so preflight refuses `EXPORT_CONTAINER=nvfp4_cb` with:

> An undeclared lane does not fail loudly at serve time — the missing per-architecture loader means
> the runtime **serves uninitialised weights and generates coherent-looking garbage**.

Declared `["compressed-tensors", "nvfp4_cb"]` on the reasoning that `laguna` and `hy_v3` both
declare the lane while carrying **zero** CB-specific profile code (so the requirement is the generic
machinery plus this spec's `shard_regexes`/`naming`, which DSv4 has), and that a CB C16 artifact for
this architecture already serves correctly at 86-89 on tool-eval.

**That reasoning is inference, not proof.** The guard exists to prevent exactly the failure class
this programme already ate once (the "invalid-68", which turned out to be a serve defect).
**Any new DSv4 graded artifact must pass a served forward test and the monotonicity band before its
quality number is quoted.** Backup on the box: `/home/jason/deepseek_v4.json.bak-20260802`.

Note: the diff is ~300 lines because `json.dump(indent=1)` reformatted the whole file. Semantics are
unchanged, but redo this as a minimal edit if it is ever shipped.

## 3. `launch-8fmt.sh` — the working launcher

The run-scoped settings that took five attempts to discover. Beyond the original config it adds:

| setting | why |
|---|---|
| `EXPORT_CONTAINER=nvfp4_cb` | without it the block at `run-pipeline.sh:88-127` that sets **and exports** `CB_CODEBOOK_SOURCE` / `CB_SCALE_CODING` / `CB_SCALE_SWEEP` / `PRISMAQUANT_CB_ENCODE_TIER` is skipped entirely, and the cost stage dies on its fail-closed producer guard |
| `TARGET_PROFILE=nvfp4_cb` | run-scoped rather than changing the spec's deliberately-conservative `default_serving_profile` |
| `PRODUCTION_CACHE=0 PRODUCTION_RECACHE=0` | `export_nvfp4_cb` requantizes the bf16 skeleton and never reads the production cache; building one burns hours rendering bytes that never ship |
| `FORMATS` cut 14 -> 8 | see below |

## The 11-hour lesson

The `EXPORT_CONTAINER` omission did not surface at preflight. It surfaced **after the entire
phase-3 Fisher sweep** — 45 probe shards, 169 backward passes, ~11 hours — because the guard lives
in the cost stage. `run-pipeline.sh` will happily accept twelve `NVFP4_CB_*` formats with
`EXPORT_CONTAINER=compressed-tensors` and say nothing until then.

**A one-comparison preflight check would have saved 11 hours.** That is the second thing worth
upstreaming: if any entry in `FORMATS` starts with `NVFP4_CB_`, require `EXPORT_CONTAINER=nvfp4_cb`
and fail at second one.

## Cost-stage economics (measured, not estimated)

At **14 formats**: shard 0 = 107.8 min, shard 1 = 105 min. Flat — **there is no codebook-reuse
speedup between layers**. 43 layers projected to **~76 h**.

Cut to **8 formats** (`K13..K18` + `FP8_DYNAMIC` + `BF16`). `type_size = 4k + 9` puts K13-K18 at
**1.906-2.531 bpp**, which fully spans `PARETO_TARGETS=2.00,2.15,2.28,2.40,2.55`; `K12` (1.781) and
`K20` (2.781) fall outside every target, and the signed `S13-S16` rungs were dropped.

What survives a `FORMATS` change, verified against the stage stamps:

| artifact | keyed on `FORMATS`? | fate |
|---|---|---|
| `probe.pkl` + 45 probe shards (11 h) | no | **reused** |
| `cb_col_weights.pkl` (412 MB imatrix) | no — only DATASET/NSAMPLES/SEQLEN | **reused** |
| `cost_shard_*.pkl` | **yes** | invalidated, must be deleted |

The cost table is **objective-agnostic** — stage [2/4] emits per-(layer, format) error and bytes,
and stage [3/4] applies the objective in seconds. So one expensive table can be allocated from
twice (byte-budget vs traffic-weighted) with no re-cost. See the bandwidth-aware allocation work.

> **CORRECTED 2026-08-04 — the paragraph above is too strong, and it was tested.** `COST_MODE`
> sets *two* things: `COST_RENDER` **and** `COST_OBJECTIVE` (`aura` → `cached-menu` +
> `aura-adjoint`; `local` → `inline` + `weight-recon`). The render is baked into the measured
> error, so changing `COST_MODE` invalidates the shards. Running `COST_MODE=local` against this
> run's 26 h `aura` table did **not** reuse it — [2/4] restarted measuring from scratch.
> A traffic-weighted objective must therefore be added as a new **objective inside the existing
> render**, not selected through a different `COST_MODE`. Done that way the claim holds.

## Root-owned files

The pipeline container runs as **root**, so `dq-runs/*/artifacts/` and the cost shards come out
`root:root` and cannot be removed as `jason` — deleting the stale shards needed a throwaway
container. This is the `no-root-owned-files` failure mode. Fix with `--user 1000:1000` at the next
clean start; changing it mid-run risks breaking a working job.

---

# Upstream base moved — read before filing

Checked 2026-08-03: the local `origin/main` resolved to `e16302e` ("release/prismaquant-0.6.0"),
and **Jason reports upstream is now at 0.7**. Everything above was developed against the
**v0.5.1** tree deployed on Spark-2. **Nothing here is rebased.** Verify each site still exists at
0.7 before doing anything with it — line numbers are certainly stale, and the profile-resolution
block may have been restructured.

## 2026-08-04 — checked against v0.8.0. Both fixes are STILL NEEDED, and re-applied.

- **Fix 1 (stdout capture) is unfixed upstream.** `run-pipeline.sh:167` still uses the same bare
  command substitution. Still worth upstreaming — see proposal A below.
- **Fix 2 (lane declaration) is still a local divergence.** 0.8.0 leaves `supported_lanes` absent
  and its own `_default_serving_profile_rationale` still calls DSv4's lane *"undecided"*. So this
  remains a judgement call and **the served-forward-test + monotonicity gate stands**.
- Both are re-applied to `dgx2:/home/jason/prismaquant-080` by the idempotent
  `dgx2:/home/jason/patch080.py`, which also validates the JSON after editing and keeps
  `*.bak-pre080fix` backups. Fix 2 is now a **minimal textual insert** rather than the ~300-line
  `json.dump(indent=1)` reformat this directory's diff carries — as the note above asked for.

**What 0.8.0 gives us for free: the DSv4 per-expert → packed-stack export bridge** (`1c748fd`),
five seams, which upstream says had to close *"before a 92 GB export could run"*. Our export is
91.93 GiB and v0.5.1 has none of it; the failure mode is a silent resolver miss that ends in a bare
`KeyError` or an artifact whose expert half is served **unquantized**. The export stage therefore
moves to 0.8.0 — the ~26 h cost table carries over (all plain dicts, identical CB payload schema).
Details and the interlock that stops 0.5.1 before it runs the broken export are in
`24-vLLM/docs/HANDOFF-20260803.md` §5c.

**Proposal B below is still unimplemented upstream at 0.8.0**, and its 11 hours are still buyable.

# The two changes worth proposing upstream

## A. Profile resolution captures import-time stdout (a real bug)

Implemented and running on Spark-2 — see `run-pipeline-stdout-capture.diff`. Symptom, cause and
fix are in section 1 above. The one-line fix keeps only the last line of the capture; a stricter
version would route the answer through a dedicated fd, or send transformers' lint to stderr.

Note the diagnostic trap: because the corrupted string is printed *inside* the lane-gate error
message, the failure reads like a lane/configuration problem. It is a parsing problem, and
`TARGET_PROFILE=nvfp4_cb` does not fix it.

## B. Fail fast when CB rungs meet a non-CB container (proposal, no patch)

`FORMATS` may name `NVFP4_CB_*` rungs while `EXPORT_CONTAINER` stays at its `compressed-tensors`
default. Nothing objects until the cost stage calls
`cb_serialization_context_from_env(require_explicit=True)` and raises

    ValueError: CB cost producer: missing explicit CB producer setting(s)
    ['CB_SCALE_CODING', 'CB_CODEBOOK_SOURCE', 'CB_SCALE_SWEEP', 'PRISMAQUANT_CB_ENCODE_TIER']

because the block that sets **and exports** those four is itself gated on
`EXPORT_CONTAINER == nvfp4_cb`.

The cost stage runs **after** the sensitivity probe. On DSv4-Flash (284B, 43 layers) that refusal
arrived **~11 h into the run**, for a condition decidable before any GPU work starts.

Proposed guard, immediately after the `EXPORT_CONTAINER` default:

```bash
if [[ "$FORMATS" == *NVFP4_CB_* && "$EXPORT_CONTAINER" != "nvfp4_cb" ]]; then
  echo "[pipeline] ERROR: FORMATS requests NVFP4_CB_* rungs but EXPORT_CONTAINER=${EXPORT_CONTAINER}." >&2
  echo "[pipeline]        Set EXPORT_CONTAINER=nvfp4_cb, or drop the NVFP4_CB_* entries." >&2
  exit 2
fi
```

One string comparison, inert for every run that does not mix the two. **Not implemented or tested
anywhere** — it is a proposal, written down so the 11 hours buys something.
