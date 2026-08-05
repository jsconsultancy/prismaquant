# Calibration dataset manifest (committed 2026-07-04)

The exact bytes used by shipped quants. These were DGX-only until today —
committed because streamed/filtered rebuilds are NOT reproducible (source HF
datasets drift) and a quant without its exact calibration corpus has a
provenance hole (Jason, 2026-07-04).

| file | sha256 (16) | size | used by |
|---|---|---|---|
| diverse-v1.jsonl | cc76f4a13c413398 | 4.6 MB | **PrismaQuant-5.2 27B (the June PrismaAURA-beater, teb 94)** — Fisher probe + KL selection; NOTE the calibration keyhole (probe consumed 32x1024 ~3% of it; discovered 2026-07-03, applies retroactively) |
| diverse-v1-text.jsonl | be80ee4e83c815d1 | 5.5 MB | HybridQuant 35B "mse" generic A/B arm (June) |
| opencode-v1.jsonl | c94dc70743c5cee7 | 0.96 MB | **HybridQuant prod 35B + AgentWorld** (mse-opencode winning arm, 256x512) |
| diverse-v2.jsonl | 4472dd7e096d6182 | 4.1 MB | 27B HybridQuant dv2 re-runs (June 29-30) |
| diverse-v3.1.jsonl | 5aa053aafae9b6db | 4.1 MB | v3 iteration (superseded) |
| diverse-v3.2.jsonl | 8cea4360d2f7bfe2 | 4.0 MB | PrismaQuant v3.2 35B run; leakage-audited (12-gram vs bench); q27b diverse arm A/B (2026-07-04) |
| diverse-v4.jsonl | 0cc0f6b0e7601b90 | 5.0 MB | **most tool-call-dense corpus** (2026-07-12): 257 rows, `"parameters"`=2189, tool_call=1757, `<tool`=1673, assistant=781 (vs v3.2 657/1020/918/520). Built as the agentic/function-calling calibration; staged for the **Hy3 tool-call A/B** vs opencode-v1. `__manifest__` row 0 = `{"version":"diverse-v4"}`. |
| calib-w4a4.jsonl | e6469c11dc7466b4 | 3.1 MB | June w4a4 experiments |
| diverse-v4-modelopt.jsonl | b52bc248c1af9cbb | 5.2 MB | diverse-v4 with the row-0 `__manifest__` header stripped (256 rows) — the form `hf_ptq.py` eats directly. Same content. **Committed 2026-08-03**, previously DGX-only. |
| diverse-v4.1-modelopt.jsonl | fb7da5a44de4c7e2 | 3.3 MB | 2026-07-16, builder `build_dv41.py`: **160 diverse-v4 rows + 96 `qwen36-agentic-sft-v3` rows rendered through Qwen3.6's chat template**, seed 13. Used by `quant-qwen36-gptq-dv41`. **Committed 2026-08-03** — had existed only on Spark-01. ⚠️ **Measured weaknesses** (`ModelOpts/inkling/docs/CALIBRATION-DV41-ANALYSIS.md`, 2026-08-03): it SUBSTITUTES rather than adds — math-bearing 81.2%→**52.7%** (added rows are 4.2% math); instruction rises to 53.9% but **100% of added rows** are one monotone frame; median row 16,237→13,224 ch (substituted rows **3,244**); corpus mass −36.6%; and **39/256 rows (15.2%) cannot fill `CALIB_SEQ=512`** (diverse-v4: zero). **37.5% of rows carry Qwen `<\|im_start\|>` tokens — NOT portable to another model family.** |
| inkling-v1.jsonl | 6dddd3515925ef46 | 4.7 MB | 2026-08-03, builder `build_dv42_inkling.py --agentic-frac 0.15`. The dv4.1 repair: token-length floor (no row under `CALIB_SEQ`), math floor 0.75, instruction floor 0.31, agentic share capped at 15%, agentic rows rendered through **Inkling's own** template with `reasoning_effort=none` (the template defaults to **0.9**). Beats dv4.1 on every measured axis — tool_call 41.4% (dv4.1 38.7%), math 78.9% (52.7%), instruction 31.2% (53.9% monotone), 0 short rows (39), 0 Qwen tokens (37.5%). Deterministic, verified byte-identical across two runs. **Composition measured; quality NOT validated — no bench was possible.** |
| laguna-m1-v1.jsonl | cbc3963bb7c75ded | 4.3 MB | 2026-08-04, builder **`build_dv42.py`** (the model-agnostic generalisation of `build_dv42_inkling.py`) `--family laguna --agentic-frac 0.15 --tmpl-kwarg enable_thinking=false`. For `poolside/Laguna-M.1`. Agentic rows rendered through **Laguna's own** template — its control tokens are `〈\|EOS\|〉` (full-width brackets), sharing nothing with Qwen's `<\|im_start\|>`. math 81.6% (dv4 81.2%, dv4.1 52.7%), instruction 43.4%, agentic 14.8% (22 SFT rows rejected by the length floor), **0 rows below `CALIB_SEQ=512`** (min 655 tokens), **0 foreign control tokens**. `SELF-CHECK OK`. ⚠️ Loading M.1's tokenizer warns `fix_mistral_regex=True`; measured, the flag shifts 111/256 rows by **+703 tokens total (0.07%)** and vLLM never sets it, so calibration and serve agree at the default `False`. **Composition measured; quality NOT yet validated by bench.** |

**Chat-template portability (added 2026-08-03, extended 2026-08-04).** A corpus containing one model's control tokens
does not transfer to another family. dv4.1 is 37.5% Qwen-templated; Inkling uses
`<|message_user|>` / `<|content_invoke_tool_json|>` / `<|content_thinking|>` and shares no
delimiters. Rendering agentic rows through the *target* model's template is the right method — it
just has to be re-done per target. Check `tmpl_*` counts with
`ModelOpts/inkling/tools/diff_calib.py` before reusing any corpus on a new model family.

**Schema note (verified 2026-07-12):** diverse-v2…v4 are `{"text": ...}` per row (modelopt-compatible) EXCEPT **row 0 is a `{"__manifest__": {"version": ...}}` header** that has no `text` key. Strip row 0 (or make the loader skip a row lacking `text`) before feeding `hf_ptq.py` — otherwise the first calib sample errors. opencode-v1 / diverse-v1* have no header row.

Builders: tools/build_diverse_calibration*.py, ~/build-opencode-calib.py (DGX).
Rebuilds are APPROXIMATE (streaming filters over drifting HF datasets) — cite
the sha, ship the bytes.
