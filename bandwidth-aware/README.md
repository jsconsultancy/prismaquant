# bandwidth-aware — work products

Non-source outputs for the bandwidth-aware allocation work
(`docs/design/bandwidth_aware_allocation.md` in the repo). Windows is the
source of truth; `tools/sync_bandwidth_work.sh` mirrors this tree to
`nuc-android:~/prismaquant-bandwidth/mirror/`.

- `bench-runs/bench_decode_bandwidth_GB10_20260803.json` — the GB10 decode
  bandwidth measurement recorded into `lane_specs/compressed_tensors.json`.
  BF16 167.4 / FP8 180.9 / NVFP4 135.0 GB/s; BF16 self-check 61.3% of the
  273 GB/s spec peak.
- `ab/traffic_ab.json` — the Qwen3.6-35B-A3B A/B report (5 lambda arms plus a
  matched-bpp byte-only control per arm). **Null result at matched bytes.**
- `ab/traffic_ab_arms.tgz` — per-arm `layer_config.json` + `pareto.csv`.
- `ab/qwen36-35b-a3b-inputs.tgz` — the probe + cost table both arms were
  allocated from (the comparability key's `probe_sha` / `cost_sha`).
- `ab/model_stub/config.json` — MINIMAL reconstructed config. The source model
  is gone from both Sparks; every value is derived from `probe.pkl` or the
  qwen3_5 profile matcher, none guessed. Not loadable as a model.
