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
| calib-w4a4.jsonl | e6469c11dc7466b4 | 3.1 MB | June w4a4 experiments |

Builders: tools/build_diverse_calibration*.py, ~/build-opencode-calib.py (DGX).
Rebuilds are APPROXIMATE (streaming filters over drifting HF datasets) — cite
the sha, ship the bytes.
