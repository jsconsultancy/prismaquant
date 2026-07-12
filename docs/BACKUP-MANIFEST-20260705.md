# DGX code backup — 2026-07-05

Backup of irreplaceable source/patches/scripts that existed only on the DGX Spark
(`gx10-6d9f`), taken while `pq-qwen27b-stock-pq52-dv32` was running on GPU (disk/network
work only, GPU untouched). Weights excluded from every artifact
(`*.safetensors`, `*.bin`, `*.gguf`, `*.pt`). Total: **9 artifacts, 160,263,834 bytes
(~153 MiB) unique data.**

Staged from `/tmp/dgx-code-backup-20260705/` on the DGX, sha256 recorded at creation
time in `SHA256-MANIFEST-20260705.txt` (co-located with the artifacts in every home).

## Artifacts × homes × sizes

| Artifact | Size | sha256 (first 16 hex) | NFS park | NUC home | Windows |
|---|---|---|---|---|---|
| `kvarn-allrefs-20260705.bundle` | 43,779,507 | `87700432d5777df1` | Y | Y | Y |
| `kvarn-worktree-20260705.tgz` | 88,505,838 | `646183526ce2a414` | Y | — | — |
| `modelopt-dirty-full-20260705.patch` | 5,838 | `74498b77b91de440` | Y | Y | Y |
| `modelopt-untracked-20260705.tgz` | 19,015 | `c916ce9f95e8dc96` | Y | Y | Y |
| `modelopt-untracked-list-20260705.txt` | 802 | `4c07efbefd4acd6b` | Y | Y | Y |
| `prismaquant-fork-20260705.tgz` | 16,251,083 | `c271f1ed19fa6005` | Y | — | — |
| `bench-tooling-20260705.tgz` | 105,926 | `2e12ea97a8fa641a` | Y | Y | Y |
| `ops-scripts-20260705.tgz` | 96,520 | `6fc1271ef2bcc2af` | Y | Y | Y |
| `calibration-20260705.tgz` | 11,498,442 | `d38935dfbba67df1` | Y | — | Y |

(Windows omits the two bulk working-tree tars — `kvarn-worktree` and `prismaquant-fork`
— per the "compact set only" rule; NUC omits those two plus `calibration` to keep the
second-home copy to the smallest-necessary set. Full sha256 values: see
`SHA256-MANIFEST-20260705.txt` alongside the artifacts in every home.)

**Homes:**
- NFS park (bulk home, all 9): `/mnt/nuc-park/dgx-code-backup-20260705/`
- NUC home (2nd physical box, 6 of 9): `jason@192.168.108.232:~/dgx-code-backup-20260705/`
- Windows (compact set, 7 of 9): `D:\Dev-Python Scripts\_dgx-backups\20260705\`

## Restore commands

**KVarN** (branch `kvarn-hd256`, HEAD `931542d`; `main` HEAD `7586257` — the commit the
built `vllm-kvarn:sm121-7586257` serving image was built from):
```
git clone kvarn-allrefs-20260705.bundle KVarN-restored
cd KVarN-restored && git checkout kvarn-hd256
# The 4 untracked files (Dockerfile.fixversion, Dockerfile.kvarn, Dockerfile.kvarn-update,
# gb10_nvml_patch.py) are NOT in git history — restore them from the worktree tar instead:
tar xzf kvarn-worktree-20260705.tgz -C /tmp/kvarn-untracked-check
cp /tmp/kvarn-untracked-check/KVarN/Dockerfile* /tmp/kvarn-untracked-check/KVarN/gb10_nvml_patch.py KVarN-restored/
```
Build provenance: `~/build-kvarn.sh` (home-root ops script, backed up in
`ops-scripts-20260705.tgz`) invokes `docker build -f Dockerfile.kvarn -t vllm-kvarn:sm121 .`
from `~/KVarN` — that Dockerfile is the same untracked `Dockerfile.kvarn` captured above.

**Model-Optimizer** (base commit `9048d13b86e537ce42323c586d13d0f085304032`, clean
checkout of `main` at that SHA, then):
```
git apply modelopt-dirty-full-20260705.patch    # 3 modified tracked files
tar xzf modelopt-untracked-20260705.tgz -C .    # 9 untracked files (12 total dirty)
```

**prismaquant-fork** (not a git repo — plain tree):
```
tar xzf prismaquant-fork-20260705.tgz -C ~/prismaquant-fork-restored
```

**Bench tooling** (`~/bench/*.py`, `*.sh`, configs — `results/`, `logs/`, `__pycache__/`,
`.llama-benchy-venv/` excluded as instructed):
```
tar xzf bench-tooling-20260705.tgz -C ~/bench-restored
```

**Ops/night scripts** (116 files from `~/*.sh`):
```
tar xzf ops-scripts-20260705.tgz -C ~/ops-scripts-restored
```

**Calibration datasets** (`~/dq-runs/calibration/*.jsonl` + build scripts/logs,
`.venv-calib` excluded):
```
tar xzf calibration-20260705.tgz -C ~/dq-runs-restored
```

## Findings

**1. Model-Optimizer patch drift — NONE.** The freshly generated
`modelopt-dirty-full-20260705.patch` is **byte-identical** to the already-archived
`D:\Dev-Python Scripts\PrismaQuant\docs\modelopt-dirty-20260705.patch`. Both are 105
lines covering the same 3 files (`examples/llm_ptq/example_utils.py`,
`modelopt/torch/export/unified_export_hf.py`, `modelopt/torch/opt/dynamic.py`). The
archive is current — no drift to remediate. (The older
`modelopt-local-patches-20260704.patch`, also 105 lines, was not diffed byte-for-byte
against today's since the -05 archive already matches exactly; both predate no known
Model-Optimizer changes made since.) Dirty-file count reconciled exactly: 3 modified +
9 untracked = **12**, matching the expected count.

**2. prismaquant-fork vs Windows PrismaQuant divergence — 3 DGX-only files.**
Restricting the comparison to `tools/` and `prismaquant/` (per instructions) and
normalizing sort locale (`LC_ALL=C`) to get a reliable diff:
- `prismaquant/format_registry.py.bak-2of4` — DGX-only, a `.bak` file
- `prismaquant/layer_config.py.bak-2of4` — DGX-only, a `.bak` file
- `tools/build_diverse_calibration_v2.py` — DGX-only, an actual tool script not
  present in the Windows source-of-truth tree

All 3 are captured by `prismaquant-fork-20260705.tgz`. The `.bak` files are low-risk
(clearly superseded snapshots), but `build_diverse_calibration_v2.py` looks like real
tool work that never made it back to Windows — worth Jason's judgment call on whether
to promote it. (Windows has 9 files under those same two dirs that the DGX fork lacks —
expected, since Windows is source-of-truth and normally runs ahead; not a backup gap.)

**3. Calibration datasets missing from Windows — 1 file.**
`diverse-v3.2-modelopt.jsonl` existed only on the DGX
(`~/dq-runs/calibration/`), not in `D:\Dev-Python Scripts\PrismaQuant\calibration-datasets\`.
It is the modelopt-specific variant of the v3.2 set. Now captured in
`calibration-20260705.tgz` (all homes) — recommend Jason also drop a standalone copy
into the Windows `calibration-datasets/` folder to close the gap permanently, since that
folder is supposed to be the durable copy. All other 7 jsonls already matched Windows
exactly by name (content not byte-diffed, only presence checked): `calib-w4a4.jsonl`,
`diverse-v1.jsonl`, `diverse-v1-text.jsonl`, `diverse-v2.jsonl`, `diverse-v3.jsonl`,
`diverse-v3.1.jsonl`, `diverse-v3.2.jsonl`, `opencode-v1.jsonl`.

## Verification gate (all passed)

- `git bundle verify kvarn-allrefs-20260705.bundle` → OK, lists both `kvarn-hd256` and
  `main` (plus `origin/HEAD`, `origin/main`, and a bare `HEAD` ref — 5 refs total),
  "records a complete history."
- `tar tzf` on every `.tgz` → non-zero file count on all 6 (kvarn-worktree 6285,
  prismaquant-fork 2887, bench-tooling 87, ops-scripts 116, calibration 16,
  modelopt-untracked 9).
- sha256 recomputed on the Windows destination copy for all 7 files present there →
  all match the creation-time manifest exactly.
- sha256 recomputed on the NFS park copy for all 9 files → `sha256sum -c` reports all OK.
- sha256 recomputed on the NUC copy for its intended 6 files → all OK (the 3 files NOT
  sent to NUC by design correctly report "No such file" under `-c`, not a hash mismatch).
- All three homes confirmed via `ls` to hold exactly their intended artifact sets.

## Items NOT backed up / could not verify further

- Nothing in the requested backup set was skipped. Windows disk had ample headroom
  (116 GB free before, ~55 MB written) so no compact-set item needed to be dropped.
- Calibration `.jsonl` **contents** were not byte-diffed against the Windows copies
  (only filename presence) — if exact-content drift matters, a follow-up `sha256sum`
  pass on the 7 overlapping files would close that out.
- DGX root (`/`) is at 97% / 28 GB free — tight in general, but irrelevant to this
  backup (160 MB in flight, well inside budget); flagging only because it's a
  pre-existing condition worth Jason's awareness for unrelated future work.

## Decision point for Jason — offsite/cloud git remote

None of the three homes here constitute true **offsite** protection — NFS park and the
NUC both live on Jason's LAN, Windows is the same physical location. If the DGX and the
NUC were both lost (fire, theft, etc.), the KVarN branch + Model-Optimizer patches would
survive only on Windows. Consider pushing the KVarN bundle (or the live checkout) and
the Model-Optimizer patch to a **private** git remote (e.g. a private GitHub repo/fork)
for genuine offsite/cloud backup. **This was intentionally NOT done** — the code is
competitive-sensitive and creating or pushing to any remote is Jason's call, not this
executor's.
