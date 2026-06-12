# Bench report: Qwopus3.6-35B p506mix on the MXFP6 kernel stack (2026-06-13)

Extended battery for the production cutover decision: the **new model**
(p506mix — `JasonW2025/Qwopus3.6-35B-A3B-v1-PrismaQuant-5.06bit-MXFP6mix-vllm`,
allocator menu NVFP4/MXFP6/MXFP8/BF16 at TARGET_BITS=5.06 → final mix
NVFP4 ×168 + MXFP6_E2M3 ×22 + BF16 ×2, **4.981 bpp, 25 GiB resident**)
under the **new kernels** (Tier-2 Triton inline-dequant W6A16; Tier-3
native `mxf8f6f4` block-scaled W6A8 grouped GEMM on prefill chunks).

Harness: DGX Spark GB10, image `dgx-vllm-eugr-nightly-mxfp6:tier3`,
kv-cache fp8, MTP k=3, 512-token completions, reps=2 per level, tools =
6-case battery (`tool_test.py`). Both phases measured back-to-back in one
session (`tools/dgx_ops/mxfp6/p506mix-conc16-battery.sh`); raw JSONs:
`bench/results/bench_c16-tier{2,3}.json` on the DGX.

![TPS vs concurrency](p506mix_conc16_tps.png)

## Throughput (aggregate decode tok/s)

| concurrency | Tier-2 (W6A16) | Tier-3 (W6A8 prefill) | Tier-3 vs Tier-2 |
|---|---|---|---|
| 1  | 58.3  | **60.3**  | +3.4% |
| 2  | 87.3  | 87.3      | 0     |
| 4  | 132.9 | **141.2** | +6.2% |
| 8  | 203.7 | **205.5** | +0.9% |
| 16 | 308.8 | 307.9     | −0.3% |

- Throughput keeps scaling to conc 16 (~308 tok/s, 5.3× the
  single-stream rate); the KV pool (≈54 GiB at util 0.7) is nowhere near
  saturated at 16 streams.
- Tier-3 wins or ties at every level in this head-to-head; the −4.6%
  conc-4 reading from the earlier single run was run-to-run variance.
- p50 TTFT: 129/1050/238/314/492 ms (Tier-3) vs 132/1005/232/286/500 ms
  (Tier-2) — equivalent. (The conc-2 TTFT outlier in both series is a
  harness queueing artifact: 4 requests share 2 slots, so half the
  requests wait a full generation before prefill.)

## Quality (gates for the cutover)

| phase | tools | MTP acceptance |
|---|---|---|
| Tier-2 | 6/6 PASS | 68.2% |
| Tier-3 | 6/6 PASS | 67.2% |

Both inside the observed 67.1–69.8 noise band for this artifact family
(shipped PQ-5.06 native: 67.2%). The Tier-3 W6A8 prefill math does not
move tool-calling or speculative acceptance. Tier-3 dispatch confirmed in
the serve logs (`TIER3 grouped W6A8 path active (M=16384)`).

## Production cutover (executed this session)

`vllm-server` on :8082 now serves **p506mix + PRISMAQUANT_MXFP6_TIER3=1**
from `dgx-vllm-eugr-nightly-mxfp6:tier3`
(`tools/dgx_ops/mxfp6/launch-prod-p506mix.sh`):

- flags mirror the previous production container (max-num-seqs 128,
  max-model-len 262144, kv fp8, flashinfer, MTP k=3, util 0.7);
- `--restart unless-stopped` (the old prod relied on scripts to
  `docker start` it);
- the old served name `cyburn/Qwen3.6-35B-A3B-PrismaQuant-4.9bit-vllm` is
  kept as an alias next to the canonical new name, so litellm/open-webui
  routing keeps working unchanged.

vs the old production model (cyburn 4.9bit on the stock image): p506mix
brings the highest measured quality-per-bit in the family (MTP 67–69% vs
67.2% for the 4/8/16 escalation mix, tools 6/6) at 4.981 bpp with the
fp6 share served packed (~25 GiB + KV).
