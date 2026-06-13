# Bench report: Qwopus3.6-35B p506mix on the MXFP6 kernel stack (2026-06-13)

Production model **p506mix** (`JasonW2025/...-PrismaQuant-5.06bit-MXFP6mix-vllm`,
NVFP4 ×168 + MXFP6_E2M3 ×22 + BF16 ×2, **4.981 bpp, ~25 GiB**) on the
full MXFP6 kernel stack. DGX Spark GB10, image
`dgx-vllm-eugr-nightly-mxfp6:latest`, kv fp8, MTP k=3, 512-tok completions,
6-case tool battery. All numbers same-session, same flags.

![TPS vs concurrency](p506mix_conc16_tps.png)

## Throughput (aggregate decode tok/s)

| concurrency | 1 | 2 | 4 | 8 | 16 | tools | MTP |
|---|---|---|---|---|---|---|---|
| **Tier-2 codes8 (production)** | **61** | 83 | **141** | **207** | **314** | 6/6 | 67.6% |
| Tier-3 native W6A8 prefill | 56 | 79 | 134 | 194 | 293 | 6/6 | 67.0% |
| Tier-2 packed gather (pre-codes8) | 58 | 87 | 133 | 204 | 309 | 6/6 | — |
| PQ-5.06 native fp8-escalation (ref) | 65 | — | 152 | 251 | — | 6/6 | 67.2% |

**Tier-2 codes8 is the production choice**: it beats both Tier-3 and the
prior packed-gather path at nearly every concurrency for this decode-heavy
profile, posts the best conc-16 (314 tok/s), is the simplest path (no AOT
extension), and is bit-identical W6A16 (quality unchanged, tools 6/6).

## What the kernel work bought, honestly

The 2026-06-13 squeeze closed the one clear *physics* gap and measured the
rest:

1. **Load-path (the real ceiling)** — the compact 3-byte/4-code gather ran
   at **6% of DRAM bandwidth** vs **104%** for a contiguous load (GB10
   diagnostic). Fix = **codes8** (one byte/code, coalesced load). Kernel
   speedup: **1.4–1.84× MoE**, **1.7× dense** (and 1.5× faster than BF16
   `F.linear` at decode). This was the right lever and it is now near the
   bandwidth ceiling.
2. **Occupancy** — split-K on the long-K GEMM recovered up to **2.77×
   single-stream** at the kernel level (idle-SM fill); block configs swept
   on real shapes.
3. **End-to-end reality** — despite 1.4–1.84× faster kernels, end-to-end
   decode TPS moved only **+5% (p506mix conc-1)** and was **~flat on
   pure-fp6**. At decode, 256 experts × top-k 8 means ~1 token/expert, so
   the fp6 MoE GEMM is a *small* slice of per-token time; decode is
   dominated by attention/KV, per-layer launch overhead, MTP, and the
   **eager MoE orchestration** (moe_align + 2 GEMM launches + activation +
   moe_sum, unfused). codes8 speeds the GEMM, not the orchestration —
   hence the modest decode delta and larger gains as batch grows
   (best conc-16).

**Implication for the PQ-5.06 gap**: the remaining deficit vs native fp8
is mostly that this fp6 MoE method is *eager / multi-launch* while native
fp8 is one fused kernel — not GEMM bandwidth (codes8 already near-saturates
it). Closing it further means **fusing the MoE orchestration** (fewer
launches / CUDA-graph-friendly single kernel), a larger project with
diminishing returns against vLLM's heavily-optimized native path. Logged as
the next lever, not pursued blindly.

## Residency

| serving | resident weights |
|---|---|
| p506mix Tier-2 codes8 | ~27 GiB (+2 vs packed; codes8 is 8.25 bpp on the fp6 share) |
| pure-fp6 35B Tier-2 codes8 | 37.4 GiB (+7 vs packed; vs ~72 BF16 Tier-1) |

Trivial on 121 GB unified; codes8 keeps the large-model residency win
(pure-fp6 37 GiB vs 72 BF16) while adding the kernel-load speedup.

## Production

`vllm-server` :8082 → p506mix + `PRISMAQUANT_MXFP6_TIER2=1` (codes8) in
`dgx-vllm-eugr-nightly-mxfp6:latest`
(`tools/dgx_ops/mxfp6/launch-prod-p506mix.sh`); old served name kept as an
alias. Tier-3 remains available via `PRISMAQUANT_MXFP6_TIER3=1` for
prefill-heavy/batch workloads (it wins at M > 2048, not at decode).
