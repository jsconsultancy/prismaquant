# DGX operational scripts — MXFP6 Tier-1 bridge + Tier-2 kernels (2026-06-12)

Source-of-truth copies of the scripts that ran the MXFP6 bridge work on the
DGX Spark. The Windows checkout is the repository; these execute on the DGX
(paths below are where they live/ran there). Pair with the patch overlay in
`vllm_patches/mxfp6/` and the `running-prismaquant` launch discipline
(prod stop + full headroom + dead-man armed only AFTER the pq-container
exists).

| Script | DGX path | Purpose |
|---|---|---|
| `verify_quark_reference.py` | `/home/jason/dq-runs/mxfp6/` | Byte-parity evidence: exporter pack/unpack/dequant vs amd-quark 0.11.2 verbatim `Pack_fp6` (AST-extracted — quark's package `__init__` is unimportable under torch 2.11). Generated the golden vectors checked into the suite. Run inside the eugr image with the fork mounted at `/repo` and `pip install --no-deps amd-quark`. |
| `cpu_integration_check.py` | `/home/jason/dq-runs/mxfp6/` | CPU check in the DERIVED image: CT scheme dispatch → create_weights → load → dequant parity → GEMM parity + variant-guard failure path (dense Linear scheme). |
| `moe_cpu_check.py` | `/home/jason/dq-runs/mxfp6/` | CPU check in the DERIVED image: MoE method create_weights shapes vs exporter packed-expert bytes + dequant parity (backend oracle stubbed; GPU serve exercises the real one). |
| `launch-mxfp6smoke.sh` | `/home/jason/dq-runs/` | 0.8B E2E smoke pipeline launch (Qwen3.5-0.8B, FORMATS=MXFP6_E3M2,BF16, TARGET_BITS=6.5). |
| `serve_smoke.sh` | `/home/jason/dq-runs/mxfp6/` | Serves the 0.8B smoke export on :8083 in the derived image. |
| `launch-qwopus-mxfp6.sh` | `/home/jason/dq-runs/` | Qwopus3.6-35B-A3B MXFP6 production-quality run (FORMATS=MXFP6_E3M2,MXFP6_E2M3,MXFP8_E4M3,BF16, TARGET_BITS=6.4, TARGET_PROFILE=vllm_packed_moe_mxfp6, probe + MXFP8 render-cache hardlinked from the v2 run dir). |
| `candidate-bench-mxfp6.sh` | `/home/jason/` | `candidate-bench.sh` variant: serves the candidate in the DERIVED image (`dgx-vllm-eugr-nightly-mxfp6:latest`) and does NOT restart production on exit. Same battery: tool_test.py 6-case + vllm_bench.py TPS/MTP. |
| `tier2_cpu_check.py` | `/home/jason/dq-runs/mxfp6/` | CPU check in the DERIVED image: with `PRISMAQUANT_MXFP6_TIER2=1` the MoE method keeps packed params resident, builds no unquantized kernel, pins `is_monolithic`/`maybe_make_prepare_finalize`/`apply_monolithic`, and the bytegather twin matches the reference dequant; negative control with the knob off. |
| `tier2_gpu_check.py` | `/home/jason/dq-runs/mxfp6/` | GPU parity in the DERIVED image (`--gpus all`): (1) fp32 identity-activation GEMM makes the Triton kernel's inline dequant BIT-EXACT comparable vs `dequant_mxfp6` — both variants, both block configs, uneven K tail, multi-expert routing; (2) `fused_experts_mxfp6` end-to-end vs a torch emulation of the Tier-1 serve math (observed relL2 2-5e-3 = bf16 accumulation noise). |
| `candidate-bench-mxfp6-tier2.sh` | `/home/jason/` | Tier-2 bench variant: adds `-e PRISMAQUANT_MXFP6_TIER2=1` + residency evidence capture (host free before/after ready, docker stats, vLLM weight-load lines) before the standard battery. |
| `tier2_config_sweep.py` | `/home/jason/dq-runs/mxfp6/` | Times `fused_experts_mxfp6` across candidate block configs at the real 35B shapes (E=256,H=2048,I=512,topk=8) for decode-MTP and prefill M regimes; winners feed `_mxfp6_moe_config`. |
| `hf_model_card_p506mix.md` | snapshot `README.md` | Model card for the p506mix HF upload (upload pending a write token — both stored tokens are read-only). |
| Tier-3 spike (2026-06-13) | `/home/jason/dq-runs/mxfp6/` | CUTLASS @ 93774d3 cloned to `cutlass/`; example 79c built for `sm_121a` (cmake `-DCUTLASS_NVCC_ARCHS=121a`, target `79c_blackwell_geforce_mixed_mxfp8_mxfp6_bf16_gemm`); E2M3 variant `79e_mxfp8_mxfp6e2m3_spike.cu` = one-line sed of 79c, compiled with `nvcc -arch=sm_121a` (see `79e_build.log`). Both PASS on the GB10 (154-158 TFLOPS at 16384x1024x2048). See `docs/mxfp6_tier3_landscape_2026-06-12.md`. |
| `tier3_m2_check.py` | `/home/jason/dq-runs/mxfp6/` | M2 gate: JIT-builds `tier3/tier3_ext.cu` (cache `/work/tier3-build`), pins quark-bytes == CUTLASS f6 packing + vLLM swizzle == CUTLASS SF layout (BIT-EXACT identity probe) and random grouped W6A8 (relL2 1.7e-05, incl. empty groups). |
| `tier3_m3_check.py` | `/home/jason/dq-runs/mxfp6/` | M3 gate: `fused_experts_mxfp6_tier3` end-to-end vs torch W6A8 reference (relL2 4.5e-3..1.0e-2) + drift-vs-Tier-2 report (~4.7e-2 = activation-quant noise). Routed weight applies to the GEMM1 OUTPUT (Tier-2 semantics). |
| `candidate-bench-mxfp6-tier3.sh` | `/home/jason/` | Tier-3 battery: serves with `PRISMAQUANT_MXFP6_TIER3=1` in `dgx-vllm-eugr-nightly-mxfp6:tier3` and captures the dispatch marker from the server log before cleanup. |

Sync direction: edit here, push with the standard tar-over-ssh loop (or scp a
single file). Anything authored ad hoc on the DGX must be copied back here in
the same session.
