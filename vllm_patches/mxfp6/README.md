# MXFP6 serving bridge (vLLM compressed-tensors overlay)

Makes PrismaQuant `MXFP6_E3M2` / `MXFP6_E2M3` exports loadable by vLLM via
`--quantization compressed-tensors`, in two tiers:

- **Tier-1 (default)** — weights are dequantized to the model compute dtype
  once at load (`process_weights_after_loading`); memory residency and GEMM
  throughput equal the BF16 model. Quality validation through the real
  serving stack.
- **Tier-2 (`PRISMAQUANT_MXFP6_TIER2=1`, FusedMoE experts only)** — expert
  weights stay PACKED on the GPU (quark `Pack_fp6` bytes + uint8 E8M0
  scales, ~6.5 bpp residency) and are dequantized inline in Triton fused-MoE
  kernels (JIT at runtime, no AOT builds). Dequant math is bit-identical to
  Tier-1, so quality is unchanged up to GEMM accumulation order. Dense
  W6A16 Linears (rare in practice) remain Tier-1 under this flag.

Do not make MXFP6 a production default without a measured TPS gate on the
target shapes (AGENTS.md rule 4); a CUTLASS fp6 grouped GEMM remains the
Tier-3 endgame upstream.

## Files

- `mxfp6_dequant.py` — pure-torch fp6 unpack + dequant (quark `Pack_fp6` byte
  layout, E8M0 group-32 scales). Self-contained: amd-quark itself is
  unimportable under torch 2.11 (`torch.ao.quantization.pt2e` removed).
  Also hosts `dequant_mxfp6_bytegather`, the CPU-pinnable twin of the
  Tier-2 kernel's byte-gather/decode math.
- `compressed_tensors_w6a16_mxfp6.py` — `CompressedTensorsW6A16Mxfp6` scheme
  (dense Linears): loads `weight_packed` (uint8, `K*3/4`) + `weight_scale`
  (uint8 E8M0, `K/32`), dequants to BF16 at load, `F.linear` at runtime.
- `compressed_tensors_moe_w6a16_mxfp6.py` —
  `CompressedTensorsW6A16Mxfp6MoEMethod`: Tier-1 load-time dequant
  (inherits `UnquantizedFusedMoEMethod` behavior) or, behind
  `PRISMAQUANT_MXFP6_TIER2=1`, the packed-resident Triton path.
- `mxfp6_fused_moe_triton.py` — Tier-2 Triton fused-MoE kernels:
  `fused_moe_kernel_mxfp6` (B-operand fp6 byte-gather + fused E8M0 decode
  inside the GEMM K-loop, adapted from vLLM's `fused_moe_kernel_gptq_awq`)
  and the `fused_experts_mxfp6` orchestration (moe_align_block_size →
  GEMM1 → gated activation → GEMM2 → moe_sum).
- `install.py` — anchor-verified overlay onto an installed vLLM: copies the
  files into the schemes/MoE packages (`COPY_SPECS`) and inserts the
  `_is_mxfp6` predicate + dispatch branches (keyed on `num_bits=6` float
  group-32 weights and the per-group `mxfp6-{e3m2,e2m3}-pack-quantized`
  format string) into `compressed_tensors.py` /
  `compressed_tensors_moe.py`. Fails loudly if the vLLM layout drifted.
- `Dockerfile` — derived image `dgx-vllm-eugr-nightly-mxfp6:latest`
  (COPY + install script only, no compilation).

## Build (on the DGX; authorized COPY-only layering)

```bash
cd vllm_patches/mxfp6
docker build -t dgx-vllm-eugr-nightly-mxfp6:latest .
```

## Serve

```bash
# Tier-1 (load-time dequant, BF16 residency):
docker run ... dgx-vllm-eugr-nightly-mxfp6:latest \
  vllm serve /path/to/export --quantization compressed-tensors ...

# Tier-2 (packed fp6 experts, Triton inline dequant):
docker run -e PRISMAQUANT_MXFP6_TIER2=1 ... dgx-vllm-eugr-nightly-mxfp6:latest \
  vllm serve /path/to/export --quantization compressed-tensors ...
```

## Contract / pinning

The on-disk layout is the PrismaQuant exporter's `mxfp6-*-pack-quantized`
schema. Byte-level parity was pinned three ways (2026-06-12):
amd-quark 0.11.2 verbatim `Pack_fp6` pack/unpack, a vLLM
`mxfp6_utils.dequant_mxfp6`-style reference dequant (max|diff| = 0.0), and
quark golden vectors checked into the fork suite
(`tests/test_prismaquant_export_native_compressed.py`,
`tests/test_vllm_patches_mxfp6.py`).
