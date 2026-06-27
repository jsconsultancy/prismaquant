# MXFP6 serving bridge (vLLM compressed-tensors overlay)

Makes PrismaQuant `MXFP6_E3M2` / `MXFP6_E2M3` exports loadable by vLLM via
`--quantization compressed-tensors`, in two tiers:

- **Tier-1 (default)** — weights are dequantized to the model compute dtype
  once at load (`process_weights_after_loading`); memory residency and GEMM
  throughput equal the BF16 model. Quality validation through the real
  serving stack.
- **Tier-2 (`PRISMAQUANT_MXFP6_TIER2=1`)** — expert/Linear weights stay
  PACKED on the GPU and are dequantized inline in Triton kernels (JIT at
  runtime, no AOT builds). Dequant math is bit-identical to Tier-1, so quality
  is unchanged up to GEMM accumulation order. There are two packed layouts,
  selected by the exporter's `format` string:
  - **p6_uint4 (preferred)** — 5 fp6 codes per little-endian uint32 word
    (bits `[6j, 6j+6)`, top 2 bits zero, NON-straddling), ~6.4 bpp resident.
    The kernel reads flat coalesced uint32 words and unpacks with
    `(word >> 6j) & 0x3F` — the same trick that let MXFP3's p3_uint4 stream at
    ~86% of peak DRAM bandwidth. This is the actual MXFP6 perf fix: it gives
    BOTH dense W6A16 Linears AND MoE experts a real packed bandwidth win
    instead of the codes8 fallback. Format strings:
    `mxfp6-{e3m2,e2m3}-p6uint4-pack-quantized`.
  - **quark `Pack_fp6` (fallback)** — 4 codes / 3 bytes, STRADDLING 32-bit
    word boundaries. Its byte-gather is uncoalesced (GB10 measured 6% of DRAM
    bandwidth vs 104% for a contiguous load), so Tier-2 had to widen it to the
    8-bpp **codes8** layout (1 code/byte) to read coalesced — which defeats the
    size win (8 bpp == FP8). Kept as the Tier-1 quality-validation layout and
    the Tier-3 (CUTLASS) input layout. Format strings:
    `mxfp6-{e3m2,e2m3}-pack-quantized`.

Do not make MXFP6 a production default without a measured TPS gate on the
target shapes (AGENTS.md rule 4); a CUTLASS fp6 grouped GEMM (`mma.sp` /
CUTLASS Sm1xx) remains the Tier-3 endgame upstream.

## Files

- `mxfp6_dequant.py` — pure-torch fp6 unpack + dequant (quark `Pack_fp6` byte
  layout, E8M0 group-32 scales). Self-contained: amd-quark itself is
  unimportable under torch 2.11 (`torch.ao.quantization.pt2e` removed).
  Also hosts `dequant_mxfp6_bytegather`, the CPU-pinnable twin of the quark
  Tier-2 kernel's byte-gather/decode math, and `dequant_mxfp6_p6uint4` +
  `unpack_fp6_p6uint4_codes`, the coalesced twin of the p6_uint4 kernels
  (5 codes / uint32 word). Both twins are pinned bit-exactly against the
  reference dequant by the CPU suite.
- `compressed_tensors_w6a16_mxfp6.py` — `CompressedTensorsW6A16Mxfp6` scheme
  (dense Linears): loads `weight_packed` (uint8, `K*3/4`) + `weight_scale`
  (uint8 E8M0, `K/32`), dequants to BF16 at load, `F.linear` at runtime.
- `compressed_tensors_moe_w6a16_mxfp6.py` —
  `CompressedTensorsW6A16Mxfp6MoEMethod`: Tier-1 load-time dequant
  (inherits `UnquantizedFusedMoEMethod` behavior) or, behind
  `PRISMAQUANT_MXFP6_TIER2=1`, the packed-resident Triton path.
- `mxfp6_fused_moe_triton.py` — Tier-2 Triton fused-MoE kernels:
  `fused_moe_kernel_mxfp6` (B-operand quark fp6 byte-gather + fused E8M0 decode
  inside the GEMM K-loop, adapted from vLLM's `fused_moe_kernel_gptq_awq`),
  `fused_moe_kernel_mxfp6_p6uint4` (the coalesced p6_uint4 variant: B read as
  uint32 words, 5 codes/word unpacked inline), and their orchestrations
  `fused_experts_mxfp6` / `fused_experts_mxfp6_p6uint4` (moe_align_block_size →
  GEMM1 → gated activation → GEMM2 → moe_sum).
- `mxfp6_linear_triton.py` — dense W6A16 Tier-2 Linear GEMMs:
  `fused_mxfp6_linear` (quark byte-gather / codes8) and
  `fused_mxfp6_linear_p6uint4` (coalesced uint32-word load). The p6_uint4
  Linear is what finally gives dense models a real packed path.
- `install.py` — anchor-verified overlay onto an installed vLLM: copies the
  files into the schemes/MoE packages (`COPY_SPECS`) and inserts the
  `_is_mxfp6` predicate + dispatch branches (keyed on `num_bits=6` float
  group-32 weights; the per-group `format` string then selects element variant
  + packing: `mxfp6-{e3m2,e2m3}-pack-quantized` for quark,
  `mxfp6-{e3m2,e2m3}-p6uint4-pack-quantized` for the coalesced layout) into
  `compressed_tensors.py` / `compressed_tensors_moe.py`. Fails loudly if the
  vLLM layout drifted.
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
