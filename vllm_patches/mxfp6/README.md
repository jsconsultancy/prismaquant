# MXFP6 Tier-1 serving bridge (vLLM compressed-tensors overlay)

Makes PrismaQuant `MXFP6_E3M2` / `MXFP6_E2M3` exports loadable by vLLM via
`--quantization compressed-tensors`.

**RESEARCH-SERVING ONLY.** Weights are dequantized to the model compute dtype
once at load (`process_weights_after_loading`), so memory residency and GEMM
throughput equal the BF16 model. The bridge exists to validate MXFP6 quality
through the real serving stack; a CUTLASS fp6 GEMM (flashinfer has fp6 only
inside its CUTLASS codegen, no ready API as of 0.6.12) is pending. Do not make
MXFP6 a production default (AGENTS.md rule 4).

## Files

- `mxfp6_dequant.py` — pure-torch fp6 unpack + dequant (quark `Pack_fp6` byte
  layout, E8M0 group-32 scales). Self-contained: amd-quark itself is
  unimportable under torch 2.11 (`torch.ao.quantization.pt2e` removed).
- `compressed_tensors_w6a16_mxfp6.py` — `CompressedTensorsW6A16Mxfp6` scheme:
  loads `weight_packed` (uint8, `K*3/4`) + `weight_scale` (uint8 E8M0,
  `K/32`), dequants to BF16 at load, `F.linear` at runtime.
- `install.py` — anchor-verified overlay onto an installed vLLM: copies the
  two files into the schemes package and inserts the `_is_mxfp6` predicate +
  dispatch branch (keyed on `num_bits=6` float group-32 weights and the
  per-group `mxfp6-{e3m2,e2m3}-pack-quantized` format string) into
  `compressed_tensors.py`. Fails loudly if the vLLM layout drifted.
- `Dockerfile` — derived image `dgx-vllm-eugr-nightly-mxfp6:latest`
  (COPY + install script only, no compilation).

## Build (on the DGX; authorized COPY-only layering)

```bash
cd vllm_patches/mxfp6
docker build -t dgx-vllm-eugr-nightly-mxfp6:latest .
```

## Serve

```bash
docker run ... dgx-vllm-eugr-nightly-mxfp6:latest \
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
