# MXFP6 Tier-3 landscape (native fp6 GEMM) — status survey 2026-06-12

Question: what exists upstream for serving MXFP6 with NATIVE fp6 tensor-core
GEMMs (no inline-dequant), and what would a Tier-3 for the DGX Spark
(GB10, SM121) actually take?

## UPDATE 2026-06-13: feasibility spike PASSED on the Spark

Jason lifted the JIT-only constraint; Tier-3 is now in build. The spike
(CUTLASS `examples/79_blackwell_geforce_gemm/79c_..._mixed_mxfp8_mxfp6_
bf16_gemm`, built with `-DCUTLASS_NVCC_ARCHS=121a` in the eugr container,
CUTLASS @ 93774d3, nvcc 13.2) **verifies and runs on the GB10**:

| problem (MxNxK) | avg runtime | TFLOPS |
|---|---|---|
| 1024x1024x1024 | 0.021 ms | 104.0 |
| 16384x1024x2048 (prefill-like, w13 shape) | 0.436 ms | **157.8** |
| 128x1024x2048 (decode-like) | 0.017 ms | 30.9 |

Disposition: Passed at every shape (CUTLASS reference check). The
artifact-matching **E2M3 variant** (one-line derivation:
`sed "s/float_e3m2_t/float_e2m3_t/" 79c_...cu > 79e_mxfp8_mxfp6e2m3_spike.cu`,
compiled directly with `nvcc -arch=sm_121a -std=c++17 -O2 -I cutlass/include
-I cutlass/tools/util/include -I cutlass/examples/common
--expt-relaxed-constexpr`) also PASSES: 154.7 TFLOPS at 16384x1024x2048,
29.6 TFLOPS at 128x1024x2048 — identical to e3m2, as expected. B is `mx_float6_t` with CUTLASS's
packed 6-bit DataType storage (AlignmentB=128 elements) + interleaved
`LayoutSFB` scale layout — so packed-fp6-class residency carries over,
with a one-time load repack from the quark byte layout.

Build env note: this is the first AOT artifact in the project — build ran
in the eugr container on the Spark (cmake + make, single example target,
~7 min). The "no builds on the Spark" default is waived for this project
per Jason (2026-06-13).

## Hardware: the Spark CAN do this natively

- Blackwell consumer/Spark tensor cores support **block-scaled MMA with fp6
  operands**: `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.
  m16n8k32 ... .e2m3/.e3m2 ... .ue8m0` — i.e., the exact OCP MXFP6 contract
  (fp6 elements + uint8 E8M0 scales, group 32) is a single hardware
  instruction on SM120a/**SM121a**
  ([NVIDIA forum: mxf8f6f4 on sm_120a](https://forums.developer.nvidia.com/t/run-ptx-mma-sync-aligned-kind-mxf8f6f4-block-scale-scale-vec-1x-m16n8k32-on-sm-120a/329702),
  [Colfax sub-byte GEMM tutorial](https://research.colfax-intl.com/cutlass-tutorial-sub-byte-gemm-on-nvidia-blackwell-gpus/)).
- CRITICAL CONTRACT CHANGE: `kind::mxf8f6f4` takes BOTH operands in
  f8/f6/f4. Native fp6 weights mean quantized ACTIVATIONS too — Tier-3 is
  a **W6A8 (or W6A6) path**, not W6A16. It abandons "bit-identical to the
  render contract" and needs its own quality A/B (tools/MTP/KL) before it
  can replace Tier-2.

## Software status by stack

- **Triton (our Tier-2 vehicle)**: `tl.dot_scaled` exposes only
  `e2m1/e4m3/e5m2/bf16/fp16` — **no fp6 operand type**, and Gluon "does not
  expose fp6 dtypes" ([dot_scaled docs](https://triton-lang.org/main/python-api/generated/triton.language.dot_scaled.html),
  [tcgen05-mma-scaled tutorial](https://triton-lang.org/main/getting-started/tutorials/gluon/tcgen05-mma-scaled.html)).
  Even native MXFP8 dot_scaled on SM120 only just landed
  ([triton#7918](https://github.com/triton-lang/triton/pull/7918)); before
  that, dot_scaled decomposed to bf16 upcast — which is what our Tier-2
  kernel already does by hand. WATCH: if fp6 lands in dot_scaled, Tier-2
  upgrades nearly in place.
- **CUTLASS C++ ≥3.9**: the strongest path. Ships **SM120 blockscaled
  GEMM with mixed MXFP8 × MXFP6 inputs**, and a torch-`grouped_mm`-aligned
  **blockscaled grouped-GEMM / MoE API**, plus SM120 `MXF8F6F4MMAOP`
  ([3.9 release notes](https://github.com/NVIDIA/cutlass/releases/tag/v3.9.0),
  [changelog](https://raw.githubusercontent.com/NVIDIA/cutlass/main/CHANGELOG.md)).
  Caveats: needs an **AOT build targeting `sm_121a`** (arch-specific
  instructions are excluded from `120f`-family prebuilt wheels), and the
  CuTe Python DSL route is broken on sm_120/121a today
  ([cutlass#2800](https://github.com/NVIDIA/cutlass/issues/2800),
  [#2867](https://github.com/nvidia/cutlass/issues/2867),
  [#3227](https://github.com/NVIDIA/cutlass/issues/3227)) — C++ templates
  only.
- **FlashInfer**: SM121 audit shows blockscaled FP8/MXFP4/NVFP4 paths but
  no ready fp6 API; several SM121 gaps open
  ([flashinfer#3170](https://github.com/flashinfer-ai/flashinfer/issues/3170)).
  Matches the earlier finding (fp6 exists only inside its CUTLASS codegen).
- **vLLM**: `fused_moe/config.py` already accepts `mxfp6_e3m2/e2m3`
  quant-dtype strings, but CUDA kernels are absent (ROCm serves MXFP6 via
  aiter/quark; [vllm#31089](https://github.com/vllm-project/vllm/pull/31089)
  enabled the MXFP4 Triton backend on SM120 — the analogous fp6 backend
  does not exist).
- **FP6-LLM / Quant-LLM (TC-FPx)**: Ampere-era W6A16 bit-sliced fp16
  tensor-core GEMM; dense-only (no grouped/MoE), fp16 activations, predates
  MX scales. Not a fit for packed-MoE MXFP6 on Blackwell.

## TIER-3 SHIPPED (2026-06-13, same session): results

All five milestones landed (M1 grouped-kernel spike -> M2 torch extension
-> M3 MoE orchestration -> M4 wiring/image -> M5 battery):

- **Wiring**: `PRISMAQUANT_MXFP6_TIER3=1` (implies Tier-2 below
  `PRISMAQUANT_MXFP6_TIER3_MIN_TOKENS`, default 2048 — measured: at 256
  the 128-row expert padding regime cost −7.7% conc-4 TPS; at 2048 the
  path fires only on full prefill chunks, which also keeps every
  CUDA-graph-captured batch on the bit-exact W6A16 Tier-2 path). Image
  `dgx-vllm-eugr-nightly-mxfp6:tier3` (two-stage; sm_121a wheel
  `prismaquant_mxfp6_tier3`).
- **Key structural win**: quark `Pack_fp6` bytes are BIT-IDENTICAL to
  CUTLASS's dense 6-bit subbyte packing (M2 identity probe exact), so B
  is shared with Tier-2 — Tier-3 residency cost is only the swizzled
  E8M0 scales (+0.26 GiB p506mix, +0.91 GiB pure-fp6).
- **Parity chain**: M2 identity probe bit-exact; grouped W6A8 vs torch
  reference relL2 1.7e-05 (kernel) / 4.5e-3..1.0e-2 (full MoE path);
  drift vs Tier-2 W6A16 ~4.7e-2 = activation-quant noise.
- **Battery** (kv fp8, MTP k=3; dispatch marker `M=16384` confirmed in
  serve logs):

| artifact | mode | resident | tools | MTP | TPS 1/4/8 | p50 TTFT 1/4/8 ms |
|---|---|---|---|---|---|---|
| p506mix | Tier-2 | 25.2 GiB | 6/6 | 68.3% | 58.7/135.8/211.1 | ~109/937/276 |
| p506mix | **Tier-3** | 25.4 GiB | 6/6 | 68.5% | 58.4/129.5/206.9 | 134/924/320 |
| pure-fp6 6.3 | Tier-2 | 30.1 GiB | 6/6 | 69.1% | 51.0/104.9/157.5 | 184/993/391 |
| pure-fp6 6.3 | **Tier-3** | 31.0 GiB | 6/6 | 68.0% | **50.2/105.1/162.9** | 171/962/371 |

Reading: quality holds everywhere (tools 6/6; MTP within the 67.8-69.8
run band — W6A8 prefill does not dent acceptance). On the fp6-dominated
artifact Tier-3 nets **+3.4% conc-8 TPS** and faster prefill; on p506mix
(22/192 fp6 layers) it is parity-to-−4.6% because eager-torch
orchestration (permute gather, two mxfp8 quant passes over padded
buffers, fp32 unpermute reduce) currently offsets most of the ~4x grouped
GEMM win. Optimization runway (none of it blocked): fuse quant into the
permute (Triton), quantize only real rows, batch the load-time SFB
swizzle (78-layer load adds ~2 min), reuse arg/workspace buffers, and
revisit the threshold per artifact.

## Original build plan (started 2026-06-13, spike done; as executed)

1. **Grouped kernel**: merge 79c's collective types (A=mx_float8 e4m3,
   B=mx_float6 e2m3) into 79d's grouped-GEMM structure → mixed blockscaled
   grouped GEMM (the MoE kernel). Variable per-expert problem sizes from
   the topk routing.
2. **Torch extension**: pybind wrapper over the grouped kernel
   (AOT `sm_121a` .so baked into the derived image — image stops being
   COPY-only at that point; layer it as a separate build stage).
3. **Activation quant**: Triton JIT group-32 e4m3+ue8m0 quantizer for A
   (W6A8 contract).
4. **Load-time repack**: quark `Pack_fp6` bytes → CUTLASS packed-f6 layout
   + interleaved `LayoutSFB` scale swizzle (in
   `process_weights_after_loading`, like the WNA16 transposes).
5. **Wiring**: `PRISMAQUANT_MXFP6_TIER3=1` in
   `CompressedTensorsW6A16Mxfp6MoEMethod`, Tier-2 stays the fallback.
6. **Quality gate (mandatory)**: W6A8 changes the math — full tools/MTP
   (and ideally KL) A/B vs Tier-2 before Tier-3 can be preferred
   (AGENTS rules 4/5).

Decode-regime caveat to measure honestly: at M=128 the spike runs ~30
TFLOPS (launch/bandwidth bound) — Tier-3's win is the prefill/large-batch
regime; decode may stay Tier-2 (a per-M dispatch between Tier-2 and
Tier-3 inside apply() is cheap and keeps W6A16 math at decode).

## Original recommendation (2026-06-12, pre-spike)

Tier-3 is REAL but is its own project, not an increment on this one:

1. Vehicle: CUTLASS 3.9+ SM120 mixed-input blockscaled **grouped GEMM**
   (A=MXFP8 on-the-fly quantized activations, B=MXFP6 packed weights),
   wired as a vLLM custom op behind the existing
   `CompressedTensorsW6A16Mxfp6MoEMethod` (a Tier-3 env knob, Tier-2
   fallback) — exactly the wiring pattern Tier-2 established.
2. Pre-requisites to accept before starting: (a) lift the "no AOT builds"
   constraint for one `sm_121a` extension in the derived image (build cost
   + image divergence), (b) accept that W6A8 changes the math: a fresh
   tools/MTP/(KL) A/B versus Tier-2 is mandatory, per AGENTS rule 4/5.
3. Expected win over (tuned) Tier-2: removes the inline-decode ALU cost and
   the bf16 dot — biggest at large M (prefill/conc-8), which is precisely
   where Tier-2 still trails the native-format artifact. The decode-side
   bandwidth story is already captured by Tier-2 (6-bit reads).
4. Cheap alternative: track Triton fp6 `dot_scaled` support; if it lands,
   Tier-2's K-loop swaps `decode + tl.dot` for `tl.dot_scaled` with E8M0
   scales passed through — minimal-diff, JIT-only, and W6A16-preserving on
   the emulated path (native path would again be A-quantized).
