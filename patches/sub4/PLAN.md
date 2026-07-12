# sub4-p2 — 2-bit (MXFP2) + 1-bit (BIN1) sub-4 serving tiers

Source-authored 2026-07-06 (GPU owned by the tool-eval shootout; NOTHING here
was built or GPU-run). All deliverables are files: patches + staged scripts.
Fire post-shootout with a single command (see "Firing sequence").

## What was cloned, from where (file map)

The proven **MXFP3 p3_uint4** stack (`vllm_patches/mxfp3`, GPU-validated
2026-06-27, `exportable_to_vllm=True`) is the template. The dequant + both
Triton kernels for MXFP2 and BIN1 **already existed** (authored 2026-06-27,
same session as the mxfp6 coalesced work) — they were complete and correct but
UNWIRED (no scheme, no install, no exporter path). This series adds the missing
wiring, file-for-file per the mxfp3 structure, so review is a diff-of-diffs.

| mxfp3 template file | MXFP2 (2-bit) | BIN1 (1-bit) | status |
|---|---|---|---|
| `mxfp3_dequant.py` | `mxfp2_dequant.py` | `bin1_dequant.py` | PRE-EXISTING (verified correct) |
| `mxfp3_fused_moe_triton.py` | `mxfp2_fused_moe_triton.py` | `bin1_fused_moe_triton.py` | PRE-EXISTING (verified correct) |
| `mxfp3_linear_triton.py` | `mxfp2_linear_triton.py` | `bin1_linear_triton.py` | PRE-EXISTING (verified correct) |
| `compressed_tensors_w3a16_mxfp3.py` | **`compressed_tensors_w2a16_mxfp2.py`** | **`compressed_tensors_w1a16_bin1.py`** | **NEW (this series)** |
| `compressed_tensors_moe_w3a16_mxfp3.py` | **`compressed_tensors_moe_w2a16_mxfp2.py`** | **`compressed_tensors_moe_w1a16_bin1.py`** | **NEW** |
| `install.py` | **`vllm_patches/mxfp2/install.py`** | **`vllm_patches/bin1/install.py`** | **NEW** |
| `Dockerfile` | **`vllm_patches/mxfp2/Dockerfile`** | **`vllm_patches/bin1/Dockerfile`** | **NEW** |
| `README.md` | **`vllm_patches/mxfp2/README.md`** | **`vllm_patches/bin1/README.md`** | **NEW** |
| exporter `_mxfp3_grouped_codec` + `_mxfp3_scheme` + dispatch | **exporter MXFP2 codec/scheme/dispatch** | **exporter BIN1 codec/scheme/dispatch** | **NEW (via `apply_exporter_sub4.py`)** |
| `tools/dgx_ops/mxfp3/cpu_roundtrip_check.py` | shared `tools/dgx_ops/sub4/cpu_roundtrip_check.py` | (same file) | **NEW** |
| `tools/dgx_ops/mxfp3/gpu_test_mxfp3.py` | `tools/dgx_ops/mxfp2/gpu_test_mxfp2.py` | `tools/dgx_ops/bin1/gpu_test_bin1.py` | PRE-EXISTING |

### Element / packing decisions (followed reality, per recon vs source)
- **MXFP2 = E1M1 minifloat**, no-zero grid `{±1, ±1.5}`, uint8 E8M0 group-32
  scale, `p2_uint4` (16 codes/uint32, `2*16==32` fills the word exactly — no
  padding bits at all), format string `mxfp2-e1m1-pack-quantized`, 2.25 bpp.
  Chosen over INT2 for the same reason fp3_e2m0 beat INT3 (octave-spanning
  element composes with the pow2 scale). `INT2_W2A16_g32` stays the
  `exportable_to_vllm=False` MSE control. Decode is a 4-entry branchless
  codebook (no exp/mantissa unpack).
- **BIN1 = BitNet-b1 sign bit**, `{-1,+1}`, **CONTINUOUS fp16 group magnitude**
  (= group mean|w|), 8 codes/byte LSB-first, format string
  `bin1-sign-pack-quantized`, 1.5 bpp. The structural difference from the
  MX{2,3,6} paths: the scale is a *float*, not an E8M0 byte, so the `_is_bin1`
  predicate keys on `num_bits==1` + FLOAT (NOT `scale_dtype==uint8`) and the
  decode is `(2*bit-1)*scale` with no `exp2`. This is the cleanest pattern the
  mxfp3 stack supports for 1-bit (the E1M1-vs-sign question resolves to sign:
  a 1-bit E1M1 minifloat is degenerate; BitNet-b1 sign + mean|w| scale is the
  L2-optimal 1-bit RTN, already in `format_registry._rtn_binary`).

### Recon claims corrected against source (followed reality)
1. **"rebuild the wheel / -gencode sm_121a"** — the mxfp3/mxfp6 overlays are
   **Triton-only Python**, copied into the *installed* vLLM at Docker build via
   `install.py`. NO AOT wheel, NO `-gencode`. The `sm_121a` (`a` suffix
   load-bearing) pin is a SERVE-time env (`TORCH_CUDA_ARCH_LIST=12.1a`), already
   in the base image + serve scripts. `build-sub4.sh` reuses this reality.
2. **"the fork checkout ~/KVarN / vllm_patches in the fork"** — two repos:
   `~/prismaquant-fork` = the quantizer + the overlay patches (NOT git);
   `~/KVarN` = the vLLM source (git, branch `kvarn-hd256`). The mxfp2/bin1
   serving path is a pure-Python overlay onto the image; it does NOT patch
   KVarN source. `build-sub4.sh` creates the `sub4-p2` branch in KVarN for
   source-branch discipline but the overlay itself changes no KVarN source.
3. **mxfp2/bin1 were NOT clone-from-scratch** — the kernels pre-existed; this
   series completes them. Verified each against the mxfp3 template before use.
4. **Exporter E8M0 snap** — the exporter codec uses `_mx_base_exponent_from_amax`
   (the registry-renderer-matching snap), NOT the gpu_test's simpler
   `ceil(log2)`. This keeps served bytes == render-measured values (pinned by
   `cpu_roundtrip_check.py` check 4).

## D2 — quantizer side (quality lever + accounting)

`apply_exporter_sub4.py` (idempotent, anchor-verified, VALIDATED locally
against real copies of both target files — anchors matched, result compiled,
idempotent re-run clean):
- adds MXFP2 + BIN1 codecs (`quantize_dequantize_mxfp2[_packed]`,
  `quantize_dequantize_bin1[_packed]`, `_mxfp2_dequantize_2d`,
  `_bin1_dequantize_2d`) mirroring the mxfp3 codec op-for-op;
- adds `MXFP2_E1M1_SCHEME` / `BIN1_SCHEME` (correct `num_bits` 2/1, scale dtype
  uint8/fp16) + `FORMAT_SCHEME` entries;
- adds `_quantize_2d` / `_quantize_3d_packed` dispatch branches;
- flips `MXFP2_E1M1` and `BIN1_W1A16_g32` `exportable_to_vllm=True` (kernels
  wired). INT2 control stays False. **bpp accounting incl. scales** is already
  correct in the registry (`effective_bits_for_shape`: MXFP2 2.25, BIN1 1.5).

### Hadamard rotation hook — folding decision (honest)
`prismaquant/hadamard_rotation.py` (NEW). RTN alone at 2-bit is known-collapsed;
a random signed Hadamard (QuIP#-lite) is the quality lever. **Folding decision,
stated honestly:**
- **Case 1 (folds, zero serving cost)** — computationally-invariant linear
  seams: `fold_pairwise_rotation(producer, consumer, seed)` rotates the shared
  axis by an orthogonal `Q`, folds `Q^T`/`Q` into the two adjacent weights,
  they cancel, both stored weights become incoherent. The MoE
  `gate_up`/`down_proj` seam and `o_proj`/V seam fold cleanly. **This is the
  recommended ship path** — no stored seed, no serving change.
- **Case 2** — RMSNorm-through: fold the norm diagonal into the next weight
  first, then case 1.
- **Case 3 (NOT folded — flagged)** — an unpaired input rotation through a
  general nonlinearity cannot fold into a neighbor. QuIP# handles it with an
  ONLINE kernel Hadamard + stored seed. **The current export path carries only
  weight_packed/weight_scale/format-string — NO rotation-seed field — and the
  mxfp2/bin1 kernels have NO online-Hadamard prologue.** So case 3 is
  out-of-scope for the folded path: `rotate_weight_only(..., for_serving=True)`
  REFUSES. Delivered as the standalone measurement + case-1 folding helper;
  the constraint (add a seed field + kernel prologue for case 3) is documented
  in the module and the mxfp2 README.

### D2 addition — allocator map for "REAP-eligible experts only" gating
Where expert frequency / Fisher enters the per-expert format menu (file
pointers for the next agent; no implementation here):
- **`prismaquant/sensitivity_probe.py` + `prismaquant/kl_fisher.py`
  (`FisherAccumulator`, `h_trace`)** — produce per-Linear `H_trace`. For MoE
  experts a **route-probability normalization folds into `H_trace` inside the
  probe** (see `allocator.py` module docstring, ~lines 50-51) so sparsely-routed
  (cold) experts get a low, per-token-comparable sensitivity. **This is where
  expert frequency already enters** — a cold expert scores low `H_trace`.
- **`prismaquant/allocator_candidates.py::build_candidates` (~line 285)** —
  builds the per-item format menu with a per-format `verdict` / `reason`
  (`not_applicable`). **This is where a "REAP-eligible only" gate for the sub-4
  tiers attaches**: restrict MXFP2/BIN1 candidates to items whose expert
  route-probability is below a threshold (the cold experts REAP would delete).
  `_stats_indicates_packed_expert` (line ~195) already detects 3D packed
  experts; the role classifier `allocator.py` lines ~400-418 tags `expert.*`.
- **`prismaquant/allocator_solver.py`** — the knapsack that spends the bit
  budget; once the menu is gated, no solver change is needed.
- Suggested gate: for each routed expert, if `route_prob < tau_reap` (the REAP
  deletion threshold), ADD MXFP2/BIN1 to its menu (retention beats deletion);
  else keep it at >=int4. `tau_reap` comes from the REAP study, not this series.

## What is UNTESTED (needs the GPU, post-shootout)
- All GPU kernel correctness (rel-L2 vs dequant ref) — the CPU twins pass
  (validated locally, see below) but no kernel has run on GB10.
- The µbench curve (us/GB/s at m<=16) — projected from the mxfp3 sweep (same
  access pattern), not measured for 2/1-bit.
- The exporter `install.py` anchor match INSIDE the served image (the anchors
  are identical to the proven mxfp3/mxfp6 installers, but not run here).
- Block-config autotune (`_mxfp2_moe_config`/`_bin1_moe_config` inherit mxfp3's).
- The QUALITY gate (below) — RTN-only 2/1-bit WILL fail without the Hadamard
  rotation; that is expected and is why case-1 folding is the ship path.

### What IS validated (locally, CPU, no DGX GPU)
- `apply_exporter_sub4.py` applied to real copies of `export_native_compressed.py`
  + `format_registry.py`: anchors matched, both compiled, idempotent.
- All 8 new `.py` files compile.
- **Codec math against the REAL `prismaquant.mx_formats` packers**: MXFP2
  p2_uint4 roundtrip EXACT, layout == `(word>>2j)&3`; BIN1 roundtrip EXACT,
  layout == `(byte>>k%8)&1` LSB-first; both branchless in-register decode twins
  == their reference dequants EXACTLY.

## Customer gate (REPLACES the old "≥1.3× bytes-to-speed vs int4")
Objective: **Ornith-397B on 2× DGX Spark with ≥256K KV context**, quant =
PrismaAURA (unified PrismaQuant) fit via KVarN, sub-4 tiers applied ONLY to
REAP-eligible (cold) experts the allocator would otherwise DROP. The tier ships
per this three-part gate (judged from `test-sub4.sh` output; no pass/fail spin):

- **(a) QUALITY floor = better than REAP (deletion).** On eligible experts, any
  measurable retention beats removal. A 2/1-bit expert that keeps *any* signal
  is strictly better than a deleted one. Gate: MXFP2/BIN1 (with case-1 Hadamard)
  vs the zero-output an REAP-deleted expert contributes, on the eval harness.
- **(b) SPEED floor = don't drag e2e decode below the int4-only baseline by
  more than the saved bytes justify.** Report the measured µs/GEMM curve at
  m<=16 (MXFP2/BIN1 vs the shootout int4 incumbent's recorded curve). Report
  the curve; do not spin a pass/fail — the fit win (c) is the point.
- **(c) FIT win (the point).** Report **GB saved per demoted-expert-fraction**
  (25% / 30% of 512 experts) at each tier, using REAL packed sizes incl.
  scales/metadata (`ubench_sub4.py` FIT table). This is what buys the 256K KV
  headroom on 2 Sparks.

**2:4 structured sparsity is PARKED (idea, not requirement).** Jason's earlier
2:4 Spark kernels underperformed. `NVFP4_2of4` remains registered but this
series has NO dependency on it; do not gate sub-4 on 2:4.

## Firing sequence (post-shootout, ONE command)

After `~/shootout/run.log` shows `SHOOTOUT_DONE` and no pq-/candidate/bench
container is live:

```
ssh dgx 'cd ~/sub4 && bash build-sub4.sh && bash test-sub4.sh'
```

`build-sub4.sh` (guarded): copies the new wiring into the fork, applies the
exporter patch, makes the `sub4-p2` KVarN branch, builds
`…-mxfp6mxfp3mxfp2` then `…-mxfp6mxfp3mxfp2bin1`. `test-sub4.sh`: runs the CPU
check ALWAYS, then (guard passing) the GPU correctness + µbench. Both refuse if
the shootout is still live and honor the 40G disk floor.

Then judge against the (a)/(b)/(c) gate above. Only after (a)+(c) clear AND the
Hadamard case-1 fold is applied should a production Ornith export use these
tiers; until then they are "eligible for the sub-4 derived image", not a
production default (the registry flip is deliberately ahead of the gate so the
image can be built and measured).
