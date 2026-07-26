# BUILD SPEC — `mxfp3_linear_cutedsl.py` (CUTE DSL W3A16 mixed-input GEMM)

**Goal:** a resident-real 3-bit W3A16 dense Linear GEMM authored in **CUTE DSL**
(`cutlass.cute`), a drop-in perf alternative to the Triton `fused_mxfp3_linear`.
Weights stay **packed p3_uint4 resident** (~3.25 bpp); dequant happens **inside
the K-loop**. This is a weight-only MIXED-INPUT GEMM — plain `mma.sync` (NOT the
block-scaled `mma.sp`/BlockScaledMmaOp path, which is sm100-only on this DSL,
cutlass #2800/#2867). Proven feasible: `cute_utils.mma_bf16` (warp
`mma.sync.m16n8k16`) is driven on sm121 by `gdn_chunk_cutedsl/kernel_kkt_inv_uw.py`.
⚠ Do NOT mirror `kernel_o.py` — it uses `_tcgen05`/TMEM (SM100-only).

**Signature (match the Triton kernel exactly so it drops into the scheme):**
```python
def fused_mxfp3_linear_cutedsl(x, weight, weight_scale, variant, k, bias=None):
    # x:            [M, K] bf16 (or fp16)
    # weight:       [N, ceil(K/10)*4] uint8  (p3_uint4; view as int32 -> [N, Wwords])
    # weight_scale: [N, K // 32] uint8  (E8M0)
    # variant:      "fp3_e2m0";  k: logical K (fp3 code count)
    # returns Y = X @ dequant(weight)^T (+ bias),  [*, N]
```

## Decode contract (VALIDATED bit-exact — do NOT change)
The in-register decode is pinned bit-exact to the reference (`dequant_mxfp3`,
`dequant_mxfp3_inreg`; Track A confirmed CPU-exact, GPU relerr is pure GEMM
accumulation order). For logical code index `j in [0,K)` of output row `n`:
```
word      = weight_words[n, j // 10]          # int32, 10 codes/word
code      = (word >> (3 * (j % 10))) & 0x7    # 3-bit code
sign      = -1.0 if (code >> 2) == 1 else 1.0 # bit2 = sign
exp_field = code & 0x3                         # bits[0:2], e2m0
scale_b   = weight_scale[n, j // 32]           # uint8 E8M0
value     = 0.0 if exp_field == 0 else sign * 2**(exp_field - 1 + scale_b - 127)
```
`bias=1` (=2^(e_bits-1)-1), group_size=32, grid = {0,1,2,4}. `2**int` is exact in
fp32; compute in fp32, cast the B-tile to bf16 for the MMA.

## Architecture
**v1 — CORRECTNESS FIRST (dequant-to-smem):** CTA owns a `[BM,BN]` output tile
(decode: BM=16 pad-M, BN=64/128). K-loop over `BK` (any BK; codes never straddle
a word so the unpack is per-abs-`j`):
1. load `X[BM,BK]` bf16 -> `sX` (cp.async / cute.copy).
2. load packed weight words for `[BN,BK]` (int32) + the scale bytes for the group.
3. **decode -> bf16 `W[BN,BK]` in `sW` smem** (per-thread over codes, math above).
4. `ldmatrix` `sX`->A frag, `ldmatrix.trans` `sW`->B frag; `mma_bf16` accumulate.
5. epilogue: acc(fp32) -> `Y[BM,BN]` (+bias), stmatrix or direct store.
Resident-real holds: `weight` stays packed uint8 in GLOBAL; `sW` bf16 is per-tile
transient. Assert no global bf16 weight is ever materialized.

**v2 — THE PERF WIN (decode-in-register):** skip the `sW` bf16 staging entirely —
**decode packed words straight into the MMA B-fragment registers.** Track A found
the Triton kernel is occupancy/smem-bound (27 GB/s vs ~45 GB/s achievable ceiling;
wider tiles OOM smem from inline-dequant pressure). Removing the bf16 smem tile
frees smem -> larger tiles / higher occupancy -> closes 27->45 GB/s. This is the
CUTE DSL advantage over Triton's `tl.dot` and the reason to build it. Land v1
green first, then evolve to v2 and re-measure.

## Idiom cheatsheet (from `vllm/cute_utils/__init__.py` + `kernel_kkt_inv_uw.py`)
```python
from cutlass import BFloat16, Float32, Uint32, cute
from cutlass.cute.nvgpu import warp, cpasync
from vllm.cute_utils import mma_bf16, simple_tma_copy, fence_before_tma_store

# MMA: a=4xUint32 (m16k16 A frag, =8 bf16), b=2xUint32 (n8k16 B frag), c=4xFloat32
acc4 = mma_bf16(a_u32x4, b_u32x2, c_f32x4)         # returns 4xFloat32

# fragments
Ai_bf16 = cute.make_rmem_tensor(8, BFloat16)        # A frag storage
Ai      = cute.recast_tensor(Ai_bf16, Uint32)       # -> 4xUint32 for mma
mmaB    = cute.logical_divide(cute.recast_tensor(mmaB_bf16, Uint32), 2)  # (2,2)->[None,j]
acc     = cute.make_rmem_tensor((4, 2), Float32)

# ldmatrix / stmatrix copy atoms
ldsm      = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(num_matrices=4), BFloat16)
ldsm_tr   = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(num_matrices=4, transpose=True), BFloat16)
stsm      = cute.make_copy_atom(warp.StMatrix8x8x16bOp(num_matrices=4), BFloat16)

# smem
smem = cutlass.utils.SmemAllocator()
sX   = smem.allocate_tensor(BFloat16, layout, byte_alignment=128, swizzle=cute.make_swizzle(3,4,3))
# ldmatrix partition (16x16 tiles):
sX_ldsm = cute.logical_divide(sX, (16, cute.make_layout((8, 2))))
sX_ldsm = sX_ldsm[(lane_id % 16, None), ((None, lane_id // 16), None)]

# TMA (optional for v1 — cp.async/cute.copy is fine first): cpasync.make_tiled_tma_atom + simple_tma_copy + mbarriers
```

## Gate (HARD — no perf claim before this is green)
Run `test_mxfp3_cutedsl.py` (this dir) in the g5fi2+overlay image on GB10:
`relerr <= 2e-2` vs `dequant_mxfp3` at every shape [decode M=1/4/16, prefill
M=512], AND `cutedsl` agrees with `triton`. Then the bandwidth block reports
GB/s — target: beat Triton's ~27 GB/s toward the ~45 GB/s achievable ceiling.
Only after parity is green does the bandwidth number mean anything.
```
python /overlay/test_mxfp3_cutedsl.py     # exit 0 == pass
```
