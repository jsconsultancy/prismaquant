# SPDX-License-Identifier: Apache-2.0
# [mxfp3-patch] PrismaQuant MXFP3 Tier-2 dense Linear — CUTE DSL warp-MMA.
"""Dense W3A16 MXFP3 Linear authored in CUTE DSL (``cutlass.cute``).

Drop-in perf alternative to the Triton ``fused_mxfp3_linear``. Computes
``Y = X @ dequant(W)^T (+ bias)`` with the fp3 weights kept **packed p3_uint4
resident** (~3.25 bpp) in GLOBAL memory; the dequant happens inside the K-loop
**directly into the MMA B-fragment registers** (v2) — no dense bf16 weight is
ever materialised in global OR shared memory (resident-real invariant, same as
the Triton Tier-2 path).

This is a weight-only MIXED-INPUT GEMM built on the warp-level
``mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32`` (``vllm.cute_utils.mma_bf16``)
+ ``ldmatrix`` idiom driven on GB10 (sm121) by
``gdn_chunk_cutedsl/kernel_kkt_inv_uw.py`` (the register-block Newton-Schulz
section). We deliberately do NOT use ``_tcgen05``/TMEM (SM100-only) nor the
block-scaled ``mma.sp`` path (SM100-only on this DSL, cutlass #2800/#2867).

Decode contract (VALIDATED bit-exact vs ``dequant_mxfp3`` / ``_inreg`` — the CPU
roundtrip suite pins it; do NOT change). For logical code index ``j in [0, K)``
of output row ``n``::

    word      = weight_words[n, j // 10]           # int32, 10 codes/word
    code      = (word >> (3 * (j % 10))) & 0x7     # 3-bit code
    sign      = -1.0 if (code >> 2) == 1 else 1.0  # bit2 = sign
    exp_field = code & 0x3                          # bits[0:2], e2m0
    scale_b   = weight_scale[n, j // 32]            # uint8 E8M0
    value     = 0.0 if exp_field == 0 else sign * 2**(exp_field - 1 + scale_b - 127)

``2**int`` is exact in bf16 for the realistic exponent range; v2 constructs the
bf16 bit pattern directly: ``((pw + 127) << 7) | (sign << 15)`` (mantissa 0) —
bit-identical to v1's fp32 route ``recast((pw+127)<<23).to(bf16)`` because a
pure power of two truncates losslessly.

Architecture — v2 step 2 (decode-in-register + multi-warp CTA):
    Each CTA (``num_warps`` warps) owns a [BM=16, BN] output tile; each warp
    owns ``BN // (16 * num_warps)`` 16-wide N slabs. The K-loop steps by BK=16
    (one MMA-K). Per step: (1) all threads cooperatively stage X[16,BK] bf16 ->
    sX (shared across warps — same M rows), CTA barrier; each warp ldmatrix
    sX -> A frag; (2) for each owned slab and each n8 half, decode the packed
    p3_uint4 words STRAIGHT INTO the two B-fragment registers; mma_bf16
    accumulate. Epilogue: acc(fp32) -> Y[16,BN] (+bias), each warp writing its
    own slabs. Tuning envs: ``MXFP3_CUTEDSL_BN``, ``MXFP3_CUTEDSL_WARPS``.

B-fragment register construction (replaces v1's dequant-to-smem + non-trans
ldmatrix + interleaved (r0,r2)/(r1,r3) pairing — the settled v1 mapping IS the
PTX mma.m16n8k16 B layout, verified equivalent):
    lane holds column n = lane//4 of the n8 tile;
    reg0 = bf16x2 {k0 + (lane%4)*2, +1}   (low k in low 16 bits)
    reg1 = bf16x2 {k0 + (lane%4)*2 + 8, +9}
Because the pair's first k is EVEN, both codes of a bf16x2 always live in the
SAME packed word ((k%10) <= 8) and the SAME E8M0 group ((k%32) <= 30): one word
load + one scale load per register pair. All 16 k of one MMA step share one
scale group (k0 % 16 == 0), so the scale byte is loaded once per (slab, half).

v2 step 2/3 (NOT this revision): multi-warp CTA over N slabs; cp.async
double-buffered K-chunk staging of the packed words.
"""
# NOTE: NO ``from __future__ import annotations`` here — the CUTE DSL inspects
# real annotation objects (cute.Tensor / Int32 / cutlass.Constexpr live only in
# ``_build_kernel``'s scope); stringified annotations NameError in cute.compile.

import torch

from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp3_dequant import (  # noqa: E501
    BYTES_PER_WORD,
    CODES_PER_WORD,
    FP3_VARIANTS,
    OCP_MX_BLOCK_SIZE,
)

__all__ = ["fused_mxfp3_linear_cutedsl"]

# CUTE DSL imports are done lazily inside the builder so that this module can be
# imported (for the scheme dispatch / verify-import) on a box without the DSL.
_KERNEL_CACHE: dict = {}

# MMA tile granularity (mma.sync.m16n8k16).
MMA_M = 16
MMA_N = 8
MMA_K = 16


def _build_kernel(BN: int, exp_bias: int = 1, num_warps: int = 1):
    """Compile-and-cache the CUTE DSL kernel for a given N-tile width.

    Returns a callable ``launch(x2d, weight_words, scale, y, M, N, K)`` (the
    compiled tvm-ffi function runs on the ambient torch stream; ``exp_bias`` is
    baked at compile time). Lazily imports cutlass.cute so the module stays
    importable without a GPU.
    """
    key = (BN, exp_bias, num_warps)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    import cutlass
    from cutlass import BFloat16, Float32, Int32, cute
    from cutlass.cute.nvgpu import warp

    from vllm.cute_utils import mma_bf16

    assert BN % (16 * num_warps) == 0, "BN must be num_warps * k * 16"
    # sX cooperative staging divides 256 elems evenly across the CTA.
    assert num_warps in (1, 2, 4, 8), "num_warps must be 1/2/4/8"
    N_SLABS = BN // (16 * num_warps)  # 16-wide slabs OWNED PER WARP

    class _Mxfp3LinearKernel:
        def __init__(self, BN: int, N_SLABS: int, exp_bias: int,
                     num_warps: int):
            self.BN = BN
            self.N_SLABS = N_SLABS
            self.exp_bias = exp_bias
            self.num_warps = num_warps

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,       # [M, K] bf16, row-major
            mWwords: cute.Tensor,  # [N, Wwords] int32 (p3_uint4 words), row-major
            mScale: cute.Tensor,   # [N, K//32] uint8 (E8M0), row-major
            mY: cute.Tensor,       # [M, N] bf16 out, row-major
            M: Int32,
            N: Int32,
            K: Int32,
            stream,
        ):
            grid = (
                (N + self.BN - 1) // self.BN,
                (M + MMA_M - 1) // MMA_M,
                1,
            )
            self.kernel(mX, mWwords, mScale, mY, M, N, K).launch(
                grid=grid, block=(32 * self.num_warps, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(
            self,
            mX: cute.Tensor,
            mWwords: cute.Tensor,
            mScale: cute.Tensor,
            mY: cute.Tensor,
            M: Int32,
            N: Int32,
            K: Int32,
        ):
            tid, _, _ = cute.arch.thread_idx()
            n_blk, m_blk, _ = cute.arch.block_idx()
            warp_id = cute.arch.make_warp_uniform(tid // 32)
            lane_id = tid % 32

            BN = cutlass.const_expr(self.BN)
            N_SLABS = cutlass.const_expr(self.N_SLABS)
            EXP_BIAS = cutlass.const_expr(self.exp_bias)
            NUM_THREADS = cutlass.const_expr(self.num_warps * 32)

            m0 = m_blk * MMA_M       # this CTA's output row origin
            n0 = n_blk * BN          # this CTA's output col origin

            # ---- smem staging: ONLY the A tile (B decodes into registers) ----
            # sX: [16, 16] bf16 A-tile. 128B swizzle over the 16-wide (=32B)
            # minor dim keeps ldmatrix banks conflict-free (reference idiom).
            swz = cute.make_swizzle(3, 4, 3)
            smem = cutlass.utils.SmemAllocator()
            sX_layout = cute.make_composed_layout(
                swz, 0, cute.make_layout((MMA_M, MMA_K), stride=(MMA_K, 1))
            )
            sX = smem.allocate_tensor(BFloat16, sX_layout.outer,
                                      byte_alignment=128, swizzle=sX_layout.inner)

            # ldmatrix copy atom (bf16, 4x 8x8 matrices = one 16x16 tile).
            ldsm_op = warp.LdMatrix8x8x16bOp(num_matrices=4)
            ldsm_atom = cute.make_copy_atom(ldsm_op, BFloat16)

            # ldmatrix partition view over the 16x16 tile (reference idiom).
            sX_ldsm = cute.logical_divide(sX, (16, cute.make_layout((8, 2))))
            sX_ldsm = sX_ldsm[(lane_id % 16, None), ((None, lane_id // 16), None)]

            # accumulator: one (4,2) fp32 frag per 16-wide N slab (2 n8 halves).
            # Python LIST of flat frags (N_SLABS is a trace-time int); col-major
            # (4,2) keeps [None, h] contiguous for the mma c-operand.
            accs = [
                cute.make_rmem_tensor((4, 2), Float32)
                for _ in range(self.N_SLABS)
            ]
            # NOTE: must be range_constexpr — the DSL AST rewriter turns plain
            # range() into a traced loop whose var can't index a Python list.
            for s in cutlass.range_constexpr(N_SLABS):
                for a in cutlass.range_constexpr(4):
                    for b in cutlass.range_constexpr(2):
                        accs[s][a, b] = Float32(0.0)

            A_bf16 = cute.make_rmem_tensor(8, BFloat16)   # A frag (16x16 tile)
            A_u32 = cute.recast_tensor(A_bf16, cutlass.Uint32)  # 4 u32
            # B fragment for one n8 MMA: 2x u32 (Int32 rmem; mma_bf16 feeds the
            # raw i32 to the "r" constraints — bit pattern is what matters).
            Bp = cute.make_rmem_tensor(2, Int32)

            # PTX mma.m16n8k16 B-fragment coords for this lane (constants).
            frag_n = lane_id // 4        # column within the n8 tile
            frag_k = (lane_id % 4) * 2   # even k offset of the bf16x2 pair

            num_k = (K + MMA_K - 1) // MMA_K
            for kb in range(num_k):
                k0 = kb * MMA_K
                # One E8M0 group covers this whole MMA step (k0 % 16 == 0 and
                # group_size 32 => all 16 k share group k0 // 32).
                g0 = k0 // OCP_MX_BLOCK_SIZE

                # (1) all threads cooperatively stage X[16,16] bf16 -> sX
                #     (row-major, k contiguous; shared by every warp — the A
                #     tile is identical across N slabs). K % 32 == 0 (enforced
                #     by the wrapper) so no k guard is needed.
                for e in cutlass.range_constexpr(
                        (MMA_M * MMA_K) // NUM_THREADS):
                    idx = e * NUM_THREADS + tid
                    r = idx // MMA_K
                    c = idx % MMA_K
                    gm = m0 + r
                    xv = BFloat16(0.0)
                    if gm < M:
                        xv = mX[gm, k0 + c]
                    sX[r, c] = xv

                cute.arch.sync_threads()

                # ldmatrix A once per k-step per warp (3-index slice collapses
                # the divided view to the rank-1 8-elem per-lane fragment).
                cute.copy(ldsm_atom, sX_ldsm[0, None, 0], A_bf16)

                # (2) decode packed words STRAIGHT into B-frag registers; MMA.
                for s in cutlass.range_constexpr(N_SLABS):
                    for h in cutlass.range_constexpr(2):
                        gn = (n0 + (warp_id * N_SLABS + s) * 16
                              + h * 8 + frag_n)
                        Bp[0] = Int32(0)
                        Bp[1] = Int32(0)
                        if gn < N:
                            # zero-extend the E8M0 byte; fold the fp3 bias so
                            # biased exponent = exp_field + ebase.
                            scale_b = Int32(mScale[gn, g0]) & Int32(0xFF)
                            ebase = scale_b - Int32(EXP_BIAS)
                            for r in cutlass.range_constexpr(2):
                                k = k0 + frag_k + r * 8
                                word = mWwords[gn, k // CODES_PER_WORD]
                                shift = (k % CODES_PER_WORD) * 3
                                # even code -> low 16 bits
                                c0 = (word >> shift) & Int32(0x7)
                                e0 = c0 & Int32(0x3)
                                nz0 = (e0 + Int32(3)) >> Int32(2)
                                h0 = (((e0 + ebase) << Int32(7))
                                      | ((c0 & Int32(0x4)) << Int32(13))) * nz0
                                # odd code (same word/group: pair k is even)
                                c1 = (word >> (shift + Int32(3))) & Int32(0x7)
                                e1 = c1 & Int32(0x3)
                                nz1 = (e1 + Int32(3)) >> Int32(2)
                                h1 = (((e1 + ebase) << Int32(7))
                                      | ((c1 & Int32(0x4)) << Int32(13))) * nz1
                                Bp[r] = h0 | (h1 << Int32(16))
                        accs[s][None, h] = mma_bf16(A_u32, Bp, accs[s][None, h])

                cute.arch.sync_threads()

            # ---- epilogue: mma.m16n8 D-fragment -> Y[16, BN] ----
            # thread t holds D[row, col] for row in {t//4, t//4+8},
            # col-pair {(t%4)*2, (t%4)*2+1}; acc[s,:,h] = the h-th n8 tile of slab s.
            row_a = lane_id // 4
            row_b = row_a + 8
            col_base = (lane_id % 4) * 2
            for s in cutlass.range_constexpr(N_SLABS):
                for h in cutlass.range_constexpr(2):       # two n8 tiles per slab
                    ncol0 = (n0 + (warp_id * N_SLABS + s) * 16
                             + h * 8 + col_base)
                    # acc layout (4,): [row_a c0, row_a c1, row_b c0, row_b c1]
                    va = accs[s][None, h]
                    if (m0 + row_a) < M:
                        if ncol0 < N:
                            mY[m0 + row_a, ncol0] = va[0].to(BFloat16)
                        if (ncol0 + 1) < N:
                            mY[m0 + row_a, ncol0 + 1] = va[1].to(BFloat16)
                    if (m0 + row_b) < M:
                        if ncol0 < N:
                            mY[m0 + row_b, ncol0] = va[2].to(BFloat16)
                        if (ncol0 + 1) < N:
                            mY[m0 + row_b, ncol0 + 1] = va[3].to(BFloat16)

        @staticmethod
        def build(BN: int, N_SLABS: int, exp_bias: int, num_warps: int):
            from quack.compile_utils import make_fake_tensor  # noqa: PLC0415

            # sym_int is for FAKE-TENSOR SHAPE dims only; scalar dynamic args
            # are traced from concrete Int32 samples (reference: kkt_inv_uw
            # passes Int32(148) for its dynamic num_sms).
            sM = cute.sym_int()
            sN = cute.sym_int()
            sK = cute.sym_int()
            sWwords = cute.sym_int()
            sKg = cute.sym_int()
            mX = make_fake_tensor(BFloat16, (sM, sK), divisibility=16)
            mW = make_fake_tensor(Int32, (sN, sWwords), divisibility=1)
            mS = make_fake_tensor(cutlass.Uint8, (sN, sKg), divisibility=1)
            mY = make_fake_tensor(BFloat16, (sM, sN), divisibility=16)
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            inst = _Mxfp3LinearKernel(BN, N_SLABS, exp_bias, num_warps)
            return cute.compile(
                inst, mX, mW, mS, mY,
                Int32(MMA_M), Int32(BN), Int32(OCP_MX_BLOCK_SIZE), stream,
                options="--enable-tvm-ffi",
            )

    compiled = _Mxfp3LinearKernel.build(BN, N_SLABS, exp_bias, num_warps)
    _KERNEL_CACHE[key] = compiled
    return compiled


def _choose_config(N: int) -> tuple[int, int]:
    """Pick (BN, num_warps). Env-overridable for tuning A/Bs."""
    import os
    bn_env = os.environ.get("MXFP3_CUTEDSL_BN")
    warps_env = os.environ.get("MXFP3_CUTEDSL_WARPS")
    if bn_env and warps_env:
        return int(bn_env), int(warps_env)
    for bn in (64, 128, 32, 16):
        if N % bn == 0:
            BN = bn
            break
    else:
        BN = 16  # N guarded by bounds checks otherwise
    num_warps = min(4, BN // 16)
    return BN, num_warps


def fused_mxfp3_linear_cutedsl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    variant: str,
    k: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense W3A16 MXFP3 Linear via CUTE DSL: ``Y = X @ dequant(W)^T (+ bias)``.

    Signature matches ``mxfp3_linear_triton.fused_mxfp3_linear`` exactly so it is
    a drop-in for the Tier-2 scheme.

    Args:
        x: ``[*, K]`` bf16 (or fp16) activations.
        weight: ``[N, ceil(K/10)*4]`` uint8 p3_uint4 packed weights (resident).
        weight_scale: ``[N, K//32]`` uint8 E8M0 group scales.
        variant: ``"fp3_e2m0"``.
        k: logical reduction dim (fp3 code count).
        bias: optional ``[N]`` bias.

    Returns:
        ``[*, N]`` in the activation dtype.
    """
    if variant not in FP3_VARIANTS:
        raise ValueError(f"unknown fp3 variant {variant!r}")
    if x.dtype != torch.bfloat16:
        # v2 targets bf16 MMA; fall back is the caller's Triton path.
        raise NotImplementedError("cutedsl mxfp3 supports bf16 activations")
    lead = x.shape[:-1]
    K = x.shape[-1]
    if K != k:
        raise ValueError(f"activation K={K} disagrees with declared k={k}")
    if K % OCP_MX_BLOCK_SIZE != 0:
        raise ValueError(f"K={K} must be a multiple of {OCP_MX_BLOCK_SIZE}")
    words_per_k = (k + CODES_PER_WORD - 1) // CODES_PER_WORD
    if weight.shape[1] != words_per_k * BYTES_PER_WORD:
        raise ValueError(
            f"weight last dim {weight.shape[1]} inconsistent with k={k}"
        )
    if weight_scale.shape[1] != k // OCP_MX_BLOCK_SIZE:
        raise ValueError(
            f"scale shape {tuple(weight_scale.shape)} inconsistent with k={k}"
        )
    assert weight.dtype == torch.uint8 and weight.is_contiguous()

    x2d = x.reshape(-1, K).contiguous()
    M = x2d.shape[0]
    N = weight.shape[0]
    e_bits, _ = FP3_VARIANTS[variant]
    exp_bias = (1 << (e_bits - 1)) - 1  # == 1 for e2m0

    # uint8 p3_uint4 bytes -> int32 words for the coalesced word load.
    weight_words = weight.view(torch.int32).reshape(N, words_per_k).contiguous()
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)

    BN, num_warps = _choose_config(N)
    compiled = _build_kernel(BN, exp_bias, num_warps)
    # tvm-ffi env stream: the compiled fn runs on the ambient torch stream and
    # takes NO stream arg at runtime (reference: kkt_inv_uw_cutedsl callsite).
    compiled(x2d, weight_words, weight_scale, y, M, N, K)

    if bias is not None:
        y += bias
    return y.reshape(*lead, N)
