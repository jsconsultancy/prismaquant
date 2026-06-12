"""M2 check: Tier-3 torch extension (grouped mixed MXFP8 x MXFP6 GEMM).

Builds vllm_patches/mxfp6/tier3/tier3_ext.cu via torch cpp_extension (JIT,
cached under /work/tier3-build) and pins, on the GPU:

1. B-PACKING IDENTITY (bit-exact): quark ``Pack_fp6`` bytes fed directly as
   the CUTLASS f6 operand, probed with an exactly-representable identity
   activation (e4m3 1.0, scale byte 127): D == dequant_mxfp6(B)^T in bf16
   for every expert. This pins quark packing == CUTLASS dense 6-bit subbyte
   packing AND the vLLM swizzled SFA/SFB layout == CUTLASS Sm1xx SF layout.
2. End-to-end numerics: random bf16 activations through vLLM's
   mxfp8_e4m3_quantize (swizzled) vs a torch fp32 reference of the same
   W6A8 math — relL2 within fp32-accumulation noise.
3. Empty expert groups (M_g = 0) are skipped correctly.

Run inside the DERIVED image with GPUs, fork at /repo, CUTLASS at
/work/cutlass:
  docker run --rm --gpus all -v /home/jason/dq-runs/mxfp6:/work \
    -v /home/jason/dq-runs/mxfp6/repo-tier2:/repo -e PYTHONPATH=/repo \
    dgx-vllm-eugr-nightly-mxfp6:latest \
    python3 /repo/tools/dgx_ops/mxfp6/tier3_m2_check.py
"""
import sys

import torch

sys.path.insert(0, "/repo")

from torch.utils.cpp_extension import load

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
    swizzle_mxfp8_scale,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
    dequant_mxfp6,
)
from prismaquant.export_native_compressed import quantize_dequantize_mxfp6_packed

assert torch.cuda.is_available()
DEV = torch.device("cuda")

print("[m2] building tier3_ext (cached) ...")
ext = load(
    name="prismaquant_mxfp6_tier3",
    sources=["/repo/vllm_patches/mxfp6/tier3/tier3_ext.cu"],
    extra_cuda_cflags=[
        "-gencode=arch=compute_121a,code=sm_121a",
        "--expt-relaxed-constexpr",
        "-O2",
        "-std=c++17",
    ],
    extra_include_paths=[
        "/work/cutlass/include",
        "/work/cutlass/tools/util/include",
    ],
    build_directory="/work/tier3-build",
    verbose=False,
)
print("[m2] extension built")


def swizzle_sfb(scales_2d: torch.Tensor, K: int) -> torch.Tensor:
    # Same 128x4 tiling as SFA, applied to the [N, K/32] weight scales.
    return swizzle_mxfp8_scale(scales_2d.contiguous(), M=scales_2d.size(0), K=K)


def run_grouped(A_bf16, wp, ws, offsets):
    E, N, kb = wp.shape
    K = kb * 4 // 3
    M_pad = A_bf16.size(0)
    A_q, SFA = mxfp8_e4m3_quantize(A_bf16, is_sf_swizzled_layout=True)
    SFB = torch.stack([swizzle_sfb(ws[e], K) for e in range(E)]).contiguous()
    D = torch.empty(M_pad, N, dtype=torch.bfloat16, device=DEV)
    argbuf = torch.empty(ext.group_arg_buffer_bytes(E), dtype=torch.uint8, device=DEV)
    wsbuf = torch.empty(max(ext.gemm_workspace_bytes(E), 16), dtype=torch.uint8, device=DEV)
    ext.grouped_gemm_mxfp8_mxfp6_e2m3(A_q, SFA, wp, SFB, offsets, D, argbuf, wsbuf)
    return D


def test_identity_bitexact():
    E, N, K = 4, 256, 256
    torch.manual_seed(7)
    W = torch.randn(E, N, K) * 1.3
    wp, ws = quantize_dequantize_mxfp6_packed(W, "MXFP6_E2M3")
    wp, ws = wp.to(DEV), ws.to(DEV)
    dq = dequant_mxfp6(wp, ws, "fp6_e2m3", torch.bfloat16)  # [E, N, K]

    # Per expert: M = K rows of identity (multiple of 128).
    A = torch.zeros(E * K, K, dtype=torch.bfloat16, device=DEV)
    for e in range(E):
        A[e * K:(e + 1) * K] = torch.eye(K, dtype=torch.bfloat16, device=DEV)
    offsets = torch.arange(0, (E + 1) * K, K, dtype=torch.int64, device=DEV)

    D = run_grouped(A, wp, ws, offsets)
    for e in range(E):
        got = D[e * K:(e + 1) * K]        # [K, N] = dq[e].T
        want = dq[e].transpose(0, 1)
        if not torch.equal(got, want):
            bad = (got != want).nonzero()
            raise AssertionError(
                f"identity probe mismatch expert {e}: {bad.size(0)} cells, "
                f"first {bad[0].tolist()}: got {got[tuple(bad[0])]} want "
                f"{want[tuple(bad[0])]}"
            )
    print("[m2] PART1 OK: quark bytes == CUTLASS f6 packing, SF swizzle "
          "matches (BIT-EXACT identity probe)")


def _ref_w6a8(A_bf16, dq_w, offsets_cpu):
    # Reference of the same W6A8 math: vLLM mxfp8 per-32 quant of A, fp32
    # dequant, fp32 matmul against the bf16-dequantized fp6 weights.
    A_q, SF = mxfp8_e4m3_quantize(A_bf16, is_sf_swizzled_layout=False)
    a_dq = A_q.to(torch.float32) * torch.exp2(
        SF.to(torch.float32) - 127.0
    ).repeat_interleave(32, dim=-1)
    out = []
    for e in range(len(offsets_cpu) - 1):
        rows = a_dq[offsets_cpu[e]:offsets_cpu[e + 1]]
        out.append(rows @ dq_w[e].to(torch.float32).T)
    return torch.cat(out).to(torch.bfloat16)


def test_random_tolerance():
    E, N, K = 8, 1024, 2048
    torch.manual_seed(8)
    W = torch.randn(E, N, K) * 0.6
    wp, ws = quantize_dequantize_mxfp6_packed(W, "MXFP6_E2M3")
    wp, ws = wp.to(DEV), ws.to(DEV)
    dq = dequant_mxfp6(wp, ws, "fp6_e2m3", torch.bfloat16)

    m_per = [128, 384, 0, 256, 128, 0, 512, 128]  # incl. empty groups
    offsets_cpu = [0]
    for m in m_per:
        offsets_cpu.append(offsets_cpu[-1] + m)
    M_pad = offsets_cpu[-1]
    A = (torch.randn(M_pad, K, device=DEV) * 0.5).to(torch.bfloat16)
    offsets = torch.tensor(offsets_cpu, dtype=torch.int64, device=DEV)

    D = run_grouped(A, wp, ws, offsets)
    ref = _ref_w6a8(A, dq, offsets_cpu)
    rel = (D.float() - ref.float()).norm() / ref.float().norm()
    assert rel <= 1e-2, f"relL2 {rel:.3e}"
    print(f"[m2] PART2 OK: random W6A8 grouped (incl. empty groups) "
          f"relL2={rel:.2e}")


test_identity_bitexact()
test_random_tolerance()
print("TIER3_M2_CHECK_OK")
