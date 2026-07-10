#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# [nvfp4-2of4] Standalone GPU validation of the W4A4-2of4 (NVFP4 2:4-sparse)
# Linear: correctness vs a dense-NVFP4 reference of the SAME 2:4-pruned weight
# (relL2) + decode/prefill throughput, TFLOPS, and %peak.
#
# Runs INSIDE the dgx-vllm image (torch + the prismaquant_nvfp4_2of4 ext built
# in-place next to this file).
#
#   docker run --rm --gpus all --ipc=host \
#     -v /home/jason/nvfp4-2of4-serve:/d \
#     ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest python3 /d/gpu_test_nvfp4_2of4.py
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prismaquant_nvfp4_2of4 as ext  # noqa: E402

PEAK_GBPS = 273.0          # GB10 measured peak DRAM bandwidth
PEAK_SPARSE_TFLOPS = 1014.0  # GB10 2:4-sparse NVFP4 MMA ceiling (nvfp4bench)
NVFP4_DENSE_BPP = 4.5      # 4 weight + 0.5 scale
NVFP4_2OF4_BPP = 3.5       # 2 weight + 1 meta + 0.5 scale


def rel_l2(a, b):
    return (torch.linalg.vector_norm(a.float() - b.float())
            / torch.linalg.vector_norm(b.float()).clamp_min(1e-12)).item()


_GRID = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])


def torch_nvfp4(W, prune_pairs, vec):
    """Independent reference: pair-granular 2:4 prune (optional) + per-`vec`
    NVFP4 RTN, in pure torch (float8_e4m3fn scale). Different scale-rounding
    recipe than the served ue4m3 path, so a small (~0.03-0.05) relL2 vs the
    served GEMM is expected and is quantizer-recipe, not kernel error."""
    dev = W.device
    signed = torch.cat([_GRID.to(dev), -_GRID[1:].to(dev)]).sort().values
    N, K = W.shape
    Wf = W.float()
    if prune_pairs:
        pm = Wf.reshape(N, K // 2, 2).abs().sum(-1).reshape(N, K // 8, 4)
        kp = pm.topk(2, -1).indices
        mk = torch.zeros_like(pm, dtype=torch.bool).scatter_(-1, kp, True)
        Wf = torch.where(mk.unsqueeze(-1).expand(N, K // 8, 4, 2).reshape(N, K),
                         Wf, torch.zeros_like(Wf))
    g = Wf.reshape(N, K // vec, vec)
    se = (g.abs().amax(-1, keepdim=True) / 6.0).to(torch.float8_e4m3fn).float()
    x = g / se
    qi = (x.reshape(-1, 1) - signed.view(1, -1)).abs().argmin(-1)
    return (signed[qi].reshape(N, K // vec, vec) * se).reshape(N, K)


class W4A4Sparse2of4Linear:
    """A W4A4-2of4 Linear: weight is 2:4-pruned NVFP4 (compressed A_comp+E+SFA);
    activation is quantized to dense NVFP4 (B+SFB) per forward; the GB10 sparse
    GEMM computes Y = X @ Wt. Built directly from a dense BF16 weight here
    (the exporter produces the same A_comp/E/SFA on disk)."""

    def __init__(self, W: torch.Tensor, m_example: int):
        # W: [N_out, K_in] bf16. Sparse A = W.
        self.N, self.K = W.shape
        A_codes, self.SFA = ext.quantize_nvfp4(W, m_example, True, True)
        self.A_comp, self.E = ext.compress_2of4(A_codes.contiguous(), self.N, self.K)
        # pruned-NVFP4 dense view of W (ground truth for the reference path).
        self.Wq = ext.dequant_nvfp4(A_codes.contiguous(), self.SFA, self.N, m_example,
                                    self.K, True)
        self.bytes_weight = (self.A_comp.numel() + self.E.numel() + self.SFA.numel())

    def forward(self, X: torch.Tensor):
        # X: [M_tok, K] bf16 -> dense NVFP4, then sparse GEMM -> [M_tok, N_out].
        M = X.shape[0]
        B_codes, SFB = ext.quantize_nvfp4(X, self.N, False, False)
        # [no-transpose] the GEMM epilogue emits D ColumnMajor -> the returned
        # tensor is already [M_tok, N_out] row-major; no .t().contiguous().
        D = ext.sparse_gemm_2of4(self.A_comp, self.E, self.SFA,
                                 B_codes.contiguous(), SFB, self.N, M, self.K)
        return D                                    # [M_tok, N_out]

    def forward_codes(self, B_codes, SFB, M):
        D = ext.sparse_gemm_2of4(self.A_comp, self.E, self.SFA,
                                 B_codes, SFB, self.N, M, self.K)
        return D


# The sparse GEMM's dense-B free dim (token count) must be a multiple of 8
# (B alignment). Decode (1 token) is padded up to 8.
TOK_ALIGN = 8


def pad_tokens(M):
    return ((M + TOK_ALIGN - 1) // TOK_ALIGN) * TOK_ALIGN


def main():
    assert torch.cuda.is_available(), "no CUDA"
    dev = "cuda"
    torch.manual_seed(0)
    print(f"device={torch.cuda.get_device_name(0)} "
          f"cap={torch.cuda.get_device_capability(0)} torch={torch.__version__}")
    print(f"SF vector size = {ext.sf_vec_size()} "
          f"(sparse NVFP4: 1 ue4m3 scale / 32 logical elems = 16 compressed)\n")

    # Qwen3.6-class Linear shapes (out=N, in=K). MLP down/gate-ish.
    shapes = [
        ("attn_qkv  ", 4096, 4096),
        ("mlp_up    ", 14336, 4096),
        ("mlp_down  ", 4096, 14336),
    ]

    all_pass = True
    for name, N, K in shapes:
        print(f"==== {name}  W:[N={N}, K={K}] ====")
        W = (torch.randn(N, K, device=dev) * 0.1).to(torch.bfloat16)
        lin = W4A4Sparse2of4Linear(W, m_example=256)

        # report the on-disk contract sizes.
        dims = ext.layout_dims_2of4(N, 256, K).tolist()
        dense_w_bytes = N * (K // 2) + N * (K // 16)          # nvfp4 dense weight bytes
        print(f"  A_comp={lin.A_comp.numel()}B  E={lin.E.numel()}B  "
              f"SFA={lin.SFA.numel()}B  total={lin.bytes_weight}B")
        print(f"  vs dense-NVFP4 weight {dense_w_bytes}B  ->  "
              f"ratio {lin.bytes_weight/dense_w_bytes:.3f} "
              f"(2:4 stores ~half weights + meta)")

        # Independent torch reference of the pruned NVFP4 weight (group-32).
        Wt = torch_nvfp4(W, True, ext.sf_vec_size())

        # ---- correctness at decode (M=1) and prefill (M=256) ----
        for M in (1, 256):
            Mp = pad_tokens(M)
            X = (torch.randn(Mp, K, device=dev) * 0.5).to(torch.bfloat16)
            B_codes, SFB = ext.quantize_nvfp4(X, N, False, False)
            Xq = ext.dequant_nvfp4(B_codes.contiguous(), SFB, Mp, N, K, False)
            D = lin.forward_codes(B_codes.contiguous(), SFB, Mp)  # [Mp, N]
            # (a) served-correct: vs dense-NVFP4 GEMM of the SAME served weight.
            ref = (Xq.float() @ lin.Wq.float().t())               # [Mp, N]
            err = rel_l2(D[:M], ref[:M])
            # (b) vs independent torch NVFP4 of the pruned weight + torch-NVFP4 act.
            Xt = torch_nvfp4(X, False, ext.sf_vec_size())
            ref_t = (Xt.float() @ Wt.float().t())
            err_t = rel_l2(D[:M], ref_t[:M])
            ok = err < 5e-2 and err_t < 6e-2
            all_pass &= ok
            tag = ' (pad%d)' % Mp if Mp != M else '       '
            print(f"  [correctness] M={M:<4d}{tag} relL2(served)={err:.2e} "
                  f"relL2(vs torch-nvfp4)={err_t:.2e}  {'PASS' if ok else 'FAIL'}")

        # ---- throughput: decode (M=1) and prefill (M=4096) ----
        for M, tag in ((1, "decode "), (4096, "prefill")):
            Mp = pad_tokens(M)
            X = (torch.randn(Mp, K, device=dev) * 0.5).to(torch.bfloat16)
            B_codes, SFB = ext.quantize_nvfp4(X, N, False, False)
            B_codes = B_codes.contiguous()

            def run():
                return lin.forward_codes(B_codes, SFB, Mp)

            for _ in range(10):
                run()
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            nit = 100 if M == 1 else 30
            ev0.record()
            for _ in range(nit):
                run()
            ev1.record()
            torch.cuda.synchronize()
            dt = ev0.elapsed_time(ev1) / nit / 1e3              # s/iter (device)

            # 2:4 GEMM does HALF the MACs (K/2 effective) but FLOPs are counted
            # against the dense-equivalent work it replaces: 2*Mp*N*K.
            flops = 2.0 * Mp * N * K
            tflops = flops / dt / 1e12
            # weight bytes streamed (decode is bandwidth-bound): A_comp+E+SFA.
            wbytes = lin.bytes_weight
            gbps = wbytes / dt / 1e9
            if M == 1:
                print(f"  [decode  M=1   ] {dt*1e6:8.1f} us  "
                      f"{tflops:7.1f} TFLOP/s  weight-stream {gbps:6.1f} GB/s "
                      f"({100*gbps/PEAK_GBPS:4.1f}% peak BW)")
            else:
                print(f"  [prefill M=4096] {dt*1e3:8.3f} ms  "
                      f"{tflops:7.1f} TFLOP/s  ({100*tflops/PEAK_SPARSE_TFLOPS:4.1f}% "
                      f"of {PEAK_SPARSE_TFLOPS:.0f} TFLOP/s sparse peak)")
        print()

    # byte-budget summary
    print("==== byte budget (2:4 NVFP4 vs dense NVFP4) ====")
    print(f"  dense NVFP4   ~{NVFP4_DENSE_BPP} bpp (4 weight + 0.5 scale)")
    print(f"  2:4   NVFP4   ~{NVFP4_2OF4_BPP} bpp (2 weight + 1 meta + 0.5 scale)")
    print(f"  decode weight-byte ratio ~ {NVFP4_2OF4_BPP/NVFP4_DENSE_BPP:.3f} "
          f"-> ~{NVFP4_DENSE_BPP/NVFP4_2OF4_BPP:.2f}x fewer bytes/token")
    print(f"\n{'ALL CORRECTNESS PASS' if all_pass else 'SOME CORRECTNESS FAILED'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
