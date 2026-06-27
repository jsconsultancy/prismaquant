#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Smoke test: dense W3A16 MXFP3 Linear Triton kernel compiles + is correct.

Confirms the same two fixes applied to the fused-MoE kernel (constexpr
CODES_PER_WORD, power-of-two BLOCK_SIZE_K with absolute-k word indexing) make
mxfp3_linear_triton.fused_mxfp3_linear run correctly on the GB10. Compares to a
dequant -> dense matmul reference (rel-L2).
"""
import importlib.util
import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


dq = _load("mxfp3_dequant_scratch", "mxfp3_dequant.py")
sys.modules["vllm.model_executor.layers.quantization.compressed_tensors"
            ".schemes.mxfp3_dequant"] = dq
lin = _load("mxfp3_linear_scratch", "mxfp3_linear_triton.py")
gt = _load("gpu_test_scratch", "gpu_test_mxfp3.py")
gt.dq = dq


def main():
    torch.manual_seed(0)
    dev = "cuda"
    variant = "fp3_e2m0"
    N, K = 4096, 2048           # output x input (a dense proj)
    W = torch.randn(N, K, device=dev) * 0.1
    w_packed, w_scale = gt.quantize_fp3_e2m0(W, dq)
    w_deq = dq.dequant_mxfp3(w_packed, w_scale, variant, torch.bfloat16, K)
    for M in (1, 64):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
        y = lin.fused_mxfp3_linear(x, w_packed, w_scale, variant, K)
        ref = (x.float() @ w_deq.float().t())
        err = (torch.linalg.vector_norm(y.float() - ref)
               / torch.linalg.vector_norm(ref)).item()
        print(f"[linear] M={M:<4d} rel-L2={err:.4e}  "
              f"{'PASS' if err < 5e-2 else 'FAIL'}  out={tuple(y.shape)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
