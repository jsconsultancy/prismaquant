# SPDX-License-Identifier: Apache-2.0
# [mxfp3-patch] (BN, num_warps) bandwidth sweep for the CUTE DSL v2 kernel.
"""Quick A/B of CUTE DSL kernel configs at the decode bench shape.

Parity of each config is spot-checked (one shape, relerr <= 2e-2) before its
bandwidth is reported — a config that fails parity prints FAIL and no number.
Run inside the container: python3 bench_cutedsl_configs.py
"""
import time

import torch

try:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp3_dequant import (  # noqa: E501
        dequant_mxfp3,
    )
except ModuleNotFoundError:
    from mxfp3_dequant import dequant_mxfp3  # type: ignore

from test_mxfp3_cutedsl import VARIANT, _make_case, _ref_linear, _relerr

import mxfp3_linear_cutedsl as mk

CONFIGS = [(64, 4), (128, 4), (128, 8), (64, 2), (128, 2), (256, 8)]
M, N, K = 8, 8192, 4096
ITERS = 50


def main() -> None:
    assert torch.cuda.is_available()
    x, packed, scale, w_ref = _make_case(16, 4096, 2048, seed=4242)
    ref = _ref_linear(x, w_ref)
    xb, pb, sb, _ = _make_case(M, N, K, seed=7)
    bytes_w = pb.numel()

    for (bn, warps) in CONFIGS:
        try:
            compiled = mk._build_kernel(bn, 1, warps)
        except Exception as e:  # noqa: BLE001
            print(f"BN={bn:4d} warps={warps}: BUILD FAIL {type(e).__name__}: {e}")
            continue

        def run(xx, pp, ss, MM, NN, KK):
            words = pp.view(torch.int32).reshape(NN, -1)
            y = torch.empty(MM, NN, dtype=xx.dtype, device=xx.device)
            compiled(xx, words, ss, y, MM, NN, KK)
            return y

        # parity spot-check (M=16, N=4096, K=2048)
        y = run(x, packed, scale, 16, 4096, 2048)
        err = _relerr(y, ref)
        if err > 2e-2:
            print(f"BN={bn:4d} warps={warps}: PARITY FAIL relerr={err:.3e}")
            continue

        for _ in range(5):
            run(xb, pb, sb, M, N, K)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(ITERS):
            run(xb, pb, sb, M, N, K)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / ITERS
        print(f"BN={bn:4d} warps={warps}: relerr={err:.3e}  "
              f"{dt * 1e3:.3f} ms/iter  {bytes_w / dt / 1e9:5.1f} GB/s")


if __name__ == "__main__":
    main()
