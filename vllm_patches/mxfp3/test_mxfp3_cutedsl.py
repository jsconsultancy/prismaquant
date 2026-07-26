# SPDX-License-Identifier: Apache-2.0
# [mxfp3-patch] GPU parity + bandwidth gate for the MXFP3 W3A16 serving kernels.
"""Correctness + bandwidth gate for the MXFP3 (fp3_e2m0 / p3_uint4) dense
W3A16 Linear kernels.

This is the HARD gate a candidate serving kernel must pass before it can be
declared working. It validates ``Y = X @ dequant(W)^T`` against the pinned
pure-torch reference ``dequant_mxfp3`` (the same reference the CPU roundtrip
suite pins), across decode- and prefill-shaped problems, for:

  * ``fused_mxfp3_linear``          — the Triton Tier-2 kernel (already shipped,
                                       GPU-unproven until this runs).
  * ``fused_mxfp3_linear_cutedsl``  — the CUTE DSL warp-MMA kernel (Track B),
                                       imported lazily so this file runs and
                                       validates the Triton path even before the
                                       CUTE DSL kernel exists.

It also reports effective packed-weight read bandwidth (GB/s) for each kernel at
a decode shape, so the CUTE DSL kernel can be A/B'd against Triton and against
the ~86%-of-peak p3_uint4 ceiling the spike measured.

Run inside the g5fi2 (or derived) image on GB10:
    python test_mxfp3_cutedsl.py
Exit code 0 iff every present kernel passes parity at every shape.
"""
from __future__ import annotations

import time

import torch

# Reference + packer live in the installed vLLM tree (overlay); fall back to the
# local overlay copy for out-of-container dev.
try:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp3_dequant import (  # noqa: E501
        OCP_MX_BLOCK_SIZE,
        dequant_mxfp3,
        pack_fp3_codes,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp3_linear_triton import (  # noqa: E501
        fused_mxfp3_linear,
    )
except ModuleNotFoundError:  # local dev (no installed vLLM)
    from mxfp3_dequant import (  # type: ignore
        OCP_MX_BLOCK_SIZE,
        dequant_mxfp3,
        pack_fp3_codes,
    )
    from mxfp3_linear_triton import fused_mxfp3_linear  # type: ignore

VARIANT = "fp3_e2m0"
# E8M0 scale bytes kept near 127 so decoded magnitudes stay O(1) (byte-127 is
# the pow2 exponent; 122..132 -> 2**-5 .. 2**5).
_SCALE_LO, _SCALE_HI = 122, 133


def _make_case(M: int, N: int, K: int, *, seed: int, device="cuda",
               dtype=torch.bfloat16):
    """Build (x, weight_packed, weight_scale) + the reference dequant weight."""
    assert K % OCP_MX_BLOCK_SIZE == 0, "K must be a multiple of the MX group (32)"
    g = torch.Generator(device="cpu").manual_seed(seed)
    codes = torch.randint(0, 8, (N, K), generator=g, dtype=torch.uint8)
    scale = torch.randint(_SCALE_LO, _SCALE_HI, (N, K // OCP_MX_BLOCK_SIZE),
                          generator=g, dtype=torch.uint8)
    packed = pack_fp3_codes(codes)  # [N, ceil(K/10)*4] uint8
    x = (torch.randn(M, K, generator=g, dtype=torch.float32) * 0.1).to(dtype)

    packed = packed.to(device).contiguous()
    scale = scale.to(device).contiguous()
    x = x.to(device).contiguous()
    w_ref = dequant_mxfp3(packed, scale, VARIANT, dtype, K)  # [N, K]
    return x, packed, scale, w_ref


def _ref_linear(x, w_ref):
    # fp32 accumulation reference; kernels accumulate in fp32 too.
    return (x.float() @ w_ref.float().t()).to(x.dtype)


def _relerr(y, ref):
    num = (y.float() - ref.float()).norm()
    den = ref.float().norm().clamp_min(1e-12)
    return (num / den).item()


# (M, N, K): decode (tiny M) + prefill (large M); N,K sized like real down/o_proj.
_SHAPES = [
    (1, 512, 2048),
    (4, 512, 2048),
    (16, 4096, 2048),
    (64, 2048, 4096),
    (512, 4096, 2048),
]
_TOL = 2e-2  # bf16 GEMM accumulation-order tolerance


def _check_kernel(kernel_fn, name: str) -> bool:
    ok = True
    for (M, N, K) in _SHAPES:
        x, packed, scale, w_ref = _make_case(M, N, K, seed=1234 + M + N + K)
        ref = _ref_linear(x, w_ref)
        try:
            y = kernel_fn(x, packed, scale, VARIANT, K)
        except Exception as e:  # noqa: BLE001
            print(f"  [{name}] M={M} N={N} K={K}: RAISED {type(e).__name__}: {e}")
            ok = False
            continue
        err = _relerr(y, ref)
        status = "ok " if err <= _TOL else "FAIL"
        if err > _TOL:
            ok = False
        print(f"  [{name}] M={M:4d} N={N:5d} K={K:5d}: relerr={err:.4e} {status}")
    return ok


def _bandwidth(kernel_fn, name: str, *, M=8, N=8192, K=4096, iters=50):
    x, packed, scale, _ = _make_case(M, N, K, seed=7)
    bytes_w = packed.numel() * packed.element_size()  # packed weight read/iter
    for _ in range(5):  # warmup / JIT compile
        kernel_fn(x, packed, scale, VARIANT, K)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        kernel_fn(x, packed, scale, VARIANT, K)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    gbps = bytes_w / dt / 1e9
    print(f"  [{name}] decode M={M} N={N} K={K}: {dt*1e3:.3f} ms/iter, "
          f"{gbps:.1f} GB/s packed-weight read")


def main() -> int:
    assert torch.cuda.is_available(), "GB10 GPU required"
    print(f"device: {torch.cuda.get_device_name(0)}")

    kernels = {"triton": fused_mxfp3_linear}
    try:
        try:
            from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp3_linear_cutedsl import (  # noqa: E501
                fused_mxfp3_linear_cutedsl,
            )
        except ModuleNotFoundError:
            from mxfp3_linear_cutedsl import fused_mxfp3_linear_cutedsl  # type: ignore
        kernels["cutedsl"] = fused_mxfp3_linear_cutedsl
    except ModuleNotFoundError:
        print("NOTE: mxfp3_linear_cutedsl not present yet — validating Triton only.")

    all_ok = True
    print("\n== parity vs dequant_mxfp3 reference ==")
    for name, fn in kernels.items():
        all_ok &= _check_kernel(fn, name)

    # Cross-check the two kernels agree with each other where both exist.
    if "cutedsl" in kernels:
        print("\n== cutedsl vs triton (should agree tightly) ==")
        for (M, N, K) in _SHAPES:
            x, packed, scale, _ = _make_case(M, N, K, seed=99 + M)
            yt = kernels["triton"](x, packed, scale, VARIANT, K)
            yc = kernels["cutedsl"](x, packed, scale, VARIANT, K)
            err = _relerr(yc, yt)
            print(f"  M={M:4d} N={N:5d} K={K:5d}: relerr={err:.4e} "
                  f"{'ok ' if err <= _TOL else 'FAIL'}")
            all_ok &= err <= _TOL

    print("\n== bandwidth (packed-weight read) ==")
    for name, fn in kernels.items():
        _bandwidth(fn, name)

    print(f"\nRESULT: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
