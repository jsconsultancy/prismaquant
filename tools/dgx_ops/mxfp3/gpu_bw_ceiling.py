#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pin the achievable DRAM read ceiling on GB10 for the MXFP3 decode working set.

The MoE decode GEMM tops out ~29 GB/s; the question is whether that is the
inline-dequant ALU eroding the 1.35x NVFP4 headroom, or just a small-working-set
occupancy wall. This isolates pure streaming reads (torch ops, no Triton) at:
  - the exact decode working set (8 experts of w13 = ~7 MB)
  - the full w13 stack (~215 MB)
  - a large flat buffer (~2 GB) where the GB10 should approach peak
so we can compare the dequant-GEMM GB/s against the *streaming ceiling for the
same working-set size*, not against the 273 GB/s wide-kernel peak.
"""
import torch

PEAK = 273.0


def time_read(t, nit=200):
    for _ in range(10):
        t.sum()
    torch.cuda.synchronize()
    a, b = (torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True))
    a.record()
    for _ in range(nit):
        t.sum()
    b.record()
    torch.cuda.synchronize()
    dt = a.elapsed_time(b) / nit / 1e3
    nbytes = t.numel() * t.element_size()
    return dt, nbytes / dt / 1e9


def main():
    dev = "cuda"
    print(f"{torch.cuda.get_device_name(0)}  peak~{PEAK} GB/s\n")
    print(f"{'working set':>28} {'MB':>9} {'GB/s':>8} {'%peak':>7}")
    sizes = [
        ("decode set (8 experts w13, ~7MB)", 8 * 1024 * 820),     # bytes-ish
        ("full w13 stack (~215MB)", 256 * 1024 * 820),
        ("256 MB flat", 256 * 1024 * 1024),
        ("1 GB flat", 1024 * 1024 * 1024),
        ("2 GB flat", 2 * 1024 * 1024 * 1024),
    ]
    for name, nbytes in sizes:
        n = nbytes // 4
        t = torch.randint(0, 2**31 - 1, (n,), device=dev, dtype=torch.int32)
        dt, gbps = time_read(t)
        print(f"{name:>28} {t.numel()*4/1e6:9.1f} {gbps:8.1f} "
              f"{100*gbps/PEAK:7.1f}")
        del t
        torch.cuda.empty_cache()
    print("\nInterpretation: if the small 'decode set' read also sits far below"
          " peak, the GEMM's low %peak is a working-set/occupancy wall, NOT the"
          " inline-dequant ALU. The 1.35x-vs-NVFP4 advantage is a per-byte"
          " property (3.25 vs 4.5 bpp) preserved at ANY given achieved GB/s.")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
