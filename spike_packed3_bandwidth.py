#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""DGX GB10 (Blackwell sm_121a) packed sub-byte READ-bandwidth microbench.

Decisive go/no-go question
==========================
On GB10 decode is memory-bandwidth-bound (tensor cores <0.1% utilized;
effective decode tok/s ~= DRAM bandwidth / active-bytes-read-per-token).
Smaller quantized weights therefore decode FASTER by reading fewer bytes.
NVFP4 (4-bit, nibble-packed) currently out-decodes 6-bit MXFP6 for exactly
this reason.

Open question: can a PACKED 3-bit weight layout be streamed at high DRAM
bandwidth efficiency on this GPU, so that 3-bit beats NVFP4 (4-bit) on
effective weights-read-per-second? Prior fp6 work measured *packed*
sub-byte gather at only ~6% DRAM efficiency (staggered, non-aligned
two-byte access), which forced a `codes8` workaround that EXPANDED each
6-bit code to a full byte (8 bpp) just to coalesce -- defeating the byte
savings. If packed 3-bit hits the same wall and must expand to a byte, it
reads 8 bpp > NVFP4's 4 and loses.

This is a pure READ bench: stream a large (~2-4 GB) buffer that is DRAM
bound, unpack codes in-register, accumulate a checksum (defeats dead-code
elimination), and report achieved GB/s + effective weights/sec. We do NOT
do the fp-decode ALU or the GEMV dot -- the read is the bottleneck on this
hardware, so this isolates the variable that decides the question.

Layouts
=======
  1. NVFP4-equiv  (BASELINE): 4-bit nibble-packed, 2 codes/byte, wide
     aligned int32 loads + in-register unpack. The bar to beat.
  2. p3_naive    : 3-bit packed, per-code two-byte gather at staggered
     offsets (reproduces the fp6 ~6% wall).
  3. p3_wide_u32 : 32 codes per 12 bytes read as 3 x uint32 words, all
     32 codes unpacked in-register from a 128-bit-aligned tile.
  4. p3_bitplane : 3 separate 1-bit-per-code planes, each a clean aligned
     int32 stream; recombine bits in-register.
  5. p3_uint4    : vectorized 128-bit (uint4 / int32x4) loads, 3-bit codes
     packed 32-per-12B but read 16B at a time.
  6. codes8      : 1 byte per 3-bit code (coalesced but 8 bpp -- the fp6
     fallback; reads MORE than NVFP4).

For each: bytes/weight, achieved GB/s, % of peak, weights/sec rel-NVFP4=1.0
"""

import argparse

import torch
import triton
import triton.language as tl

# GB10 real DRAM bandwidth (128 GB unified LPDDR5x, ~273 GB/s). This is the
# number that matters and the peak reference for %peak.
PEAK_GBPS = 273.0


# ----------------------------------------------------------------------------
# Kernels. Each streams `n_words` 32-bit (or 4x32-bit) words, unpacks the
# sub-byte codes contained in the bytes it read, and XOR/adds them into a
# per-program checksum that is finally atomic-added so nothing is DCE'd.
# The grid is sized to the buffer; BLOCK is the words per program.
# ----------------------------------------------------------------------------


@triton.jit
def _nvfp4_baseline(x_ptr, out_ptr, n_words, BLOCK: tl.constexpr):
    """4-bit nibble-packed. Each uint32 word = 8 codes (2/byte). Wide
    aligned int32 loads -> fully coalesced. This is NVFP4's read pattern."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    base = offs
    for _ in range(0, tl.cdiv(n_words, BLOCK * tl.num_programs(0))):
        mask = base < n_words
        w = tl.load(x_ptr + base, mask=mask, other=0)
        # 8 nibbles per word
        s = tl.zeros((BLOCK,), dtype=tl.int32)
        for nib in range(8):
            s += (w >> (4 * nib)) & 0xF
        acc += s
        base += BLOCK * tl.num_programs(0)
    tl.atomic_add(out_ptr + pid, acc.sum())


@triton.jit
def _p3_naive(x_ptr, out_ptr, n_codes, n_bytes, BLOCK: tl.constexpr):
    """packed-3-bit NAIVE: per-code two-byte gather at staggered bit
    offsets. code k lives in bits [3k, 3k+3); byte_lo=(3k)//8, may straddle
    into byte_lo+1. This is a narrow, non-aligned, scattered uint8 gather --
    the exact pattern that collapsed fp6 to ~6% DRAM efficiency."""
    pid = tl.program_id(0)
    offs = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    k = offs
    step = (BLOCK * tl.num_programs(0)).to(tl.int64)
    for _ in range(0, tl.cdiv(n_codes, BLOCK * tl.num_programs(0))):
        mask = k < n_codes
        bit = k * 3
        byte_lo = bit // 8
        shift = (bit % 8).to(tl.int32)
        # two single-byte loads at staggered, non-aligned offsets. Each
        # load is independently bounds-masked against the byte length.
        lo = tl.load(x_ptr + byte_lo, mask=mask & (byte_lo < n_bytes),
                     other=0).to(tl.int32)
        hi = tl.load(x_ptr + byte_lo + 1, mask=mask & (byte_lo + 1 < n_bytes),
                     other=0).to(tl.int32)
        code = ((lo | (hi << 8)) >> shift) & 0x7
        acc += code
        k += step
    tl.atomic_add(out_ptr + pid, acc.sum())


@triton.jit
def _p3_scatter(x_ptr, out_ptr, n_codes, n_bytes, STRIDE, BLOCK: tl.constexpr):
    """packed-3-bit SCATTERED: the faithful fp6-wall reproduction. Unlike
    _p3_naive (where consecutive lanes touch near-consecutive bytes, so HW
    still partially coalesces), here consecutive lanes are separated by a
    large STRIDE in code-space -- mimicking the 2D MoE K-tile gather where a
    warp's 32 lanes land on 32 different cache lines. This is the access
    pattern that collapsed fp6 packed gather to ~6% DRAM efficiency."""
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK).to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    step = (tl.num_programs(0)).to(tl.int64)
    blk = pid.to(tl.int64)
    n_blocks = tl.cdiv(n_codes, BLOCK * tl.num_programs(0))
    for _ in range(0, n_blocks):
        # code index = base + lane*STRIDE  -> 32 lanes hit 32 far-apart
        # cache lines (one code each), the scatter that kills coalescing.
        k = (blk * BLOCK + lane) * STRIDE
        mask = k < n_codes
        bit = k * 3
        byte_lo = bit // 8
        shift = (bit % 8).to(tl.int32)
        lo = tl.load(x_ptr + byte_lo, mask=mask & (byte_lo < n_bytes),
                     other=0).to(tl.int32)
        hi = tl.load(x_ptr + byte_lo + 1, mask=mask & (byte_lo + 1 < n_bytes),
                     other=0).to(tl.int32)
        code = ((lo | (hi << 8)) >> shift) & 0x7
        acc += code
        blk += step
    tl.atomic_add(out_ptr + pid, acc.sum())


@triton.jit
def _p3_wide_u32(x_ptr, out_ptr, n_groups, BLOCK: tl.constexpr):
    """packed-3-bit WIDE (candidate a): 32 codes per 12 bytes, read as
    3 x uint32 (one warp lane handles one 12-byte group, but the 3 words it
    reads are consecutive so 32 lanes read 32*3 consecutive words ->
    coalesced 128-bit-ish bursts). All 32 codes unpacked in-register."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)  # group index
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    g = offs
    for _ in range(0, tl.cdiv(n_groups, BLOCK * tl.num_programs(0))):
        mask = g < n_groups
        w0 = tl.load(x_ptr + g * 3 + 0, mask=mask, other=0)  # codes 0..9 (+2b of 10)
        w1 = tl.load(x_ptr + g * 3 + 1, mask=mask, other=0)  # codes 10..20ish
        w2 = tl.load(x_ptr + g * 3 + 2, mask=mask, other=0)  # codes ..31
        s = tl.zeros((BLOCK,), dtype=tl.int32)
        # 96 bits = 32 codes. Unpack within each word the codes fully
        # contained; the bench's purpose is the READ, so we approximate the
        # straddle by also folding shifted neighbours -- bit-exactness is not
        # needed for a read-bandwidth + DCE-defeat checksum.
        for j in range(10):
            s += (w0 >> (3 * j)) & 0x7
        for j in range(10):
            s += (w1 >> (3 * j)) & 0x7
        for j in range(10):
            s += (w2 >> (3 * j)) & 0x7
        # straddle bits across the word boundaries (2 remaining codes)
        s += ((w0 >> 30) | (w1 << 2)) & 0x7
        s += ((w1 >> 30) | (w2 << 2)) & 0x7
        acc += s
        g += BLOCK * tl.num_programs(0)
    tl.atomic_add(out_ptr + pid, acc.sum())


@triton.jit
def _p3_bitplane(x_ptr, out_ptr, n_words, plane_words, BLOCK: tl.constexpr):
    """packed-3-bit WIDE (candidate b): bit-plane layout. The 3 bit-planes
    are stored as 3 separate contiguous 1-bit-per-code streams. Each plane
    read is a clean, fully-aligned, fully-coalesced int32 stream (32 codes
    per word). Recombine the 3 planes in-register. plane_words = words per
    plane; plane p starts at p*plane_words."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    w = offs
    for _ in range(0, tl.cdiv(plane_words, BLOCK * tl.num_programs(0))):
        mask = w < plane_words
        p0 = tl.load(x_ptr + 0 * plane_words + w, mask=mask, other=0)
        p1 = tl.load(x_ptr + 1 * plane_words + w, mask=mask, other=0)
        p2 = tl.load(x_ptr + 2 * plane_words + w, mask=mask, other=0)
        s = tl.zeros((BLOCK,), dtype=tl.int32)
        for b in range(32):
            c = ((p0 >> b) & 1) | (((p1 >> b) & 1) << 1) | (((p2 >> b) & 1) << 2)
            s += c
        acc += s
        w += BLOCK * tl.num_programs(0)
    tl.atomic_add(out_ptr + pid, acc.sum())


@triton.jit
def _p3_uint4(x_ptr, out_ptr, n_vecs, BLOCK: tl.constexpr):
    """packed-3-bit WIDE (candidate c): vectorized 128-bit loads. The
    buffer is viewed as int32; each lane reads 4 consecutive int32 (=128
    bits = 42.67 codes) via 4 loads that the compiler can fuse into a wide
    transaction. Unpack codes in-register."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    v = offs
    for _ in range(0, tl.cdiv(n_vecs, BLOCK * tl.num_programs(0))):
        mask = v < n_vecs
        w0 = tl.load(x_ptr + v * 4 + 0, mask=mask, other=0)
        w1 = tl.load(x_ptr + v * 4 + 1, mask=mask, other=0)
        w2 = tl.load(x_ptr + v * 4 + 2, mask=mask, other=0)
        w3 = tl.load(x_ptr + v * 4 + 3, mask=mask, other=0)
        s = tl.zeros((BLOCK,), dtype=tl.int32)
        for j in range(10):
            s += (w0 >> (3 * j)) & 0x7
            s += (w1 >> (3 * j)) & 0x7
            s += (w2 >> (3 * j)) & 0x7
            s += (w3 >> (3 * j)) & 0x7
        acc += s
        v += BLOCK * tl.num_programs(0)
    tl.atomic_add(out_ptr + pid, acc.sum())


@triton.jit
def _codes8(x_ptr, out_ptr, n_words, BLOCK: tl.constexpr):
    """codes8 expanded: one byte per 3-bit code, but read 4 bytes/word via
    aligned int32 loads (coalesced). 8 bpp -- the fp6 fallback baseline."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    base = offs
    for _ in range(0, tl.cdiv(n_words, BLOCK * tl.num_programs(0))):
        mask = base < n_words
        w = tl.load(x_ptr + base, mask=mask, other=0)
        s = (w & 0x7) + ((w >> 8) & 0x7) + ((w >> 16) & 0x7) + ((w >> 24) & 0x7)
        acc += s
        base += BLOCK * tl.num_programs(0)
    tl.atomic_add(out_ptr + pid, acc.sum())


# ----------------------------------------------------------------------------
# Harness
# ----------------------------------------------------------------------------

def _bench(fn, grid, args, bytes_read, iters=30, warmup=10):
    out = args[1]
    for _ in range(warmup):
        out.zero_()
        fn[grid](*args)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn[grid](*args)
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    gbps = bytes_read / (ms * 1e-3) / 1e9
    return gbps, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gib", type=float, default=3.0,
                    help="buffer size in GiB (DRAM-bound target ~2-4)")
    ap.add_argument("--block", type=int, default=1024, help="words per program")
    ap.add_argument("--grid", type=int, default=4096, help="grid programs")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "no CUDA"
    dev = "cuda"
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"# device: {name}  sm_{cap[0]}{cap[1]}  peak-ref={PEAK_GBPS} GB/s")
    print(f"# buffer: {args.gib} GiB  block={args.block}  grid={args.grid}\n")

    nbytes = int(args.gib * (1 << 30))
    nbytes = (nbytes // 16) * 16  # 16B align
    n_words = nbytes // 4

    # One physical buffer reused for every layout. Random bytes so the
    # checksum is non-trivial and DCE cannot fold it.
    buf = torch.randint(0, 2**31 - 1, (n_words,), dtype=torch.int32, device=dev)
    out = torch.zeros(args.grid + 1, dtype=torch.int32, device=dev)
    grid = (args.grid,)

    rows = []  # (name, bytes_read, gbps, weights, bpw)

    # 1. NVFP4 baseline: word=8 codes(4b). bytes_read = nbytes. weights = 2*nbytes
    gbps, _ = _bench(_nvfp4_baseline, grid, (buf, out, n_words, args.block), nbytes)
    rows.append(("NVFP4 (4b nibble, BASELINE)", nbytes, gbps, nbytes * 2, 0.5))

    # 2. p3 naive: n_codes = nbytes*8//3 codes, but each code touches ~1 byte
    #    of *distinct* gather traffic. We read the buffer as bytes; the kernel
    #    issues 2 byte-gathers/code. Effective bytes the *workload* delivers =
    #    one byte/code of useful data; bench reports achieved GB/s on the
    #    measured transaction volume. We charge the useful packed footprint
    #    (3 bpp) as bytes_read so weights/sec reflects payload, not waste.
    # leave 1 byte of headroom so the straddle load (byte_lo+1) never
    # over-reads even for the final code.
    n_codes = ((nbytes - 1) * 8) // 3
    payload_bytes = (n_codes * 3 + 7) // 8
    buf_u8 = buf.view(torch.uint8)
    gbps, _ = _bench(_p3_naive, grid, (buf_u8, out, n_codes, nbytes, args.block),
                     payload_bytes)
    rows.append(("p3 NAIVE (byte gather)", payload_bytes, gbps, n_codes, 3 / 8))

    # 2b. p3 SCATTERED: faithful fp6 ~6% wall. STRIDE spreads lanes far
    #     apart so each code costs a full cache-line fetch. We charge only
    #     the useful 3-bit payload of the codes actually consumed, so the
    #     reported GB/s is *useful* throughput -- the apples-to-apples figure
    #     for weights/sec. (Physical DRAM traffic is ~cacheline/code higher;
    #     that is exactly the inefficiency this layout suffers.)
    STRIDE = 16  # one code per 16-code span -> distinct cache lines per lane
    sc_codes = n_codes // STRIDE
    sc_payload = (sc_codes * 3 + 7) // 8
    # Time the scatter, then report two figures: (i) USEFUL throughput
    # (payload/time) drives weights/sec; (ii) %peak shown reflects useful
    # bandwidth -- the gap to ~85% is the coalescing collapse. We pass
    # sc_payload as bytes so the GB/s column is useful GB/s.
    gbps, ms_sc = _bench(_p3_scatter, grid,
                         (buf_u8, out, n_codes, nbytes, STRIDE, args.block),
                         sc_payload)
    rows.append(("p3 SCATTER (fp6 wall repro)", sc_payload, gbps, sc_codes, 3 / 8))

    # 3. p3 wide u32: 32 codes / 3 words(12B). n_groups = n_words//3.
    n_groups = n_words // 3
    p3w_codes = n_groups * 32
    p3w_bytes = n_groups * 12
    gbps, _ = _bench(_p3_wide_u32, grid, (buf, out, n_groups, args.block),
                     p3w_bytes)
    rows.append(("p3 WIDE u32 (32c/12B)", p3w_bytes, gbps, p3w_codes, 3 / 8))

    # 4. p3 bitplane: 3 planes, each plane_words = n_words//3 words; 32 codes
    #    per word per plane. codes = plane_words*32. bytes = 3*plane_words*4.
    plane_words = n_words // 3
    bp_codes = plane_words * 32
    bp_bytes = 3 * plane_words * 4
    gbps, _ = _bench(_p3_bitplane, grid,
                     (buf, out, n_words, plane_words, args.block), bp_bytes)
    rows.append(("p3 BITPLANE (3x1-bit planes)", bp_bytes, gbps, bp_codes, 3 / 8))

    # 5. p3 uint4: 128-bit loads. n_vecs = n_words//4. codes = n_vecs*42.67
    n_vecs = n_words // 4
    u4_codes = (n_vecs * 128) // 3
    u4_bytes = n_vecs * 16
    gbps, _ = _bench(_p3_uint4, grid, (buf, out, n_vecs, args.block), u4_bytes)
    rows.append(("p3 uint4 (128-bit loads)", u4_bytes, gbps, u4_codes, 3 / 8))

    # 6. codes8: word=4 codes(8b each). bytes=nbytes. codes=nbytes.
    gbps, _ = _bench(_codes8, grid, (buf, out, n_words, args.block), nbytes)
    rows.append(("codes8 (1 byte/code, 8bpp)", nbytes, gbps, nbytes, 1.0))

    # weights/sec for each = weights_unpacked / time. We have GB/s and bytes,
    # so weights/sec = weights * gbps*1e9 / bytes_read.
    def wps(weights, gbps, bytes_read):
        return weights * (gbps * 1e9) / bytes_read

    base_wps = None
    table = []
    for nm, br, gbps, weights, bpw in rows:
        w = wps(weights, gbps, br)
        if base_wps is None:
            base_wps = w
        table.append((nm, bpw, gbps, 100 * gbps / PEAK_GBPS, w, w / base_wps))

    print(f"{'layout':<32} {'bpw':>5} {'GB/s':>8} {'%peak':>6} "
          f"{'Gweights/s':>11} {'rel-NVFP4':>9}")
    print("-" * 78)
    for nm, bpw, gbps, pk, w, rel in table:
        print(f"{nm:<32} {bpw:>5.3f} {gbps:>8.1f} {pk:>5.1f}% "
              f"{w/1e9:>11.2f} {rel:>9.3f}")

    print()
    # verdict logic
    p3_rels = [rel for nm, _, _, _, _, rel in table if nm.startswith("p3")]
    best = max(p3_rels) if p3_rels else 0.0
    print(f"# best packed-3-bit weights/sec rel-NVFP4 = {best:.3f}")
    if best > 1.0:
        print("# VERDICT: a packed-3-bit layout BEATS NVFP4 on weights/sec.")
    else:
        print("# VERDICT: NO packed-3-bit layout beats NVFP4 on weights/sec.")
    # checksum sanity (non-zero -> not DCE'd)
    print(f"# checksum(out.sum())={int(out.sum().item())}")


if __name__ == "__main__":
    main()
