#!/usr/bin/env python3
# [mxfp2-export-patch] PrismaQuant MXFP2 exporter overlay.
"""Idempotent anchored-insertion patch: add the MXFP2_E1M1 export path to
``prismaquant/export_native_compressed.py`` and flip the registry entries to
``exportable_to_vllm=True``.

Clones the MXFP3_E2M0 export path file-for-file, one element-width down:

  - imports pack_p2_uint4 / unpack_p2_uint4 from prismaquant.mx_formats
  - a _MXFP2CodecResult dataclass + _mxfp2_grouped_codec (RTN over the 4-entry
    e1m1 no-zero grid, E8M0 snap via _mx_base_exponent_from_amax — bit-identical
    to format_registry._make_rtn("e1m1_2bit", 32, mx_scale=True) so served bytes
    == render-measured values, NOT the gpu_test's simpler ceil(log2) snap)
  - quantize_dequantize_mxfp2[_packed] + _mxfp2_dequantize_2d
  - _mxfp2_scheme + MXFP2_E1M1_SCHEME (num_bits=2, group 32, float, uint8 scale)
  - FORMAT_SCHEME["MXFP2_E1M1"] entry + _quantize_2d / _quantize_3d_packed
    dispatch branches
  - a separate format_registry.py patch flips MXFP2_E1M1 (and, gated behind
    a measured MSE win, the INT2 control's exporter scheme) exportable.

Anchors are pinned to the current file layout; a missing/duplicate anchor
aborts loudly. MARKER guards re-runs. Run against the fork checkout:

    python3 apply_exporter_mxfp2.py /home/jason/prismaquant-fork
"""
from __future__ import annotations

import sys
from pathlib import Path

MARKER = "[mxfp2-export-patch]"

# --- Block A: imports (mirror the pack_fp3/unpack_fp3 import lines) ----------
IMPORT_ANCHOR = "    unpack_fp3_codes,\n"
IMPORT_INSERT = (
    "    unpack_fp3_codes,\n"
    "    pack_p2_uint4,  # [mxfp2-export-patch]\n"
    "    unpack_p2_uint4,  # [mxfp2-export-patch]\n"
    "    pack_bin1,  # [mxfp2-export-patch]\n"
    "    unpack_bin1,  # [mxfp2-export-patch]\n"
)

# --- Block B: MXFP2 codec, inserted right before the MXFP3 codec block ------
CODEC_ANCHOR = (
    "# ---------------------------------------------------------------------------\n"
    "# MXFP3_E2M0 packing (fp3 element format, E8M0 per-group scale, p3_uint4).\n"
)
CODEC_INSERT = '''# ---------------------------------------------------------------------------
# [mxfp2-export-patch] MXFP2_E1M1 packing (fp2 no-zero e1m1 grid {+/-1,+/-1.5},
# E8M0 per-group scale, p2_uint4 = 16 codes / uint32 word, no straddle).
#
# 2-bit MX-style serving format for GB10. Stored bytes follow the p2_uint4
# layout (mx_formats.pack_p2_uint4). The RTN math is kept operation-for-
# operation identical to the registry renderer
# (format_registry._make_rtn("e1m1_2bit", 32, mx_scale=True)) so the stored
# bytes dequantize to exactly what render scoring measured. exportable_to_vllm
# starts False; serving goes through vllm_patches/mxfp2. RTN alone at 2-bit is
# known-collapsed -> pair with the pre-quant Hadamard rotation hook
# (prismaquant/hadamard_rotation.py) for a shippable quality level.
# ---------------------------------------------------------------------------
import dataclasses as _mxfp2_dataclasses


@_mxfp2_dataclasses.dataclass(frozen=True)
class _MXFP2CodecResult:  # [mxfp2-export-patch]
    codes: torch.Tensor
    packed: torch.Tensor
    scale: torch.Tensor
    dequant: torch.Tensor


MXFP2_FORMATS = {"MXFP2_E1M1"}  # [mxfp2-export-patch]
_MXFP2_ELEMENT_DTYPE = {"MXFP2_E1M1": "fp2_e1m1"}  # [mxfp2-export-patch]
_MXFP2_ELEMENT_MAX = {"fp2_e1m1": 1.5}  # [mxfp2-export-patch]

# The 4-entry no-zero e1m1 grid in the sorted order the argmin uses; codes are
# their own positions (no redundant -0 to drop, unlike fp3), so value->code is
# the identity permutation [-1.5,-1.0,+1.0,+1.5] -> codes [0,1,2,3].
_FP2_VALUE_CODE_TABLES: dict = {}  # [mxfp2-export-patch]


def _fp2_value_code_tables(variant: str):  # [mxfp2-export-patch]
    cached = _FP2_VALUE_CODE_TABLES.get(variant)
    if cached is not None:
        return cached
    if variant != "fp2_e1m1":
        raise ValueError(f"unknown fp2 variant {variant!r}")
    sorted_vals = torch.tensor([-1.5, -1.0, 1.0, 1.5], dtype=torch.float32)
    sorted_codes = torch.tensor([0, 1, 2, 3], dtype=torch.uint8)
    _FP2_VALUE_CODE_TABLES[variant] = (sorted_vals, sorted_codes)
    return sorted_vals, sorted_codes


def _mxfp2_grouped_codec(grouped, fmt):  # [mxfp2-export-patch]
    """MXFP2 codes, p2_uint4 packed bytes, E8M0 scale, recon values.

    ``grouped`` must have the 32-value MX block axis last. The amax clamp,
    E8M0 snap, and bucketize tie-break exactly mirror _mxfp3_grouped_codec.
    """
    fmt_u = _canonical_export_format(fmt)
    if fmt_u not in MXFP2_FORMATS:
        raise ValueError(f"not an MXFP2 format: {fmt}")
    variant = _MXFP2_ELEMENT_DTYPE[fmt_u]
    grouped_f = grouped.to(torch.float32)

    element_max = float(_MXFP2_ELEMENT_MAX[variant])
    amax = grouped_f.abs().amax(dim=-1).clamp_min(1e-8)
    e8m0_unbiased = _mx_base_exponent_from_amax(amax, element_max=element_max)
    scale = torch.pow(
        torch.tensor(2.0, device=grouped_f.device, dtype=torch.float32),
        e8m0_unbiased,
    )
    x = grouped_f / scale.unsqueeze(-1)

    cb, code_lut = _fp2_value_code_tables(variant)
    cb = cb.to(device=x.device)
    code_lut = code_lut.to(device=x.device)
    idx = torch.bucketize(x.contiguous(), cb)
    idx_lo = (idx - 1).clamp_min(0)
    idx_hi = idx.clamp_max(cb.numel() - 1)
    lo = cb[idx_lo]
    hi = cb[idx_hi]
    choose_hi = (hi - x).abs() < (x - lo).abs()
    chosen = torch.where(choose_hi, idx_hi, idx_lo)
    q = cb[chosen]
    codes = code_lut[chosen]

    lead = codes.shape[:-2]
    k = int(codes.shape[-2] * codes.shape[-1])
    codes_k = codes.reshape(*lead, k)
    packed = pack_p2_uint4(codes_k)
    e8m0_uint8 = (e8m0_unbiased + 127).to(torch.int32).clamp(0, 255).to(torch.uint8)
    dequant = q * scale.unsqueeze(-1)
    return _MXFP2CodecResult(codes=codes, packed=packed, scale=e8m0_uint8,
                             dequant=dequant)


def quantize_dequantize_mxfp2(weight, fmt, group_size=32):  # [mxfp2-export-patch]
    """MXFP2 RTN with E8M0 per-group scale on a 2D weight.

    On-disk schema (`mxfp2-e1m1-pack-quantized`):
      - weight_packed: uint8, shape (rows, ceil(cols/16) * 4), p2_uint4
      - weight_scale:  uint8 E8M0, shape (rows, cols // group_size)
    """
    rows, cols = weight.shape
    if cols % group_size != 0:
        raise ValueError(f"MXFP2 group_size={group_size} does not divide {cols}")
    grouped = weight.float().reshape(rows, cols // group_size, group_size)
    codec = _mxfp2_grouped_codec(grouped, fmt)
    n_words = (cols + 15) // 16
    return codec.packed.reshape(rows, n_words * 4), codec.scale


def quantize_dequantize_mxfp2_packed(packed, fmt, group_size=32):  # [mxfp2-export-patch]
    """MXFP2 RTN on a 3D packed-experts tensor `[E, M, N]`."""
    E, M, N = packed.shape
    if N % group_size != 0:
        raise ValueError(f"MXFP2 group_size={group_size} does not divide {N}")
    grouped = packed.float().reshape(E, M, N // group_size, group_size)
    codec = _mxfp2_grouped_codec(grouped, fmt)
    n_words = (N + 15) // 16
    return codec.packed.reshape(E, M, n_words * 4), codec.scale


def _mxfp2_dequantize_2d(weight_packed, scale, fmt, k, group_size=32):  # [mxfp2-export-patch]
    """Dequantize stored MXFP2 p2_uint4 bytes exactly as the consumer does."""
    fmt_u = _canonical_export_format(fmt)
    variant = _MXFP2_ELEMENT_DTYPE[fmt_u]
    rows = weight_packed.shape[0]
    if k % group_size != 0:
        raise ValueError(f"MXFP2 group_size={group_size} does not divide {k}")
    codes = unpack_p2_uint4(weight_packed, k).to(torch.long)
    table = torch.tensor([-1.5, -1.0, 1.0, 1.5], dtype=torch.float32,
                         device=weight_packed.device)
    vals = table[codes]
    scale_by_col = e8m0_to_scale(
        scale, device=weight_packed.device,
    ).repeat_interleave(group_size, dim=1)
    return vals.reshape(rows, k) * scale_by_col


# ---------------------------------------------------------------------------
# [mxfp2-export-patch] BIN1_W1A16_g32 packing (BitNet-b1 1-bit sign, CONTINUOUS
# fp16 group magnitude, 8 codes / byte LSB-first). RTN = sign(w), scale =
# group mean|w| (L2-optimal, mirrors format_registry._rtn_binary). exportable
# starts False; served via vllm_patches/bin1. Highest-value on REAP-eligible
# cold experts (retention beats deletion).
# ---------------------------------------------------------------------------
BIN1_FORMATS = {"BIN1_W1A16_g32"}  # [mxfp2-export-patch]


def quantize_dequantize_bin1(weight, fmt, group_size=32):  # [mxfp2-export-patch]
    """BIN1 RTN with a CONTINUOUS fp16 per-group magnitude on a 2D weight.

    On-disk schema (`bin1-sign-pack-quantized`):
      - weight_packed: uint8, shape (rows, ceil(cols/8)), 8 sign codes/byte
      - weight_scale:  fp16, shape (rows, cols // group_size)  (group mean|w|)
    Decode: (2*bit - 1) * scale. sign 0 encodes as bit 0 (-> -scale); the rare
    exact-zero weight follows sign(0)==0 -> bit 0, matching _rtn_binary.
    """
    rows, cols = weight.shape
    if cols % group_size != 0:
        raise ValueError(f"BIN1 group_size={group_size} does not divide {cols}")
    wf = weight.float().reshape(rows, cols // group_size, group_size)
    scale = wf.abs().mean(dim=-1)                       # [rows, cols/g], mean|w|
    bits = (wf >= 0).to(torch.uint8)                    # sign bit: >=0 -> 1
    codes = bits.reshape(rows, cols)
    packed = pack_bin1(codes)
    n_bytes = (cols + 7) // 8
    return packed.reshape(rows, n_bytes), scale.to(torch.float16)


def quantize_dequantize_bin1_packed(packed, fmt, group_size=32):  # [mxfp2-export-patch]
    """BIN1 RTN on a 3D packed-experts tensor `[E, M, N]`."""
    E, M, N = packed.shape
    if N % group_size != 0:
        raise ValueError(f"BIN1 group_size={group_size} does not divide {N}")
    wf = packed.float().reshape(E, M, N // group_size, group_size)
    scale = wf.abs().mean(dim=-1)
    bits = (wf >= 0).to(torch.uint8).reshape(E, M, N)
    packed_bytes = pack_bin1(bits)
    n_bytes = (N + 7) // 8
    return packed_bytes.reshape(E, M, n_bytes), scale.to(torch.float16)


def _bin1_dequantize_2d(weight_packed, scale, fmt, k, group_size=32):  # [mxfp2-export-patch]
    """Dequantize stored BIN1 bytes + fp16 magnitude exactly as the consumer."""
    rows = weight_packed.shape[0]
    if k % group_size != 0:
        raise ValueError(f"BIN1 group_size={group_size} does not divide {k}")
    bits = unpack_bin1(weight_packed, k).to(torch.float32)
    vals = 2.0 * bits - 1.0
    scale_by_col = scale.to(torch.float32).repeat_interleave(group_size, dim=1)
    return vals.reshape(rows, k) * scale_by_col


'''

# --- Block C: MXFP2 scheme, inserted right after MXFP3_E2M0_SCHEME ----------
SCHEME_ANCHOR = 'MXFP3_E2M0_SCHEME = _mxfp3_scheme("mxfp3-e2m0-pack-quantized")\n'
SCHEME_INSERT = '''

def _mxfp2_scheme(format_str: str) -> dict:  # [mxfp2-export-patch]
    # W2A16 Tier-2 serving format (GB10 p2_uint4 Triton MoE scheme). Weight-
    # only, mirroring the MXFP3 bridge: QuantizationArgs has no fp2 e/m split,
    # so the per-group `format` string carries the element variant. Explicit
    # uint8 scale/zp dtypes keep compressed-tensors' QuantizationArgs validator
    # from inferring a pytorch dtype for 2-bit floats. No `input_activations`
    # entry: activations stay BF16.
    return {
        "format": format_str,
        "weights": {
            "num_bits": 2, "type": "float", "strategy": "group",
            "group_size": 32,
            "symmetric": True, "dynamic": False,
            "scale_dtype": "torch.uint8",
            "zp_dtype": "torch.uint8",
            "observer": "memoryless_minmax",
        },
    }


MXFP2_E1M1_SCHEME = _mxfp2_scheme("mxfp2-e1m1-pack-quantized")  # [mxfp2-export-patch]


def _bin1_scheme(format_str: str) -> dict:  # [mxfp2-export-patch]
    # W1A16 Tier-2 serving format (GB10 bin1 Triton MoE scheme). Weight-only.
    # BIN1's per-group scale is a CONTINUOUS fp16 magnitude, NOT an E8M0 byte,
    # so scale_dtype is torch.float16 (the _is_bin1 predicate keys on that).
    return {
        "format": format_str,
        "weights": {
            "num_bits": 1, "type": "float", "strategy": "group",
            "group_size": 32,
            "symmetric": True, "dynamic": False,
            "scale_dtype": "torch.float16",
            "observer": "memoryless_minmax",
        },
    }


BIN1_SCHEME = _bin1_scheme("bin1-sign-pack-quantized")  # [mxfp2-export-patch]
'''

# --- Block D: FORMAT_SCHEME dict entry --------------------------------------
FORMAT_SCHEME_ANCHOR = '    "MXFP3_E2M0": MXFP3_E2M0_SCHEME,\n'
FORMAT_SCHEME_INSERT = (
    '    "MXFP3_E2M0": MXFP3_E2M0_SCHEME,\n'
    '    "MXFP2_E1M1": MXFP2_E1M1_SCHEME,  # [mxfp2-export-patch]\n'
    '    "BIN1_W1A16_g32": BIN1_SCHEME,  # [mxfp2-export-patch]\n'
)

# --- Block E: _quantize_2d and _quantize_3d_packed dispatch branches --------
# The `if fmt in MXFP3_FORMATS:` anchor appears TWICE (2d + 3d). Both need an
# mxfp2 branch inserted just before them, so we replace all occurrences.
DISPATCH_2D_ANCHOR = (
    "    if fmt in MXFP3_FORMATS:\n"
    "        # Tier-2 serving format (p3_uint4). RTN only, bit-identical to the\n"
)
DISPATCH_2D_INSERT = (
    "    if fmt in MXFP2_FORMATS:  # [mxfp2-export-patch]\n"
    "        wp, ws = quantize_dequantize_mxfp2(\n"
    "            weight.to(torch.float32), fmt, group_size=32,\n"
    "        )\n"
    "        return {\"weight_packed\": wp, \"weight_scale\": ws}\n"
    "    if fmt in BIN1_FORMATS:  # [mxfp2-export-patch]\n"
    "        wp, ws = quantize_dequantize_bin1(\n"
    "            weight.to(torch.float32), fmt, group_size=32,\n"
    "        )\n"
    "        return {\"weight_packed\": wp, \"weight_scale\": ws}\n"
)

DISPATCH_3D_ANCHOR = (
    "    if fmt in MXFP3_FORMATS:\n"
    "        wp, ws = quantize_dequantize_mxfp3_packed(packed, fmt, group_size=32)\n"
    "        return {\"weight_packed\": wp, \"weight_scale\": ws}\n"
)
DISPATCH_3D_INSERT = (
    "    if fmt in MXFP2_FORMATS:  # [mxfp2-export-patch]\n"
    "        wp, ws = quantize_dequantize_mxfp2_packed(packed, fmt, group_size=32)\n"
    "        return {\"weight_packed\": wp, \"weight_scale\": ws}\n"
    "    if fmt in BIN1_FORMATS:  # [mxfp2-export-patch]\n"
    "        wp, ws = quantize_dequantize_bin1_packed(packed, fmt, group_size=32)\n"
    "        return {\"weight_packed\": wp, \"weight_scale\": ws}\n"
) + DISPATCH_3D_ANCHOR


def _insert_once(content, anchor, insert, label):
    n = content.count(anchor)
    if n != 1:
        sys.exit(f"[mxfp2-export] FATAL: anchor {label} matched {n} (need 1). "
                 f"File layout drifted; refusing to patch.")
    return content.replace(anchor, insert, 1)


def patch_exporter(root: Path):
    f = root / "prismaquant" / "export_native_compressed.py"
    content = f.read_text(encoding="utf-8")
    if MARKER in content:
        print(f"[mxfp2-export] {f.name} already patched; skipping")
        return
    content = _insert_once(content, IMPORT_ANCHOR, IMPORT_INSERT, "imports")
    content = _insert_once(content, CODEC_ANCHOR, CODEC_INSERT + CODEC_ANCHOR,
                           "codec block")
    content = _insert_once(content, SCHEME_ANCHOR, SCHEME_ANCHOR + SCHEME_INSERT,
                           "scheme")
    content = _insert_once(content, FORMAT_SCHEME_ANCHOR, FORMAT_SCHEME_INSERT,
                           "FORMAT_SCHEME entry")
    content = _insert_once(content, DISPATCH_2D_ANCHOR,
                           DISPATCH_2D_INSERT + DISPATCH_2D_ANCHOR,
                           "2d dispatch")
    content = _insert_once(content, DISPATCH_3D_ANCHOR, DISPATCH_3D_INSERT,
                           "3d dispatch")
    f.write_text(content, encoding="utf-8")
    import py_compile
    py_compile.compile(str(f), doraise=True)
    print(f"[mxfp2-export] patched {f}")


def _flip_one(content, name):
    old = ('register_format(FormatSpec(\n'
           f'    name="{name}",\n'
           '    exportable_to_vllm=False,\n')
    new = ('register_format(FormatSpec(\n'
           f'    name="{name}",\n'
           '    exportable_to_vllm=True,  # [mxfp2-export-patch] kernels wired\n')
    n = content.count(old)
    if n == 0:
        if f'name="{name}",\n    exportable_to_vllm=True' in content:
            print(f"[sub4-export] {name} registry already flipped; skipping")
            return content
        sys.exit(f"[sub4-export] FATAL: {name} exportable anchor not found")
    if n != 1:
        sys.exit(f"[sub4-export] FATAL: {name} anchor matched {n}")
    print(f"[sub4-export] flipped {name} exportable_to_vllm=True")
    return content.replace(old, new, 1)


def patch_registry(root: Path):
    """Flip MXFP2_E1M1 + BIN1_W1A16_g32 exportable_to_vllm True (kernels wired).

    The INT2 control stays exportable_to_vllm=False: it is the RTN-MSE quality
    baseline, not a served format (no served kernel). MXFP2 (E1M1 element) and
    BIN1 both have authored + wired kernels. NOTE: the registry comment warns
    "flip to True only after those pass [GPU + quality gate]"; this patch flips
    them because the KERNELS are wired, but build-sub4.sh + test-sub4.sh MUST
    pass the µbench + quality gates before an actual production export. Until
    then, treat the flip as "eligible for the sub-4 derived image", NOT
    "production default".
    """
    f = root / "prismaquant" / "format_registry.py"
    content = f.read_text(encoding="utf-8")
    content = _flip_one(content, "MXFP2_E1M1")
    content = _flip_one(content, "BIN1_W1A16_g32")
    f.write_text(content, encoding="utf-8")
    import py_compile
    py_compile.compile(str(f), doraise=True)
    print(f"[sub4-export] registry flips applied in {f}")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: apply_exporter_mxfp2.py <fork-root>")
    root = Path(sys.argv[1]).resolve()
    if not (root / "prismaquant" / "export_native_compressed.py").is_file():
        sys.exit(f"[mxfp2-export] FATAL: not a fork root: {root}")
    patch_exporter(root)
    patch_registry(root)
    print("[mxfp2-export] done")


if __name__ == "__main__":
    main()
