#!/usr/bin/env python3
# [mxfp6-patch] PrismaQuant spark-improvements MXFP6 Tier-1 bridge installer.
"""Overlay the MXFP6 W6A16 compressed-tensors scheme onto an installed vLLM.

Python-only: copies the scheme/kernel files into vLLM's compressed_tensors
packages and applies anchor-verified text insertions to
``compressed_tensors.py`` (import, ``_is_mxfp6`` predicate, dispatch branch).
Idempotent — re-running on a patched tree refreshes the copied files and
leaves the insertions alone. Any missing anchor aborts loudly: this patch is
pinned to the eugr-nightly vLLM 0.22.1 layout and must not silently
half-apply on a different tree.

Usage:
    python3 install.py [--verify-import]
"""
from __future__ import annotations

import argparse
import py_compile
import shutil
import sys
from pathlib import Path

MARKER = "[mxfp6-patch]"

# (filename, destination package) pairs; "schemes" is the compressed_tensors
# schemes package, "moe" the compressed_tensors_moe package. Pinned by
# tests/test_vllm_patches_mxfp6.py so the Tier-2 kernel module cannot be
# dropped from the overlay silently.
COPY_SPECS = (
    ("mxfp6_dequant.py", "schemes"),
    ("compressed_tensors_w6a16_mxfp6.py", "schemes"),
    ("mxfp6_fused_moe_triton.py", "schemes"),
    ("mxfp6_linear_triton.py", "schemes"),
    ("mxfp6_tier3_moe.py", "schemes"),
    ("compressed_tensors_moe_w6a16_mxfp6.py", "moe"),
)

IMPORT_ANCHOR = (
    "from compressed_tensors.config import CompressionFormat, "
    "SparsityCompressionConfig\n"
)
IMPORT_INSERT = (
    "from vllm.model_executor.layers.quantization.compressed_tensors.schemes"
    ".compressed_tensors_w6a16_mxfp6 import (  # noqa: E501  [mxfp6-patch]\n"
    "    CompressedTensorsW6A16Mxfp6,\n"
    ")\n"
)

PREDICATE_ANCHOR = "    @staticmethod\n    def _is_mxfp4("
PREDICATE_INSERT = """    @staticmethod
    def _is_mxfp6(quant_args: QuantizationArgs) -> bool:  # [mxfp6-patch]
        if quant_args is None:
            return False
        return (
            quant_args.strategy == QuantizationStrategy.GROUP.value
            and quant_args.symmetric
            and quant_args.group_size == 32
            and quant_args.type == QuantizationType.FLOAT
            and quant_args.num_bits == 6
            and quant_args.scale_dtype == torch.uint8
        )

"""

DISPATCH_ANCHOR = "        if self._is_mxfp4(weight_quant):"
DISPATCH_INSERT = """        if self._is_mxfp6(weight_quant):  # [mxfp6-patch]
            if input_quant is not None:
                raise ValueError(
                    "MXFP6 Tier-1 bridge is weight-only (W6A16); got an "
                    "input_activations quantization entry"
                )
            # The format string carries both the fp6 element variant AND the
            # on-disk packing: quark Pack_fp6 ("...-pack-quantized", Tier-1
            # quality / Tier-3) vs the coalesced p6_uint4 layout
            # ("...-p6uint4-pack-quantized", the preferred Tier-2 packed path).
            if format == "mxfp6-e3m2-pack-quantized":
                return CompressedTensorsW6A16Mxfp6("fp6_e3m2")
            if format == "mxfp6-e2m3-pack-quantized":
                return CompressedTensorsW6A16Mxfp6("fp6_e2m3")
            if format == "mxfp6-e3m2-p6uint4-pack-quantized":
                return CompressedTensorsW6A16Mxfp6("fp6_e3m2", p6uint4=True)
            if format == "mxfp6-e2m3-p6uint4-pack-quantized":
                return CompressedTensorsW6A16Mxfp6("fp6_e2m3", p6uint4=True)
            raise ValueError(
                "6-bit float weights need an explicit "
                "mxfp6-{e3m2,e2m3}[-p6uint4]-pack-quantized format string to "
                f"select the fp6 element variant + layout; got {format!r}"
            )

"""

MOE_DISPATCH_ANCHOR = "        if quant_config._is_mxfp4(weight_quant):"
MOE_DISPATCH_INSERT = """        if quant_config._is_mxfp6(weight_quant):  # [mxfp6-patch]
            from .compressed_tensors_moe_w6a16_mxfp6 import (
                CompressedTensorsW6A16Mxfp6MoEMethod,
            )

            if input_quant is not None:
                raise ValueError(
                    "MXFP6 Tier-1 MoE bridge is weight-only (W6A16); got an "
                    "input_activations quantization entry"
                )
            # See the dense branch: the format string selects element variant
            # + packing (quark Pack_fp6 vs coalesced p6_uint4).
            p6uint4 = False
            if format == "mxfp6-e3m2-pack-quantized":
                variant = "fp6_e3m2"
            elif format == "mxfp6-e2m3-pack-quantized":
                variant = "fp6_e2m3"
            elif format == "mxfp6-e3m2-p6uint4-pack-quantized":
                variant, p6uint4 = "fp6_e3m2", True
            elif format == "mxfp6-e2m3-p6uint4-pack-quantized":
                variant, p6uint4 = "fp6_e2m3", True
            else:
                raise ValueError(
                    "MXFP6 MoE weights need an explicit "
                    "mxfp6-{e3m2,e2m3}[-p6uint4]-pack-quantized format string "
                    f"to select the fp6 element variant + layout; got {format!r}"
                )
            return CompressedTensorsW6A16Mxfp6MoEMethod(
                layer.moe_config, variant, p6uint4=p6uint4
            )

"""


def _insert_once(content: str, anchor: str, insert: str, label: str) -> str:
    count = content.count(anchor)
    if count != 1:
        sys.exit(
            f"[mxfp6-install] FATAL: anchor for {label} matched {count} "
            f"times (need exactly 1). vLLM layout drifted; refusing to "
            f"patch. Anchor: {anchor!r}"
        )
    return content.replace(anchor, insert + anchor, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-import", action="store_true")
    args = parser.parse_args()

    try:
        import vllm
    except ImportError:
        sys.exit("[mxfp6-install] FATAL: vllm is not importable here")

    vllm_root = Path(vllm.__file__).resolve().parent
    ct_dir = vllm_root / "model_executor/layers/quantization/compressed_tensors"
    schemes_dir = ct_dir / "schemes"
    moe_dir = ct_dir / "compressed_tensors_moe"
    ct_py = ct_dir / "compressed_tensors.py"
    moe_py = moe_dir / "compressed_tensors_moe.py"
    if (
        not schemes_dir.is_dir()
        or not ct_py.is_file()
        or not moe_py.is_file()
    ):
        sys.exit(f"[mxfp6-install] FATAL: unexpected vLLM tree at {vllm_root}")

    here = Path(__file__).resolve().parent
    dest_dirs = {"schemes": schemes_dir, "moe": moe_dir}
    copies = tuple(
        (fname, dest_dirs[dest_key]) for fname, dest_key in COPY_SPECS
    )
    for fname, dst_dir in copies:
        src = here / fname
        dst = dst_dir / fname
        shutil.copyfile(src, dst)
        py_compile.compile(str(dst), doraise=True)
        print(f"[mxfp6-install] copied {fname} -> {dst}")

    content = ct_py.read_text(encoding="utf-8")
    if MARKER in content:
        print(f"[mxfp6-install] {ct_py.name} already patched; insertions kept")
    else:
        content = _insert_once(content, IMPORT_ANCHOR, IMPORT_INSERT, "import")
        content = _insert_once(
            content, PREDICATE_ANCHOR, PREDICATE_INSERT, "_is_mxfp6 predicate"
        )
        content = _insert_once(
            content, DISPATCH_ANCHOR, DISPATCH_INSERT, "dispatch branch"
        )
        ct_py.write_text(content, encoding="utf-8")
        py_compile.compile(str(ct_py), doraise=True)
        print(f"[mxfp6-install] patched {ct_py}")

    moe_content = moe_py.read_text(encoding="utf-8")
    if MARKER in moe_content:
        print(f"[mxfp6-install] {moe_py.name} already patched; insertions kept")
    else:
        moe_content = _insert_once(
            moe_content,
            MOE_DISPATCH_ANCHOR,
            MOE_DISPATCH_INSERT,
            "MoE dispatch branch",
        )
        moe_py.write_text(moe_content, encoding="utf-8")
        py_compile.compile(str(moe_py), doraise=True)
        print(f"[mxfp6-install] patched {moe_py}")

    if args.verify_import:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
            CompressedTensorsConfig,
        )

        if not hasattr(CompressedTensorsConfig, "_is_mxfp6"):
            sys.exit("[mxfp6-install] FATAL: _is_mxfp6 missing after patch")
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w6a16_mxfp6 import (  # noqa: E501
            CompressedTensorsW6A16Mxfp6MoEMethod,
        )

        assert CompressedTensorsW6A16Mxfp6MoEMethod is not None
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_fused_moe_triton import (  # noqa: E501
            fused_experts_mxfp6,
        )

        assert fused_experts_mxfp6 is not None
        print(
            "[mxfp6-install] verify-import OK: _is_mxfp6 + MoE method + "
            "Tier-2 Triton kernel module present"
        )

    print("[mxfp6-install] done")


if __name__ == "__main__":
    main()
