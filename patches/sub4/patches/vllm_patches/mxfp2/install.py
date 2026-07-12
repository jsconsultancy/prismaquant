#!/usr/bin/env python3
# [mxfp2-patch] PrismaQuant spark-improvements MXFP2 packed-2-bit installer.
"""Overlay the MXFP2 W2A16 compressed-tensors scheme onto an installed vLLM.

Python-only: copies the scheme/kernel files into vLLM's compressed_tensors
packages and applies anchor-verified text insertions to
``compressed_tensors.py`` (import, ``_is_mxfp2`` predicate, dispatch branch)
plus the MoE dispatch branch. Idempotent — re-running on a patched tree
refreshes the copied files and leaves the insertions alone. Any missing
anchor aborts loudly: this patch is pinned to the eugr-nightly vLLM layout
(same anchors as the MXFP3/MXFP6 overlays) and must not silently half-apply.

GPU-UNPROVEN: the Tier-2 kernels are correct-by-construction (CPU-twin
pinned) but have not been run on the GPU. Do not flip the registry
``exportable_to_vllm`` to True until ``tools/dgx_ops/mxfp2`` GPU checks pass.

Usage:
    python3 install.py [--verify-import]
"""
from __future__ import annotations

import argparse
import py_compile
import shutil
import sys
from pathlib import Path

MARKER = "[mxfp2-patch]"

# (filename, destination package) pairs; "schemes" is the compressed_tensors
# schemes package, "moe" the compressed_tensors_moe package.
COPY_SPECS = (
    ("mxfp2_dequant.py", "schemes"),
    ("compressed_tensors_w2a16_mxfp2.py", "schemes"),
    ("mxfp2_fused_moe_triton.py", "schemes"),
    ("mxfp2_linear_triton.py", "schemes"),
    ("compressed_tensors_moe_w2a16_mxfp2.py", "moe"),
)

IMPORT_ANCHOR = (
    "from compressed_tensors.config import CompressionFormat, "
    "SparsityCompressionConfig\n"
)
IMPORT_INSERT = (
    "from vllm.model_executor.layers.quantization.compressed_tensors.schemes"
    ".compressed_tensors_w2a16_mxfp2 import (  # noqa: E501  [mxfp2-patch]\n"
    "    CompressedTensorsW2A16Mxfp2,\n"
    ")\n"
)

PREDICATE_ANCHOR = "    @staticmethod\n    def _is_mxfp4("
PREDICATE_INSERT = """    @staticmethod
    def _is_mxfp2(quant_args: QuantizationArgs) -> bool:  # [mxfp2-patch]
        if quant_args is None:
            return False
        return (
            quant_args.strategy == QuantizationStrategy.GROUP.value
            and quant_args.symmetric
            and quant_args.group_size == 32
            and quant_args.type == QuantizationType.FLOAT
            and quant_args.num_bits == 2
            and quant_args.scale_dtype == torch.uint8
        )

"""

DISPATCH_ANCHOR = "        if self._is_mxfp4(weight_quant):"
DISPATCH_INSERT = """        if self._is_mxfp2(weight_quant):  # [mxfp2-patch]
            if input_quant is not None:
                raise ValueError(
                    "MXFP2 bridge is weight-only (W2A16); got an "
                    "input_activations quantization entry"
                )
            if format == "mxfp2-e1m1-pack-quantized":
                return CompressedTensorsW2A16Mxfp2("fp2_e1m1")
            raise ValueError(
                "2-bit float weights need an explicit "
                "mxfp2-e1m1-pack-quantized format string to select the fp2 "
                f"element variant; got {format!r}"
            )

"""

MOE_DISPATCH_ANCHOR = "        if quant_config._is_mxfp4(weight_quant):"
MOE_DISPATCH_INSERT = """        if quant_config._is_mxfp2(weight_quant):  # [mxfp2-patch]
            from .compressed_tensors_moe_w2a16_mxfp2 import (
                CompressedTensorsW2A16Mxfp2MoEMethod,
            )

            if input_quant is not None:
                raise ValueError(
                    "MXFP2 MoE bridge is weight-only (W2A16); got an "
                    "input_activations quantization entry"
                )
            if format == "mxfp2-e1m1-pack-quantized":
                variant = "fp2_e1m1"
            else:
                raise ValueError(
                    "MXFP2 MoE weights need an explicit "
                    "mxfp2-e1m1-pack-quantized format string to select the "
                    f"fp2 element variant; got {format!r}"
                )
            return CompressedTensorsW2A16Mxfp2MoEMethod(
                layer.moe_config, variant
            )

"""


def _insert_once(content: str, anchor: str, insert: str, label: str) -> str:
    count = content.count(anchor)
    if count != 1:
        sys.exit(
            f"[mxfp2-install] FATAL: anchor for {label} matched {count} "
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
        sys.exit("[mxfp2-install] FATAL: vllm is not importable here")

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
        sys.exit(f"[mxfp2-install] FATAL: unexpected vLLM tree at {vllm_root}")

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
        print(f"[mxfp2-install] copied {fname} -> {dst}")

    content = ct_py.read_text(encoding="utf-8")
    if MARKER in content:
        print(f"[mxfp2-install] {ct_py.name} already patched; insertions kept")
    else:
        content = _insert_once(content, IMPORT_ANCHOR, IMPORT_INSERT, "import")
        content = _insert_once(
            content, PREDICATE_ANCHOR, PREDICATE_INSERT, "_is_mxfp2 predicate"
        )
        content = _insert_once(
            content, DISPATCH_ANCHOR, DISPATCH_INSERT, "dispatch branch"
        )
        ct_py.write_text(content, encoding="utf-8")
        py_compile.compile(str(ct_py), doraise=True)
        print(f"[mxfp2-install] patched {ct_py}")

    moe_content = moe_py.read_text(encoding="utf-8")
    if MARKER in moe_content:
        print(f"[mxfp2-install] {moe_py.name} already patched; insertions kept")
    else:
        moe_content = _insert_once(
            moe_content,
            MOE_DISPATCH_ANCHOR,
            MOE_DISPATCH_INSERT,
            "MoE dispatch branch",
        )
        moe_py.write_text(moe_content, encoding="utf-8")
        py_compile.compile(str(moe_py), doraise=True)
        print(f"[mxfp2-install] patched {moe_py}")

    if args.verify_import:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
            CompressedTensorsConfig,
        )

        if not hasattr(CompressedTensorsConfig, "_is_mxfp2"):
            sys.exit("[mxfp2-install] FATAL: _is_mxfp2 missing after patch")
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w2a16_mxfp2 import (  # noqa: E501
            CompressedTensorsW2A16Mxfp2MoEMethod,
        )

        assert CompressedTensorsW2A16Mxfp2MoEMethod is not None
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp2_fused_moe_triton import (  # noqa: E501
            fused_experts_mxfp2,
        )

        assert fused_experts_mxfp2 is not None
        print(
            "[mxfp2-install] verify-import OK: _is_mxfp2 + MoE method + "
            "Tier-2 Triton kernel module present"
        )

    print("[mxfp2-install] done")


if __name__ == "__main__":
    main()
