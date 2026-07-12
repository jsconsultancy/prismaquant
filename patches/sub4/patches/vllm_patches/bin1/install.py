#!/usr/bin/env python3
# [bin1-patch] PrismaQuant spark-improvements BIN1 packed-1-bit installer.
"""Overlay the BIN1 W1A16 compressed-tensors scheme onto an installed vLLM.

Python-only overlay, same anchor-verified idempotent pattern as the MXFP2/MXFP3
installers. The BIN1 predicate keys on ``num_bits == 1`` + a FLOAT (fp16) scale
dtype — bin1's group scale is a CONTINUOUS magnitude, not a uint8 E8M0 byte, so
the predicate does NOT require ``scale_dtype == torch.uint8``.

GPU-UNPROVEN: do not flip the registry ``exportable_to_vllm`` to True until
``tools/dgx_ops/bin1`` GPU checks AND the 1-bit quality gate pass.

Usage:
    python3 install.py [--verify-import]
"""
from __future__ import annotations

import argparse
import py_compile
import shutil
import sys
from pathlib import Path

MARKER = "[bin1-patch]"

COPY_SPECS = (
    ("bin1_dequant.py", "schemes"),
    ("compressed_tensors_w1a16_bin1.py", "schemes"),
    ("bin1_fused_moe_triton.py", "schemes"),
    ("bin1_linear_triton.py", "schemes"),
    ("compressed_tensors_moe_w1a16_bin1.py", "moe"),
)

IMPORT_ANCHOR = (
    "from compressed_tensors.config import CompressionFormat, "
    "SparsityCompressionConfig\n"
)
IMPORT_INSERT = (
    "from vllm.model_executor.layers.quantization.compressed_tensors.schemes"
    ".compressed_tensors_w1a16_bin1 import (  # noqa: E501  [bin1-patch]\n"
    "    CompressedTensorsW1A16Bin1,\n"
    ")\n"
)

PREDICATE_ANCHOR = "    @staticmethod\n    def _is_mxfp4("
PREDICATE_INSERT = """    @staticmethod
    def _is_bin1(quant_args: QuantizationArgs) -> bool:  # [bin1-patch]
        if quant_args is None:
            return False
        # BIN1's group scale is a CONTINUOUS fp16 magnitude, not E8M0 — so we
        # do NOT gate on scale_dtype == uint8 (that would reject fp16 scales).
        return (
            quant_args.strategy == QuantizationStrategy.GROUP.value
            and quant_args.symmetric
            and quant_args.group_size == 32
            and quant_args.type == QuantizationType.FLOAT
            and quant_args.num_bits == 1
        )

"""

DISPATCH_ANCHOR = "        if self._is_mxfp4(weight_quant):"
DISPATCH_INSERT = """        if self._is_bin1(weight_quant):  # [bin1-patch]
            if input_quant is not None:
                raise ValueError(
                    "BIN1 bridge is weight-only (W1A16); got an "
                    "input_activations quantization entry"
                )
            if format == "bin1-sign-pack-quantized":
                return CompressedTensorsW1A16Bin1("bin1")
            raise ValueError(
                "1-bit weights need an explicit bin1-sign-pack-quantized "
                f"format string; got {format!r}"
            )

"""

MOE_DISPATCH_ANCHOR = "        if quant_config._is_mxfp4(weight_quant):"
MOE_DISPATCH_INSERT = """        if quant_config._is_bin1(weight_quant):  # [bin1-patch]
            from .compressed_tensors_moe_w1a16_bin1 import (
                CompressedTensorsW1A16Bin1MoEMethod,
            )

            if input_quant is not None:
                raise ValueError(
                    "BIN1 MoE bridge is weight-only (W1A16); got an "
                    "input_activations quantization entry"
                )
            if format != "bin1-sign-pack-quantized":
                raise ValueError(
                    "BIN1 MoE weights need an explicit "
                    f"bin1-sign-pack-quantized format string; got {format!r}"
                )
            return CompressedTensorsW1A16Bin1MoEMethod(layer.moe_config, "bin1")

"""


def _insert_once(content: str, anchor: str, insert: str, label: str) -> str:
    count = content.count(anchor)
    if count != 1:
        sys.exit(
            f"[bin1-install] FATAL: anchor for {label} matched {count} "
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
        sys.exit("[bin1-install] FATAL: vllm is not importable here")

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
        sys.exit(f"[bin1-install] FATAL: unexpected vLLM tree at {vllm_root}")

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
        print(f"[bin1-install] copied {fname} -> {dst}")

    content = ct_py.read_text(encoding="utf-8")
    if MARKER in content:
        print(f"[bin1-install] {ct_py.name} already patched; insertions kept")
    else:
        content = _insert_once(content, IMPORT_ANCHOR, IMPORT_INSERT, "import")
        content = _insert_once(
            content, PREDICATE_ANCHOR, PREDICATE_INSERT, "_is_bin1 predicate"
        )
        content = _insert_once(
            content, DISPATCH_ANCHOR, DISPATCH_INSERT, "dispatch branch"
        )
        ct_py.write_text(content, encoding="utf-8")
        py_compile.compile(str(ct_py), doraise=True)
        print(f"[bin1-install] patched {ct_py}")

    moe_content = moe_py.read_text(encoding="utf-8")
    if MARKER in moe_content:
        print(f"[bin1-install] {moe_py.name} already patched; insertions kept")
    else:
        moe_content = _insert_once(
            moe_content,
            MOE_DISPATCH_ANCHOR,
            MOE_DISPATCH_INSERT,
            "MoE dispatch branch",
        )
        moe_py.write_text(moe_content, encoding="utf-8")
        py_compile.compile(str(moe_py), doraise=True)
        print(f"[bin1-install] patched {moe_py}")

    if args.verify_import:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
            CompressedTensorsConfig,
        )

        if not hasattr(CompressedTensorsConfig, "_is_bin1"):
            sys.exit("[bin1-install] FATAL: _is_bin1 missing after patch")
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w1a16_bin1 import (  # noqa: E501
            CompressedTensorsW1A16Bin1MoEMethod,
        )

        assert CompressedTensorsW1A16Bin1MoEMethod is not None
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.bin1_fused_moe_triton import (  # noqa: E501
            fused_experts_bin1,
        )

        assert fused_experts_bin1 is not None
        print(
            "[bin1-install] verify-import OK: _is_bin1 + MoE method + "
            "Tier-2 Triton kernel module present"
        )

    print("[bin1-install] done")


if __name__ == "__main__":
    main()
