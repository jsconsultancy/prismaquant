#!/usr/bin/env python3
# [nvfp4-2of4-patch] PrismaQuant NVFP4 2:4-sparse (W4A4-2of4) serving bridge installer.
"""Overlay the W4A4-2of4 (NVFP4 2:4-structured-sparse) compressed-tensors scheme
onto an installed vLLM.

Python-only: copies the scheme file into vLLM's compressed_tensors `schemes`
package and applies anchor-verified text insertions to ``compressed_tensors.py``
(import + a dispatch branch). Idempotent — re-running on a patched tree refreshes
the copied file and leaves the insertion alone. Any missing anchor aborts loudly:
this patch is pinned to the eugr-nightly vLLM layout (same anchors as the MXFP6 /
MXFP3 overlays) and must not silently half-apply on a different tree.

Unlike the MXFP{3,6} bridges, the served weight here is NVFP4 (the QuantizationArgs
are byte-identical to the dense NVFP4 path: tensor_group, float, 4 bits, group 16,
fp8 scales). The discriminator is therefore the per-layer ``format`` STRING
``nvfp4-2of4-sparse`` (emitted by export_native_compressed.py's NVFP4_2OF4_SCHEME),
NOT a num_bits predicate. The dispatch branch is inserted BEFORE the existing
``_is_nvfp4_format`` check so a 2:4-sparse layer routes to the sparse GEMM scheme
instead of the dense ``CompressedTensorsW4A4Fp4``.

The scheme requires the ``prismaquant_nvfp4_2of4`` CUDA extension (the GB10
sm_121a sparse block-scaled GEMM). The derived Dockerfile AOT-builds + pip-installs
it; this installer only verifies it is importable when --verify-import is passed.

Usage:
    python3 install.py [--verify-import]
"""
from __future__ import annotations

import argparse
import py_compile
import shutil
import sys
from pathlib import Path

MARKER = "[nvfp4-2of4-patch]"

# (filename, destination package) pairs; "schemes" is the compressed_tensors
# schemes package. Only the dense Linear scheme is needed (no MoE variant yet:
# the sparse GEMM scheme does not support the per-expert 3D packed path).
COPY_SPECS = (
    ("compressed_tensors_w4a4_2of4_nvfp4.py", "schemes"),
)

IMPORT_ANCHOR = (
    "from compressed_tensors.config import CompressionFormat, "
    "SparsityCompressionConfig\n"
)
IMPORT_INSERT = (
    "from vllm.model_executor.layers.quantization.compressed_tensors.schemes"
    ".compressed_tensors_w4a4_2of4_nvfp4 import (  # noqa: E501  [nvfp4-2of4-patch]\n"
    "    CompressedTensorsW4A4Sparse2of4Nvfp4,\n"
    ")\n"
)

# Insert the sparse branch BEFORE the dense NVFP4 detector. The dense branch
# `if self._is_nvfp4_format(weight_quant):` would otherwise claim the layer
# (the weight QuantizationArgs are identical); we intercept on the format string.
DISPATCH_ANCHOR = "        if self._is_nvfp4_format(weight_quant):\n"
DISPATCH_INSERT = """        if format == "nvfp4-2of4-sparse":  # [nvfp4-2of4-patch]
            # NVFP4 2:4-structured-sparse (W4A4-2of4), GB10 sm_121a. The on-disk
            # weight is the CUTLASS StructuredSparseCompressor output
            # (weight_a_comp / weight_e / weight_sfa); the activation is quantized
            # to dense NVFP4 at apply time. Weight + input QuantizationArgs both
            # look like NVFP4, so the per-layer `format` string is the only
            # discriminator vs the dense CompressedTensorsW4A4Fp4 below.
            return CompressedTensorsW4A4Sparse2of4Nvfp4()

"""


def _insert_once(content: str, anchor: str, insert: str, label: str) -> str:
    count = content.count(anchor)
    if count != 1:
        sys.exit(
            f"[nvfp4-2of4-install] FATAL: anchor for {label} matched {count} "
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
        sys.exit("[nvfp4-2of4-install] FATAL: vllm is not importable here")

    vllm_root = Path(vllm.__file__).resolve().parent
    ct_dir = vllm_root / "model_executor/layers/quantization/compressed_tensors"
    schemes_dir = ct_dir / "schemes"
    ct_py = ct_dir / "compressed_tensors.py"
    if not schemes_dir.is_dir() or not ct_py.is_file():
        sys.exit(f"[nvfp4-2of4-install] FATAL: unexpected vLLM tree at {vllm_root}")

    here = Path(__file__).resolve().parent
    dest_dirs = {"schemes": schemes_dir}
    for fname, dest_key in COPY_SPECS:
        src = here / fname
        dst = dest_dirs[dest_key] / fname
        shutil.copyfile(src, dst)
        py_compile.compile(str(dst), doraise=True)
        print(f"[nvfp4-2of4-install] copied {fname} -> {dst}")

    content = ct_py.read_text(encoding="utf-8")
    if MARKER in content:
        print(f"[nvfp4-2of4-install] {ct_py.name} already patched; insertions kept")
    else:
        content = _insert_once(content, IMPORT_ANCHOR, IMPORT_INSERT, "import")
        content = _insert_once(
            content, DISPATCH_ANCHOR, DISPATCH_INSERT, "sparse dispatch branch"
        )
        ct_py.write_text(content, encoding="utf-8")
        py_compile.compile(str(ct_py), doraise=True)
        print(f"[nvfp4-2of4-install] patched {ct_py}")

    if args.verify_import:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
            CompressedTensorsConfig,
        )

        assert CompressedTensorsConfig is not None
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_2of4_nvfp4 import (  # noqa: E501
            CompressedTensorsW4A4Sparse2of4Nvfp4,
        )

        assert CompressedTensorsW4A4Sparse2of4Nvfp4 is not None
        # The scheme constructor needs the CUDA extension; importing it proves the
        # AOT-built wheel shipped into the image.
        import prismaquant_nvfp4_2of4 as _ext

        assert hasattr(_ext, "sparse_gemm_2of4") and hasattr(_ext, "compress_2of4")
        print(
            "[nvfp4-2of4-install] verify-import OK: scheme + prismaquant_nvfp4_2of4 "
            f"ext present (sf_vec_size={int(_ext.sf_vec_size())})"
        )

    print("[nvfp4-2of4-install] done")


if __name__ == "__main__":
    main()
