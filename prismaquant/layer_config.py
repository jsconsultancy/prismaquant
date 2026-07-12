"""Shared layer-config parsing helpers.

PrismaQuant writes allocator assignments in a few shapes: shorthand strings,
integer bit widths, and AutoRound-style dictionaries. Keep the production
parser in one place so export, recache, KL validation, and small tools cannot
silently disagree about the same recipe.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from prismaquant.schemas import validate_layer_config_payload


def strip_weight(name: str) -> str:
    """Normalize tensor names to module qnames."""
    return name[:-len(".weight")] if name.endswith(".weight") else name


# GGUF k-quant + IQ lane (llama.cpp / vLLM-GGUF serving). Kept as an explicit
# literal so this module stays torch-free; pinned to gguf_formats.GGUF_BLOCK_BYTES
# by test_gguf_formats.test_layer_config_gguf_names_stay_in_sync.
_GGUF_FORMAT_NAMES = frozenset(
    {"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0",
     "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL"}
)


def canonicalize_format(entry: dict | str | int) -> str:
    """Map a layer-config entry to an export/runtime format name.

    This parser is runtime-neutral: research formats such as E5M2 are
    canonicalized here, then serving/export profiles decide whether they are
    legal for a concrete backend.
    """
    if isinstance(entry, dict):
        dt = entry.get("data_type")
        bits = int(entry.get("bits", 0))
        if dt == "gguf":
            gguf_type = str(entry.get("gguf_type", "")).upper()
            if gguf_type not in _GGUF_FORMAT_NAMES:
                raise ValueError(f"unsupported gguf scheme: {entry!r}")
            return gguf_type
        if dt == "nv_fp" and bits == 4:
            if (entry.get("sparse_2of4") or entry.get("structured_2of4")
                    or entry.get("sparsity_keep") == 0.5):
                return "NVFP4_2OF4"
            return "NVFP4"
        if dt == "mx_fp" and bits == 3:
            return "MXFP3_E2M0"
        if dt == "mx_fp" and bits == 4:
            return "MXFP4"
        if dt == "mx_fp" and bits == 8:
            elt = str(entry.get("weight_element_dtype", "fp8_e4m3")).lower()
            if elt == "fp8_e5m2":
                return "MXFP8_E5M2"
            return "MXFP8_E4M3"
        if dt in ("float", "bfloat16") and bits in (16, 0):
            return "BF16"
        if dt == "fp8_e4m3" and bits == 8:
            group_size = int(entry.get("group_size", 0))
            if group_size == 128:
                return "FP8_SOURCE"
            if group_size == 32:
                return "MXFP8_E4M3"
            if group_size in (0, -1):
                return "FP8_E4M3"
            return "MXFP8_E4M3"
        if dt == "fp8_e5m2" and bits == 8:
            return "FP8_E5M2"
        if dt == "mx_fp" and bits == 6:
            elt = str(entry.get("weight_element_dtype", "fp6_e3m2")).lower()
            if elt == "fp6_e2m3":
                return "MXFP6_E2M3"
            return "MXFP6_E3M2"
        if dt == "fp6_e3m2" and bits == 6:
            return "MXFP6_E3M2"
        if dt == "fp6_e2m3" and bits == 6:
            return "MXFP6_E2M3"
        raise ValueError(f"unsupported scheme: {entry!r}")
    if isinstance(entry, str):
        value = entry.lower()
        if value.upper() in _GGUF_FORMAT_NAMES:
            return value.upper()
        if value in ("nvfp4", "fp4", "4"):
            return "NVFP4"
        if value in ("nvfp4_2of4", "nvfp4_2:4", "nvfp42of4"):
            return "NVFP4_2OF4"
        if value in ("mxfp3", "mxfp3_e2m0", "mx_fp3"):
            return "MXFP3_E2M0"
        if value in ("mxfp4", "mx_fp4"):
            return "MXFP4"
        if value in ("mxfp8", "mxfp8_e4m3"):
            return "MXFP8_E4M3"
        if value in ("fp8", "fp8_dynamic", "fp8_e4m3", "fp8_e4m3fn", "8"):
            return "FP8_E4M3"
        if value in ("mxfp8_e5m2", "mx_fp8_e5m2"):
            return "MXFP8_E5M2"
        if value in ("fp8_e5m2", "fp8_e5m2fn"):
            return "FP8_E5M2"
        if value in ("bf16", "bfloat16", "16"):
            return "BF16"
        raise ValueError(f"unsupported format string: {entry!r}")
    if isinstance(entry, int):
        if entry <= 4:
            return "NVFP4"
        if entry <= 8:
            return "FP8_E4M3"
        return "BF16"
    raise ValueError(f"unsupported scheme: {entry!r}")


def canonicalize_assignment(raw: Mapping) -> dict[str, str]:
    return {
        strip_weight(str(name)): canonicalize_format(entry)
        for name, entry in raw.items()
    }


def load_assignment(path: str | Path) -> dict[str, str]:
    path = Path(path)
    payload = json.loads(path.read_text())
    validate_layer_config_payload(payload, str(path))
    return canonicalize_assignment(payload)
