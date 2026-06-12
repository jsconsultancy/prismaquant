"""Pinning tests for vllm_patches/mxfp6 (Tier-1 W6A16 serving bridge).

The patch ships its own torch-only dequant (vLLM's mxfp6_utils needs
amd-quark, unimportable under torch 2.11), so producer and consumer math
live in two codebases by necessity. These tests load the patch module
straight from vllm_patches/ via importlib (no vllm import) and pin its
dequant bit-exactly to the exporter's stored-bytes contract — which is
itself pinned to amd-quark Pack_fp6 golden vectors in
test_prismaquant_export_native_compressed.py.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from prismaquant.export_native_compressed import (
    _mxfp6_dequantize_2d,
    quantize_dequantize_mxfp6,
)

_PATCH_FILE = (
    Path(__file__).resolve().parents[1] / "vllm_patches/mxfp6/mxfp6_dequant.py"
)

_VARIANT = {"MXFP6_E3M2": "fp6_e3m2", "MXFP6_E2M3": "fp6_e2m3"}


def _load_patch_module():
    spec = importlib.util.spec_from_file_location(
        "mxfp6_dequant_patch", _PATCH_FILE
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_patch_dequant_matches_exporter_dequant_bitexact():
    mod = _load_patch_module()
    torch.manual_seed(11)
    W = torch.randn(8, 128) * 2.0
    for fmt, variant in _VARIANT.items():
        wp, ws = quantize_dequantize_mxfp6(W, fmt)
        served = mod.dequant_mxfp6(wp, ws, variant, torch.float32)
        expected = _mxfp6_dequantize_2d(wp, ws, fmt)
        assert torch.equal(served, expected), fmt


def test_patch_bf16_cast_is_single_late_cast():
    # The serving scheme dequants in float32 and casts once to BF16; the
    # render contract measured BF16(float32_dequant), not BF16-stepwise.
    mod = _load_patch_module()
    torch.manual_seed(12)
    W = torch.randn(4, 64)
    for fmt, variant in _VARIANT.items():
        wp, ws = quantize_dequantize_mxfp6(W, fmt)
        served_bf16 = mod.dequant_mxfp6(wp, ws, variant, torch.bfloat16)
        expected = _mxfp6_dequantize_2d(wp, ws, fmt).to(torch.bfloat16)
        assert torch.equal(served_bf16, expected), fmt


def test_patch_dequant_fails_fast_on_bad_inputs():
    mod = _load_patch_module()
    torch.manual_seed(13)
    W = torch.randn(2, 64)
    wp, ws = quantize_dequantize_mxfp6(W, "MXFP6_E3M2")
    with pytest.raises(ValueError):
        mod.dequant_mxfp6(wp, ws.to(torch.float32), "fp6_e3m2", torch.float32)
    with pytest.raises(ValueError):
        mod.dequant_mxfp6(wp, ws[:, :1], "fp6_e3m2", torch.float32)
    with pytest.raises(ValueError):
        mod.dequant_mxfp6(wp, ws, "fp6_e4m1", torch.float32)
    with pytest.raises(ValueError):
        mod.unpack_fp6_codes(wp.to(torch.int32))


def test_patch_dequant_matches_exporter_for_packed_experts_3d():
    # MoE expert tensors are [E, M, N*3/4] + [E, M, N/32]; the patch dequant
    # must reproduce the exporter's per-expert bytes contract on the batched
    # layout exactly (last-dim group semantics, expert-independent scales).
    from prismaquant.export_native_compressed import (
        quantize_dequantize_mxfp6_packed,
    )
    mod = _load_patch_module()
    torch.manual_seed(21)
    E_, M, N = 3, 8, 96
    W = torch.randn(E_, M, N) * 1.5
    for fmt, variant in _VARIANT.items():
        wp, ws = quantize_dequantize_mxfp6_packed(W, fmt)
        assert tuple(wp.shape) == (E_, M, N * 3 // 4)
        assert tuple(ws.shape) == (E_, M, N // 32)
        served = mod.dequant_mxfp6(wp, ws, variant, torch.float32)
        # reference: dequant each expert through the 2D path
        per_expert = torch.stack([
            _mxfp6_dequantize_2d(wp[e], ws[e], fmt) for e in range(E_)
        ])
        assert torch.equal(served, per_expert), fmt
