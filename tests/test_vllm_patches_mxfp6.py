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


def _pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """quark Pack_fp6: 4 fp6 codes -> 3 little-endian bytes (test packer)."""
    assert codes.shape[-1] % 4 == 0
    quads = codes.reshape(*codes.shape[:-1], -1, 4).to(torch.int32)
    v0, v1, v2, v3 = quads[..., 0], quads[..., 1], quads[..., 2], quads[..., 3]
    b0 = v0 | ((v1 & 0x03) << 6)
    b1 = (v1 >> 2) | ((v2 & 0x0F) << 4)
    b2 = (v2 >> 4) | (v3 << 2)
    packed = torch.stack((b0, b1, b2), dim=-1)
    return packed.reshape(*codes.shape[:-1], codes.shape[-1] // 4 * 3).to(
        torch.uint8
    )


def test_bytegather_dequant_matches_reference_bitexact():
    # The Tier-2 Triton kernel decodes B via a per-element byte gather with
    # a fused-exponent power-of-two scaling; dequant_mxfp6_bytegather is its
    # pure-torch twin. Pin it bit-exactly to the chunked reference dequant
    # on exporter-produced bytes, in fp32 and through the bf16 serve cast.
    mod = _load_patch_module()
    torch.manual_seed(31)
    W = torch.randn(8, 160) * 2.0
    for fmt, variant in _VARIANT.items():
        wp, ws = quantize_dequantize_mxfp6(W, fmt)
        for dtype in (torch.float32, torch.bfloat16):
            gathered = mod.dequant_mxfp6_bytegather(wp, ws, variant, dtype)
            reference = mod.dequant_mxfp6(wp, ws, variant, dtype)
            assert torch.equal(gathered, reference), (fmt, dtype)


def test_bytegather_dequant_matches_reference_3d_experts():
    from prismaquant.export_native_compressed import (
        quantize_dequantize_mxfp6_packed,
    )
    mod = _load_patch_module()
    torch.manual_seed(32)
    W = torch.randn(3, 8, 96) * 1.5
    for fmt, variant in _VARIANT.items():
        wp, ws = quantize_dequantize_mxfp6_packed(W, fmt)
        gathered = mod.dequant_mxfp6_bytegather(wp, ws, variant, torch.float32)
        reference = mod.dequant_mxfp6(wp, ws, variant, torch.float32)
        assert torch.equal(gathered, reference), fmt


def test_repack_to_codes_preserves_fp6_codes():
    # codes8 fast-load: one uint8 per code (low 6 bits = the fp6 code). Pin
    # it bit-exactly to unpack_fp6_codes (the value contract the kernel
    # decodes) on exporter bytes and on the adversarial full-code sweep.
    mod = _load_patch_module()
    torch.manual_seed(34)
    W = torch.randn(8, 192) * 2.0
    for fmt in _VARIANT:
        wp, _ = quantize_dequantize_mxfp6(W, fmt)
        codes = mod.repack_fp6_to_codes(wp)
        assert codes.dtype == torch.uint8
        assert tuple(codes.shape) == (8, 192)  # K, not K*3/4
        assert int(codes.max()) < 64
        assert torch.equal(codes.to(torch.int32), mod.unpack_fp6_codes(wp))

    k = torch.arange(256)
    sweep = ((k + torch.div(k, 4, rounding_mode="floor")) % 64).unsqueeze(0)
    wp = _pack_codes(sweep)
    assert torch.equal(
        mod.repack_fp6_to_codes(wp).to(torch.int32), sweep.to(torch.int32)
    )


def test_dense_scheme_source_pins_tier2_path():
    # Dense Linear Tier-2 (for dense models e.g. Qwen3.6-27B): env-gated,
    # codes8 default, Triton GEMM, Tier-1 dequant fallback intact.
    src = (_PATCH_FILE.parent / "compressed_tensors_w6a16_mxfp6.py").read_text(
        encoding="utf-8"
    )
    assert 'os.environ.get("PRISMAQUANT_MXFP6_TIER2", "0") == "1"' in src
    assert "mxfp6_linear_triton" in src
    assert "fused_mxfp6_linear" in src
    assert "repack_fp6_to_codes" in src
    # Tier-1 fallback preserved
    assert "dequant_mxfp6(" in src
    assert "F.linear(x, layer.weight, bias)" in src


def test_dense_linear_kernel_module_is_self_contained():
    # mxfp6_linear_triton imports only the shared dequant constants + triton;
    # no MoE coupling (dense models have no FusedMoE).
    src = (_PATCH_FILE.parent / "mxfp6_linear_triton.py").read_text(
        encoding="utf-8"
    )
    assert "fused_moe" not in src
    assert "def fused_mxfp6_linear" in src
    assert "CODES8" in src
    compile(src, "mxfp6_linear_triton.py", "exec")


def test_moe_method_source_pins_codes8_default_and_knob():
    src = (_PATCH_FILE.parent / "compressed_tensors_moe_w6a16_mxfp6.py").read_text(
        encoding="utf-8"
    )
    # codes8 is the default Tier-2 layout; the compact gather is opt-in.
    assert '_TIER2_COMPACT_ENV = "PRISMAQUANT_MXFP6_TIER2_COMPACT"' in src
    assert 'os.environ.get(_TIER2_COMPACT_ENV, "0") != "1"' in src
    assert "repack_fp6_to_codes" in src
    # codes8 and Tier-3 are non-overlapping modes (no double residency).
    assert "not self.tier3 and _tier2_codes8()" in src


def test_bytegather_covers_full_code_and_scale_space():
    # Adversarial coverage beyond exporter-realistic bytes: every fp6 code
    # at every sub-position within the 3-byte triple (codes[k] = (k + k//4)
    # mod 64 hits all (code, k%4) pairs over K=256 since 5 is invertible
    # mod 64), across the full practical E8M0 range including the
    # all-subnormal byte 0. sb=255 (inf) is excluded: 0 * inf = NaN makes
    # equality vacuous there and OCP reserves it.
    mod = _load_patch_module()
    k = torch.arange(256)
    codes = ((k + torch.div(k, 4, rounding_mode="floor")) % 64).unsqueeze(0)
    wp = _pack_codes(codes)
    assert torch.equal(mod.unpack_fp6_codes(wp), codes.to(torch.int32))
    for scale_byte in (0, 1, 64, 127, 200, 254):
        ws = torch.full((1, 256 // 32), scale_byte, dtype=torch.uint8)
        for variant in _VARIANT.values():
            gathered = mod.dequant_mxfp6_bytegather(
                wp, ws, variant, torch.float32
            )
            reference = mod.dequant_mxfp6(wp, ws, variant, torch.float32)
            assert torch.equal(gathered, reference), (variant, scale_byte)


def test_bytegather_validates_inputs():
    mod = _load_patch_module()
    torch.manual_seed(33)
    W = torch.randn(2, 64)
    wp, ws = quantize_dequantize_mxfp6(W, "MXFP6_E3M2")
    with pytest.raises(ValueError):
        mod.dequant_mxfp6_bytegather(
            wp.to(torch.int32), ws, "fp6_e3m2", torch.float32
        )
    with pytest.raises(ValueError):
        mod.dequant_mxfp6_bytegather(
            wp, ws.to(torch.float32), "fp6_e3m2", torch.float32
        )
    with pytest.raises(ValueError):
        mod.dequant_mxfp6_bytegather(wp, ws[:, :1], "fp6_e3m2", torch.float32)
    with pytest.raises(ValueError):
        mod.dequant_mxfp6_bytegather(wp, ws, "fp6_e4m1", torch.float32)


def test_installer_copy_specs_pin_tier2_overlay_files():
    # The Tier-2 kernel module must ship with the overlay: pin install.py's
    # COPY_SPECS and that every listed file exists and parses. install.py
    # only imports stdlib at module level, so this runs without vllm.
    import importlib.util

    patch_dir = _PATCH_FILE.parent
    spec = importlib.util.spec_from_file_location(
        "mxfp6_install", patch_dir / "install.py"
    )
    install = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(install)

    names = {fname for fname, _ in install.COPY_SPECS}
    assert names == {
        "mxfp6_dequant.py",
        "compressed_tensors_w6a16_mxfp6.py",
        "mxfp6_fused_moe_triton.py",
        "mxfp6_linear_triton.py",
        "mxfp6_tier3_moe.py",
        "compressed_tensors_moe_w6a16_mxfp6.py",
    }
    assert {dest for _, dest in install.COPY_SPECS} == {"schemes", "moe"}
    for fname, _ in install.COPY_SPECS:
        path = patch_dir / fname
        assert path.is_file(), fname
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_moe_method_source_pins_tier2_env_gate():
    # Wiring guard (full behavior is exercised in the derived image): the
    # MoE method must gate Tier-2 on PRISMAQUANT_MXFP6_TIER2 and route
    # apply() to the Triton kernel module, keeping Tier-1 as the fallback.
    src = (_PATCH_FILE.parent / "compressed_tensors_moe_w6a16_mxfp6.py").read_text(
        encoding="utf-8"
    )
    assert 'os.environ.get(_TIER2_ENV, "0") == "1"' in src
    assert '_TIER2_ENV = "PRISMAQUANT_MXFP6_TIER2"' in src
    assert "mxfp6_fused_moe_triton" in src
    assert "fused_experts_mxfp6" in src
    # Tier-1 fallback intact: load-time dequant + parent kernel setup.
    assert "dequant_mxfp6(" in src
    assert "super().process_weights_after_loading(layer)" in src


def _load_tier3_module():
    spec = importlib.util.spec_from_file_location(
        "mxfp6_tier3_moe_patch",
        _PATCH_FILE.parent / "mxfp6_tier3_moe.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tier3_swizzle_sf_matches_index_formula():
    # CUTLASS Sm1xx SF layout (SfKMajorAtom tiled Step<_2,_1>): within a
    # 128-row x 4-col tile, element (r, k) sits at (r%32)*16 + ((r//32)%4)*4
    # + (k%4); K-tiles are fastest (stride 512), row-tiles outermost.
    mod = _load_tier3_module()
    for R, cols in ((256, 8), (130, 5), (128, 4)):
        sf = (torch.arange(R * cols, dtype=torch.int32) % 251).to(
            torch.uint8
        ).reshape(R, cols)
        out = mod.swizzle_sf_128x4(sf)
        nk = (cols + 3) // 4
        for r in range(R):
            for k in range(cols):
                idx = (
                    (r // 128) * nk * 512
                    + (k // 4) * 512
                    + (r % 32) * 16
                    + ((r // 32) % 4) * 4
                    + (k % 4)
                )
                assert out[idx] == sf[r, k], (R, cols, r, k)
        # padding stays zero
        assert out.numel() == ((R + 127) // 128) * 128 * nk * 4


def test_tier3_routing_pins_padded_expert_blocks():
    mod = _load_tier3_module()
    torch.manual_seed(41)
    M, top_k, E = 37, 4, 16
    topk_ids = torch.stack(
        [torch.randperm(E)[:top_k] for _ in range(M)]
    ).to(torch.int32)
    perm, dest_sorted, dest_row, offsets, m_pad_max = mod.tier3_routing(
        topk_ids, E
    )
    flat = topk_ids.reshape(-1).to(torch.int64)
    counts = torch.bincount(flat, minlength=E)
    # offsets: cumulative 128-padded counts
    padded = ((counts + 127) // 128) * 128
    assert torch.equal(offsets[1:] - offsets[:-1], padded)
    assert int(offsets[-1]) <= m_pad_max
    assert m_pad_max % mod.ROW_ALIGN == 0
    # each pair lands inside its expert's block, in token order
    for i in range(flat.numel()):
        e = int(flat[perm[i]])
        assert int(offsets[e]) <= int(dest_sorted[i]) < int(
            offsets[e] + counts[e]
        )
    # pair-order map is the inverse scatter of the sorted map
    assert torch.equal(dest_row[perm], dest_sorted)
    # rows are unique (no collisions)
    assert dest_row.unique().numel() == flat.numel()


def test_tier3_module_is_torch_only_at_import():
    src = (_PATCH_FILE.parent / "mxfp6_tier3_moe.py").read_text(
        encoding="utf-8"
    )
    head = src.split("def fused_experts_mxfp6_tier3", 1)[0]
    assert "import vllm" not in head
    assert "import prismaquant_mxfp6_tier3" not in head
    assert "from vllm" not in head


def test_moe_method_source_pins_tier3_env_gate():
    src = (_PATCH_FILE.parent / "compressed_tensors_moe_w6a16_mxfp6.py").read_text(
        encoding="utf-8"
    )
    assert '_TIER3_ENV = "PRISMAQUANT_MXFP6_TIER3"' in src
    assert "fused_experts_mxfp6_tier3" in src
    assert "tier3_min_tokens" in src
    # Tier-3 must imply the Tier-2 fallback machinery
    assert "_tier2_enabled() or self.tier3" in src
    # and fail fast without the extension or on non-e2m3 variants
    assert "prismaquant_mxfp6_tier3" in src
    assert 'variant != "fp6_e2m3"' in src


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
