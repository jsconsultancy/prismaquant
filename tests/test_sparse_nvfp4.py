"""CPU tests for the NVFP4 2:4-sparse export/render codec.

GPU-independent (torch CPU). The sparse serving kernel + on-disk weight
packing are validated separately on GB10 (docs/gb10-lowbit-sparse-
optimization.md). Written concurrently with the stock-27B @5.5 quant; pending
a DGX pytest run (torch absent on the authoring host).
"""
import pytest
import torch

from prismaquant.sparse_nvfp4 import (
    _nvfp4_rtn,
    nvfp4_2of4_qdq,
    pack_2of4_metadata,
    prune_2of4,
    unpack_2of4_metadata,
)
from prismaquant.format_registry import get_format


def test_prune_keeps_exactly_two_per_group():
    torch.manual_seed(0)
    w = torch.randn(8, 64)
    pruned, mask = prune_2of4(w)
    assert pruned.shape == w.shape and mask.shape == w.shape
    assert torch.all(mask.reshape(8, 16, 4).sum(-1) == 2)
    assert torch.all(pruned[~mask] == 0)
    assert torch.allclose(pruned[mask], w[mask])


def test_prune_keeps_top_magnitude():
    w = torch.tensor([[4.0, -3.0, 1.0, -2.0]])  # keep the |4| and |3|
    pruned, mask = prune_2of4(w)
    assert mask.tolist() == [[True, True, False, False]]
    assert pruned.tolist() == [[4.0, -3.0, 0.0, 0.0]]


def test_prune_requires_div4():
    with pytest.raises(ValueError):
        prune_2of4(torch.randn(2, 6))


def test_metadata_roundtrip():
    torch.manual_seed(1)
    _, mask = prune_2of4(torch.randn(5, 32))
    packed = pack_2of4_metadata(mask)
    assert torch.equal(unpack_2of4_metadata(packed, k=32), mask)


def test_qdq_preserves_zeros_and_shape():
    torch.manual_seed(2)
    w = torch.randn(16, 64)
    rec = nvfp4_2of4_qdq(w)
    assert rec.shape == w.shape and rec.dtype == w.dtype
    assert torch.isfinite(rec).all()
    assert torch.all((rec != 0).reshape(16, 16, 4).sum(-1) <= 2)
    _, mask = prune_2of4(w)
    assert torch.all(rec[~mask] == 0)


def test_sparse_error_not_better_than_dense():
    torch.manual_seed(3)
    w = torch.randn(32, 128)
    e_dense = (w - _nvfp4_rtn(w)).pow(2).mean()
    e_sparse = (w - nvfp4_2of4_qdq(w)).pow(2).mean()
    assert e_sparse >= e_dense * 0.99  # 50% pruning cannot lower error


def test_format_registered_and_budgeted():
    spec = get_format("NVFP4_2of4")
    # Servable: export_native_compressed.py emits the CUTLASS-compressed
    # artifacts and the W4A4-2of4 sparse GEMM bridge ships in the fork-derived
    # overlay image (vllm_patches/nvfp4_2of4), so the format is exportable.
    assert spec.exportable_to_vllm is True
    assert spec.min_capability_sm == 121
    # 4 weight * 0.5 kept + 1.0 meta + 8 scale / 16 group = 3.5 bpp
    assert abs(spec.effective_bits - 3.5) < 1e-6
    # dense NVFP4 stays 4.5 (sparsity defaults unchanged)
    assert abs(get_format("NVFP4").effective_bits - 4.5) < 1e-6
