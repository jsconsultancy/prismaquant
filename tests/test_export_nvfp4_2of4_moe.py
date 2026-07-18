"""CPU unit tests for the NVFP4 2:4-sparse packed-MoE export branch
(prismaquant.export_native_compressed).

Covers the pure-torch 2:4-pair prune (which must match nvfp4_2of4_ext.cu's PRUNE
rule so the serving re-prune is idempotent), the dense-packed 2:4 3D packer, the
`_quantize_3d_packed` NVFP4_2OF4 branch (per-(expert, sub-projection) masking +
dense-packed output), and the MoE scheme config. All CPU / no ext -- the
dense-pack path is pure torch, and the flip mask is self-describing so the serving
scheme (KVarN-g5) can detect it without a companion tensor.
"""
import torch

from prismaquant.export_native_compressed import (
    FORMAT_SCHEME,
    NVFP4_2OF4_MOE_SCHEME,
    _prune_2of4_pairs_last_dim,
    _quantize_3d_packed,
    quantize_dequantize_nvfp4_2of4_packed,
)

PAIR_CHUNK = 8


def _decode_packed(weight_packed, k):
    """uint8 [*, k/2] -> int codes [*, k] (low nibble even col)."""
    p = weight_packed.to(torch.int64)
    lo = p & 0xF
    hi = (p >> 4) & 0xF
    return torch.stack((lo, hi), dim=-1).reshape(*weight_packed.shape[:-1], k)


def _is_2of4_pair_masked(weight_packed, k):
    """Serving-side structural detector twin: every chunk-of-8 has >=2 zero pairs."""
    codes = _decode_packed(weight_packed, k)
    is_zero = (codes & 0x7) == 0
    lead = list(codes.shape[:-1])
    pair_zero = is_zero.reshape(*lead, k // PAIR_CHUNK, 4, 2).all(dim=-1)
    return bool((pair_zero.sum(dim=-1) >= 2).all().item())


# --------------------------------------------------------------------------
# 2:4-pair prune
# --------------------------------------------------------------------------
def test_prune_zeros_two_pairs_per_chunk():
    torch.manual_seed(0)
    w = torch.randn(8, 64)
    m = _prune_2of4_pairs_last_dim(w)
    chunks = m.reshape(8, 64 // 8, 4, 2)
    pair_zero = (chunks == 0).all(dim=-1)          # [8, 8, 4]
    # exactly 2 pruned pairs per chunk (survivors are nonzero random -> the only
    # zero pairs are the pruned ones).
    assert torch.all(pair_zero.sum(dim=-1) == 2)


def test_prune_keeps_largest_pairs():
    # one chunk of 8: pairs by magnitude sum = (0.1+0.1),(5+5),(0.2+0.2),(9+9)
    w = torch.tensor([[0.1, 0.1, 5.0, 5.0, 0.2, 0.2, 9.0, 9.0]])
    m = _prune_2of4_pairs_last_dim(w)
    # keep pairs 1 and 3 (the two largest), zero pairs 0 and 2.
    assert m.tolist() == [[0.0, 0.0, 5.0, 5.0, 0.0, 0.0, 9.0, 9.0]]


def test_prune_idempotent():
    torch.manual_seed(2)
    w = torch.randn(4, 32)
    once = _prune_2of4_pairs_last_dim(w)
    twice = _prune_2of4_pairs_last_dim(once)
    assert torch.equal(once, twice)


def test_prune_requires_multiple_of_8():
    try:
        _prune_2of4_pairs_last_dim(torch.randn(2, 12))
    except ValueError:
        return
    raise AssertionError("expected ValueError for K % 8 != 0")


# --------------------------------------------------------------------------
# dense-packed 2:4 3D packer
# --------------------------------------------------------------------------
def test_packed_2of4_shapes_match_dense():
    E, M, N = 3, 64, 64          # N % 16 == 0
    packed = torch.randn(E, M, N)
    wp, ws, wg = quantize_dequantize_nvfp4_2of4_packed(packed, group_size=16)
    assert wp.shape == (E, M, N // 2)
    assert ws.shape == (E, M, N // 16)
    assert wg.shape == (E,)


def test_packed_2of4_masks_only_flipped_experts():
    torch.manual_seed(3)
    E, M, N = 3, 64, 64
    packed = torch.randn(E, M, N) * 2.0
    flip = torch.tensor([[True], [False], [True]])   # experts 0,2 masked
    wp, ws, wg = quantize_dequantize_nvfp4_2of4_packed(
        packed, flip_mask=flip, n_sub=1, group_size=16)
    assert _is_2of4_pair_masked(wp[0], N)
    assert not _is_2of4_pair_masked(wp[1], N)
    assert _is_2of4_pair_masked(wp[2], N)


def test_packed_2of4_gate_up_subblocks():
    # gate_up: M = 2*I, n_sub = 2 (col0 gate rows [0:I], col1 up rows [I:2I]).
    torch.manual_seed(4)
    E, I, N = 2, 32, 64
    packed = torch.randn(E, 2 * I, N) * 2.0
    # expert 0: gate flipped only; expert 1: up flipped only.
    flip = torch.tensor([[True, False], [False, True]])
    wp, _, _ = quantize_dequantize_nvfp4_2of4_packed(
        packed, flip_mask=flip, n_sub=2, group_size=16)
    assert _is_2of4_pair_masked(wp[0, 0:I], N)          # gate of e0 masked
    assert not _is_2of4_pair_masked(wp[0, I:2 * I], N)  # up of e0 dense
    assert not _is_2of4_pair_masked(wp[1, 0:I], N)      # gate of e1 dense
    assert _is_2of4_pair_masked(wp[1, I:2 * I], N)      # up of e1 masked


def test_packed_2of4_none_mask_is_dense():
    torch.manual_seed(5)
    packed = torch.randn(2, 32, 64) * 2.0
    wp, _, _ = quantize_dequantize_nvfp4_2of4_packed(packed, flip_mask=None)
    assert not _is_2of4_pair_masked(wp[0], 64)
    assert not _is_2of4_pair_masked(wp[1], 64)


def test_packed_2of4_bad_mask_shape():
    packed = torch.randn(2, 32, 64)
    try:
        quantize_dequantize_nvfp4_2of4_packed(
            packed, flip_mask=torch.tensor([[True]]), n_sub=1)   # wrong E
    except ValueError:
        return
    raise AssertionError("expected ValueError for bad flip_mask shape")


# --------------------------------------------------------------------------
# _quantize_3d_packed NVFP4_2OF4 branch
# --------------------------------------------------------------------------
def test_quantize_3d_packed_nvfp4_2of4_branch():
    torch.manual_seed(6)
    E, M, N = 4, 64, 64
    packed = torch.randn(E, M, N) * 2.0
    flip = torch.tensor([[True], [False], [False], [True]])
    out = _quantize_3d_packed(packed, "NVFP4_2OF4", moe_2of4_flip=(flip, 1))
    assert set(out) == {"weight_packed", "weight_scale", "weight_global_scale"}
    wp = out["weight_packed"]
    assert wp.shape == (E, M, N // 2)
    assert _is_2of4_pair_masked(wp[0], N)
    assert _is_2of4_pair_masked(wp[3], N)
    assert not _is_2of4_pair_masked(wp[1], N)


def test_quantize_3d_packed_nvfp4_2of4_no_flip_is_dense():
    torch.manual_seed(7)
    packed = torch.randn(2, 64, 64) * 2.0
    out = _quantize_3d_packed(packed, "NVFP4_2OF4")   # moe_2of4_flip=None
    assert not _is_2of4_pair_masked(out["weight_packed"][0], 64)


def test_quantize_3d_packed_dense_nvfp4_unchanged():
    # the existing NVFP4 branch still returns the dense packed triple.
    packed = torch.randn(2, 32, 64)
    out = _quantize_3d_packed(packed, "NVFP4")
    assert set(out) == {"weight_packed", "weight_scale", "weight_global_scale"}
    assert out["weight_packed"].shape == (2, 32, 32)


# --------------------------------------------------------------------------
# MoE scheme config
# --------------------------------------------------------------------------
def test_moe_scheme_config_and_registration():
    assert NVFP4_2OF4_MOE_SCHEME["format"] == "nvfp4-2of4-sparse-moe"
    assert NVFP4_2OF4_MOE_SCHEME["weights"]["num_bits"] == 4
    assert NVFP4_2OF4_MOE_SCHEME["sparse_projections"] == "down"
    assert FORMAT_SCHEME["NVFP4_2OF4_MOE"] is NVFP4_2OF4_MOE_SCHEME
    # the dense-Linear 2:4 scheme string is distinct (routes to the Linear path).
    assert FORMAT_SCHEME["NVFP4_2OF4"]["format"] == "nvfp4-2of4-sparse"
