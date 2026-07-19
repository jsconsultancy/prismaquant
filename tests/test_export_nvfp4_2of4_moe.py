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
    quantize_dequantize_nvfp4_packed,
)

PAIR_CHUNK = 8

# Signed NVFP4 e2m1 grid indexed by the 4-bit code (sign bit = 3), byte-identical
# to the serving scheme's dequant LUT.
_FP4_E2M1_SIGNED = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _is_power_of_two(x):
    """True iff every entry of `x` is a (positive) power of two, in fp64."""
    t = torch.as_tensor(x, dtype=torch.float64).abs().clamp_min(1e-300)
    log = torch.log2(t)
    return bool(torch.allclose(log, torch.round(log), atol=1e-6))


def _dequant_dense_packed(wp, ws, wg, group_size=16):
    """Dequantize the dense-packed NVFP4 triple to fp32, mirroring the serving
    scheme's dequant_dense_packed_nvfp4 (global stored as a DIVISOR = 1/global_real)."""
    E, M, half = wp.shape
    N = half * 2
    codes = _decode_packed(wp, N).long()                        # [E,M,N] signed codes
    lut = torch.tensor(_FP4_E2M1_SIGNED, dtype=torch.float32)
    vals = lut[codes]                                           # [E,M,N]
    scale = ws.float().reshape(E, M, N // group_size, 1)
    vals = (vals.reshape(E, M, N // group_size, group_size) * scale).reshape(E, M, N)
    global_real = (1.0 / wg.float()).reshape(E, 1, 1)
    return vals * global_real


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


# --------------------------------------------------------------------------
# power-of-2 weight_global_scale (consolidation Fix 2). The dense_packed 2:4
# serving scheme re-quantizes each expert slice AT LOAD; a non-power-of-2 global
# re-rounds every per-group ue4m3 block scale ~4% off the grid (root cause in
# TP2-VALIDATION-RESULTS.md / MOE-VALIDATION-RESULTS.md). The 2:4 packed export
# must therefore emit a power-of-2 global; the plain dense NVFP4 path must not
# change (it is served by the stock fused kernel with no load-time re-quant).
# --------------------------------------------------------------------------
def test_packed_2of4_global_scale_is_power_of_two():
    torch.manual_seed(12)
    E, M, N = 4, 64, 64
    packed = torch.randn(E, M, N) * 2.0
    flip = torch.tensor([[True], [False], [True], [False]])
    _, _, wg = quantize_dequantize_nvfp4_2of4_packed(
        packed, flip_mask=flip, n_sub=1, group_size=16)
    assert wg.shape == (E,)
    assert _is_power_of_two(wg), f"2:4 weight_global_scale not pow2: {wg.tolist()}"


def test_packed_2of4_pow2_global_roundtrip_exact():
    # On-grid synthetic layer: every element is an exact NVFP4 value (signed grid
    # * a power-of-2 per-group scale) with a code-6 amax per group, so a faithful
    # codec plus a power-of-2 global reproduce it BIT-EXACTLY through the
    # dense-packed export -> dequant round trip. A non-pow2 global would re-round
    # each block scale off the ue4m3 grid and break this.
    torch.manual_seed(11)
    E, M, N, gs = 2, 8, 32, 16
    G = N // gs
    grid_abs = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.])
    expo = torch.randint(-3, 3, (E, M, G))                  # per-group pow2 scale
    s = (2.0 ** expo.float()).unsqueeze(-1)                 # [E,M,G,1]
    code_abs = torch.randint(1, 8, (E, M, G, gs))           # values 0.5..6, nonzero
    code_abs[..., 0] = 7                                    # force a 6.0 amax/group
    sign = torch.randint(0, 2, (E, M, G, gs)) * 2 - 1
    w = (grid_abs[code_abs] * sign.float() * s).reshape(E, M, N)

    wp, ws, wg = quantize_dequantize_nvfp4_2of4_packed(
        w, flip_mask=None, group_size=gs)
    assert _is_power_of_two(wg), f"weight_global_scale not pow2: {wg.tolist()}"
    deq = _dequant_dense_packed(wp, ws, wg, group_size=gs)
    max_diff = (deq - w).abs().max().item()
    assert torch.allclose(deq, w, atol=1e-6, rtol=0.0), \
        f"pow2 dense-packed round-trip not exact: max abs diff {max_diff:.3e}"


def test_dense_nvfp4_packed_global_not_forced_pow2():
    # Scoping guard: the plain dense NVFP4 packed path (power_of_two_global
    # defaults False, fmt="NVFP4") must be UNCHANGED by Fix 2. On a layer whose
    # natural per-tensor global is provably non-pow2 (amax 18 -> scale 3 ->
    # 3/448), the default path keeps the natural global while the opt-in path
    # snaps it up to a power of two.
    E, M, N, gs = 1, 4, 16, 16
    w = torch.full((E, M, N), 1.5)
    w[..., 0] = 18.0                                        # amax 18 -> s_g_real 3.0
    _, _, wg_dense = quantize_dequantize_nvfp4_packed(
        w.clone(), group_size=gs, power_of_two_global=False)
    _, _, wg_pow2 = quantize_dequantize_nvfp4_packed(
        w.clone(), group_size=gs, power_of_two_global=True)
    assert not _is_power_of_two(wg_dense), \
        f"dense NVFP4 global unexpectedly pow2: {wg_dense.tolist()}"
    assert _is_power_of_two(wg_pow2), \
        f"2:4 opt-in global not pow2: {wg_pow2.tolist()}"
