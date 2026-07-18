"""Unit tests for the NVFP4 2:4 consensus pin-set logic (prismaquant.pin_2of4).

Pure CPU / torch-free: exercises the ranking, intersection/subtraction
semantics, geometry preflight, byte budgeting, explicit-list mode, the
never-pin-reference-protected invariant, and deterministic ordering with small
synthetic fixtures. The layer_config patch round-trips through the real
canonicalize_format so a malformed flip can never reach export.
"""
import pytest

from prismaquant.layer_config import canonicalize_format
from prismaquant.pin_2of4 import (
    DENSE_NVFP4_BPP,
    NVFP4_2OF4_BPP,
    LayerInfo,
    build_flip_report,
    build_inventory,
    build_layer_config_patch,
    format_weight_bits,
    geometry_ok,
    human_summary,
    is_dense_4bit,
    is_profile_legal,
    is_reference_protected,
    parse_pin_spec,
    resolve_mean_sq_weights,
    select_pin_set,
    sensitivity_score,
)


def _layer(name, k, n, h, msw, dense="NVFP4", ref=None, n_params=None):
    return LayerInfo(
        name=name,
        in_features=k,
        out_features=n,
        n_params=n_params if n_params is not None else k * n,
        h_trace=h,
        mean_sq_weight=msw,
        dense_format=dense,
        reference_format=ref,
    )


# geometry-clean shape helpers: K % 32 == 0, N % 128 == 0
_K = 64
_N = 128


# --------------------------------------------------------------------------
# scoring / ranking
# --------------------------------------------------------------------------
def test_sensitivity_score_is_htrace_times_msw():
    assert sensitivity_score(3.0, 4.0) == pytest.approx(12.0)


def test_ranking_uses_product_not_raw_htrace():
    # A has the LARGER raw h_trace but the SMALLER h_trace*msw product, so a
    # product-based ranking pins A while a raw-h_trace ranking would pin B.
    a = _layer("model.layers.0.mlp.down_proj", _K, _N, h=10.0, msw=0.1)  # score 1.0
    b = _layer("model.layers.1.mlp.down_proj", _K, _N, h=1.0, msw=100.0)  # score 100
    res = select_pin_set([a, b], parse_pin_spec("auto:50"))
    assert res.pinned == ["model.layers.0.mlp.down_proj"]
    recs = {r["name"]: r for r in res.layers}
    assert recs[a.name]["sensitivity_score"] == pytest.approx(1.0)
    assert recs[b.name]["sensitivity_score"] == pytest.approx(100.0)


# --------------------------------------------------------------------------
# intersection semantics: profile-legal families
# --------------------------------------------------------------------------
def test_profile_legality():
    assert is_profile_legal("model.layers.0.mlp.down_proj")
    assert is_profile_legal("model.layers.0.self_attn.o_proj")
    assert is_profile_legal("model.layers.0.self_attn.out_proj")
    # fused / packed / head / embed are never legal
    assert not is_profile_legal("model.layers.0.self_attn.qkv_proj")
    assert not is_profile_legal("model.layers.0.mlp.gate_up_proj")
    assert not is_profile_legal("model.layers.0.mlp.experts.down_proj")
    assert not is_profile_legal("lm_head")
    assert not is_profile_legal("model.embed_tokens")
    # a non-family standalone Linear (gate_proj, up_proj, k_proj) is excluded
    assert not is_profile_legal("model.layers.0.mlp.gate_proj")


def test_fused_and_expert_never_pinned():
    legal = _layer("model.layers.0.mlp.down_proj", _K, _N, 1.0, 1.0)
    fused = _layer("model.layers.0.mlp.gate_up_proj", _K, _N, 0.0001, 0.0001)
    expert = _layer("model.layers.0.mlp.experts.down_proj", _K, _N, 0.0, 0.0001)
    res = select_pin_set([legal, fused, expert], parse_pin_spec("auto:100"))
    assert res.pinned == ["model.layers.0.mlp.down_proj"]
    recs = {r["name"]: r for r in res.layers}
    assert recs[fused.name]["reason"] == "not_profile_legal"
    assert recs[expert.name]["reason"] == "not_profile_legal"


# --------------------------------------------------------------------------
# intersection semantics: 4-bit in the validated dense allocation
# --------------------------------------------------------------------------
def test_only_dense_4bit_layers_are_eligible():
    nv = _layer("model.layers.0.mlp.down_proj", _K, _N, 1.0, 1.0, dense="NVFP4")
    fp8 = _layer("model.layers.1.mlp.down_proj", _K, _N, 0.0, 0.0001, dense="FP8_E4M3")
    bf16 = _layer("model.layers.2.self_attn.o_proj", _K, _N, 0.0, 0.0001, dense="BF16")
    res = select_pin_set([nv, fp8, bf16], parse_pin_spec("auto:100"))
    assert res.pinned == ["model.layers.0.mlp.down_proj"]
    recs = {r["name"]: r for r in res.layers}
    assert recs[fp8.name]["reason"].startswith("dense_format_not_4bit")
    assert recs[bf16.name]["reason"].startswith("dense_format_not_4bit")


# --------------------------------------------------------------------------
# subtraction semantics: never pin what the reference protected
# --------------------------------------------------------------------------
def test_never_pin_reference_protected_auto():
    # The reference-protected layer has the LOWEST score (would be pinned first)
    # but the reference kept it at FP8, so it must never be pinned.
    protected = _layer(
        "model.layers.0.self_attn.o_proj", _K, _N, h=0.001, msw=0.001, ref="FP8_E4M3"
    )
    free = _layer("model.layers.1.self_attn.o_proj", _K, _N, h=1.0, msw=1.0, ref="NVFP4")
    res = select_pin_set([protected, free], parse_pin_spec("auto:100"))
    assert protected.name not in res.pinned
    assert free.name in res.pinned
    rec = {r["name"]: r for r in res.layers}[protected.name]
    assert rec["reference_protected"] is True
    assert rec["reason"].startswith("reference_protected")


def test_never_pin_reference_protected_explicit():
    protected = _layer(
        "model.layers.0.self_attn.o_proj", _K, _N, 0.001, 0.001, ref="BF16"
    )
    free = _layer("model.layers.1.self_attn.o_proj", _K, _N, 1.0, 1.0)
    spec = parse_pin_spec(
        "model.layers.0.self_attn.o_proj,model.layers.1.self_attn.o_proj"
    )
    res = select_pin_set([protected, free], spec)
    assert res.pinned == ["model.layers.1.self_attn.o_proj"]
    rec = {r["name"]: r for r in res.layers}[protected.name]
    assert "reference_protected" in rec["reason"]


def test_reference_protected_classification():
    assert is_reference_protected("FP8_E4M3")
    assert is_reference_protected("BF16")
    assert is_reference_protected("MXFP8_E4M3")
    assert not is_reference_protected("NVFP4")
    assert not is_reference_protected("MXFP3_E2M0")
    assert not is_reference_protected(None)


# --------------------------------------------------------------------------
# geometry preflight
# --------------------------------------------------------------------------
def test_geometry_ok_helper():
    assert geometry_ok(64, 128)[0] is True
    assert geometry_ok(100, 128)[0] is False   # K % 32 != 0
    assert geometry_ok(64, 200)[0] is False     # N % 128 != 0
    assert geometry_ok(0, 128)[0] is False       # degenerate


def test_geometry_rejection_in_selection():
    good = _layer("model.layers.0.mlp.down_proj", 64, 128, 1.0, 1.0)
    bad_k = _layer("model.layers.1.mlp.down_proj", 100, 128, 0.0, 0.0001)  # K%32
    bad_n = _layer("model.layers.2.mlp.down_proj", 64, 200, 0.0, 0.0001)   # N%128
    res = select_pin_set([good, bad_k, bad_n], parse_pin_spec("auto:100"))
    assert res.pinned == ["model.layers.0.mlp.down_proj"]
    recs = {r["name"]: r for r in res.layers}
    assert recs[bad_k.name]["geometry_ok"] is False
    assert recs[bad_k.name]["reason"].startswith("geometry_fail")
    assert recs[bad_n.name]["geometry_ok"] is False
    assert res.summary["geometry_failed"] == 2


# --------------------------------------------------------------------------
# auto byte budgeting
# --------------------------------------------------------------------------
def test_auto_byte_budget_selects_by_cumulative_bytes():
    # Four equal-size eligible layers, distinct ascending scores. dense bytes
    # each = 8192 * 4.5 / 8 = 4608. 25% budget fits exactly one, 50% two.
    layers = [
        _layer(f"model.layers.{i}.mlp.down_proj", 64, 128, h=float(i + 1),
               msw=1.0, n_params=8192)
        for i in range(4)
    ]
    res25 = select_pin_set(layers, parse_pin_spec("auto:25"))
    assert res25.pinned == ["model.layers.0.mlp.down_proj"]
    assert res25.summary["budget_bytes"] == pytest.approx(4608.0)

    res50 = select_pin_set(layers, parse_pin_spec("auto:50"))
    assert res50.pinned == [
        "model.layers.0.mlp.down_proj",
        "model.layers.1.mlp.down_proj",
    ]
    assert res50.summary["pinned_dense_bytes"] == pytest.approx(9216.0)
    # bytes saved = n_params * (4.5-3.5)/8 = 8192/8 = 1024 per layer
    assert res50.summary["total_bytes_saved"] == pytest.approx(2048.0)


def test_auto_zero_pct_pins_nothing():
    layers = [_layer("model.layers.0.mlp.down_proj", 64, 128, 1.0, 1.0)]
    res = select_pin_set(layers, parse_pin_spec("auto:0"))
    assert res.pinned == []


# --------------------------------------------------------------------------
# explicit-list mode
# --------------------------------------------------------------------------
def test_explicit_list_pins_exactly_named_eligible():
    a = _layer("model.layers.0.mlp.down_proj", _K, _N, 5.0, 1.0)
    b = _layer("model.layers.1.mlp.down_proj", _K, _N, 1.0, 1.0)
    c = _layer("model.layers.2.mlp.down_proj", _K, _N, 1.0, 1.0)
    spec = parse_pin_spec("model.layers.0.mlp.down_proj,model.layers.2.mlp.down_proj")
    res = select_pin_set([a, b, c], spec)
    assert set(res.pinned) == {
        "model.layers.0.mlp.down_proj",
        "model.layers.2.mlp.down_proj",
    }
    assert b.name not in res.pinned


def test_explicit_unknown_name_recorded():
    a = _layer("model.layers.0.mlp.down_proj", _K, _N, 1.0, 1.0)
    spec = parse_pin_spec("model.layers.0.mlp.down_proj,does.not.exist")
    res = select_pin_set([a], spec)
    assert res.pinned == ["model.layers.0.mlp.down_proj"]
    rec = {r["name"]: r for r in res.layers}["does.not.exist"]
    assert rec["reason"] == "explicit_name_not_in_inventory"


# --------------------------------------------------------------------------
# determinism
# --------------------------------------------------------------------------
def test_deterministic_ordering_independent_of_input_order():
    base = [
        _layer("model.layers.2.mlp.down_proj", 64, 128, 3.0, 1.0, n_params=8192),
        _layer("model.layers.0.mlp.down_proj", 64, 128, 1.0, 1.0, n_params=8192),
        _layer("model.layers.1.mlp.down_proj", 64, 128, 2.0, 1.0, n_params=8192),
    ]
    spec = parse_pin_spec("auto:80")
    forward = select_pin_set(base, spec).pinned
    reverse = select_pin_set(list(reversed(base)), spec).pinned
    assert forward == reverse
    # ascending sensitivity order
    assert forward == [
        "model.layers.0.mlp.down_proj",
        "model.layers.1.mlp.down_proj",
    ]


def test_tie_break_by_name():
    # identical scores -> tie broken by name (ascending)
    layers = [
        _layer("model.layers.9.mlp.down_proj", 64, 128, 1.0, 1.0, n_params=8192),
        _layer("model.layers.1.mlp.down_proj", 64, 128, 1.0, 1.0, n_params=8192),
    ]
    res = select_pin_set(layers, parse_pin_spec("auto:50"))
    assert res.pinned == ["model.layers.1.mlp.down_proj"]


# --------------------------------------------------------------------------
# spec parsing
# --------------------------------------------------------------------------
def test_parse_pin_spec_forms():
    assert parse_pin_spec("auto").mode == "auto"
    assert parse_pin_spec("auto").pct == 15.0
    s = parse_pin_spec("auto:30")
    assert (s.mode, s.pct) == ("auto", 30.0)
    e = parse_pin_spec("a.down_proj, b.o_proj")
    assert e.mode == "explicit"
    assert e.names == ("a.down_proj", "b.o_proj")
    # .weight suffix is stripped in explicit names
    assert parse_pin_spec("x.down_proj.weight").names == ("x.down_proj",)


def test_parse_pin_spec_errors():
    with pytest.raises(ValueError):
        parse_pin_spec("auto:not_a_number")
    with pytest.raises(ValueError):
        parse_pin_spec("auto:150")


# --------------------------------------------------------------------------
# format helpers
# --------------------------------------------------------------------------
def test_format_weight_bits_and_dense_4bit():
    assert format_weight_bits("NVFP4") == 4
    assert format_weight_bits("FP8_E4M3") == 8
    assert format_weight_bits("BF16") == 16
    assert format_weight_bits("MXFP3_E2M0") == 3
    assert is_dense_4bit("NVFP4")
    assert is_dense_4bit("NVFP4A16")
    assert not is_dense_4bit("NVFP4_2OF4")   # already sparse, not a dense flip
    assert not is_dense_4bit("FP8_E4M3")


# --------------------------------------------------------------------------
# layer_config patch emission
# --------------------------------------------------------------------------
def test_patch_dict_entry_preserves_fields_and_canonicalizes():
    dense = {
        "model.layers.0.mlp.down_proj": {
            "data_type": "nv_fp", "bits": 4, "group_size": 16,
            "act_bits": 4, "sym": True,
        }
    }
    patch = build_layer_config_patch(dense, ["model.layers.0.mlp.down_proj"])
    entry = patch["model.layers.0.mlp.down_proj"]
    assert entry["sparse_2of4"] is True
    assert entry["act_bits"] == 4          # preserved
    assert entry["group_size"] == 16
    assert canonicalize_format(entry) == "NVFP4_2OF4"


def test_patch_string_entry_falls_back_to_full_config():
    dense = {"model.layers.0.self_attn.o_proj": "NVFP4"}
    patch = build_layer_config_patch(dense, ["model.layers.0.self_attn.o_proj"])
    entry = patch["model.layers.0.self_attn.o_proj"]
    assert entry["data_type"] == "nv_fp"
    assert entry["sparse_2of4"] is True
    assert canonicalize_format(entry) == "NVFP4_2OF4"


def test_patch_only_covers_pinned_layers():
    dense = {
        "a.down_proj": {"data_type": "nv_fp", "bits": 4},
        "b.down_proj": {"data_type": "nv_fp", "bits": 4},
    }
    patch = build_layer_config_patch(dense, ["a.down_proj"])
    assert set(patch) == {"a.down_proj"}


# --------------------------------------------------------------------------
# flip report + summary
# --------------------------------------------------------------------------
def test_flip_report_and_summary_shapes():
    layers = [
        _layer("model.layers.0.mlp.down_proj", 64, 128, 1.0, 1.0, n_params=8192),
        _layer("model.layers.1.mlp.down_proj", 64, 128, 2.0, 1.0, n_params=8192,
               ref="FP8_E4M3"),
    ]
    res = select_pin_set(layers, parse_pin_spec("auto:100"))
    report = build_flip_report(res)
    assert report["schema"] == "prismaquant.pin_2of4.flip_report.v1"
    rec = {r["name"]: r for r in report["layers"]}["model.layers.0.mlp.down_proj"]
    assert rec["shape"] == [128, 64]                 # [out, in]
    assert rec["bytes_saved"] == pytest.approx(1024.0)
    assert rec["rank_percentile"] is not None
    assert report["summary"]["dense_nvfp4_bpp"] == DENSE_NVFP4_BPP
    assert report["summary"]["nvfp4_2of4_bpp"] == NVFP4_2OF4_BPP
    # human summary renders without error and names the pinned layer
    text = human_summary(res)
    assert "model.layers.0.mlp.down_proj" in text


# --------------------------------------------------------------------------
# CLI join helpers (torch-free paths)
# --------------------------------------------------------------------------
def test_resolve_mean_sq_weights_from_weight_stats():
    names = ["a.down_proj", "b.o_proj", "c.down_proj"]
    weight_stats = {
        "a.down_proj": 0.5,
        "b.o_proj": {"mean_sq_weight": 0.25},
        # c missing -> omitted
    }
    out = resolve_mean_sq_weights(names, probe_stats={}, weight_stats=weight_stats,
                                  model_path=None)
    assert out == {"a.down_proj": 0.5, "b.o_proj": 0.25}


def test_build_inventory_joins_probe_and_allocations():
    probe_stats = {
        "model.layers.0.mlp.down_proj": {
            "h_trace": 2.0, "n_params": 8192, "in_features": 64, "out_features": 128,
        },
        # a probe-only layer with no dense assignment is not a candidate
        "model.layers.0.mlp.gate_proj": {"h_trace": 9.0, "n_params": 8192},
    }
    dense = {"model.layers.0.mlp.down_proj": {"data_type": "nv_fp", "bits": 4}}
    reference = {"model.layers.0.mlp.down_proj": "NVFP4"}
    msw = {"model.layers.0.mlp.down_proj": 0.5}
    inv = build_inventory(probe_stats, dense, reference, msw)
    assert len(inv) == 1
    li = inv[0]
    assert li.name == "model.layers.0.mlp.down_proj"
    assert (li.in_features, li.out_features) == (64, 128)
    assert li.dense_format == "NVFP4"
    assert li.reference_format == "NVFP4"
    assert li.mean_sq_weight == 0.5
    # end to end: this layer is eligible and pinnable
    res = select_pin_set(inv, parse_pin_spec("auto:100"))
    assert res.pinned == ["model.layers.0.mlp.down_proj"]
