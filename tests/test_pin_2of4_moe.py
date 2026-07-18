"""Unit tests for the per-EXPERT NVFP4 2:4 pin-set logic (prismaquant.pin_2of4
MoE path). Pure CPU / torch-free.

Covers: the per-expert legality gate (router/gate never a candidate), the
projection/expert-index parser, conservative ranked selection reusing the shared
engine at the measured 2.75-bpp MoE saving, the geometry preflight per projection,
the export flip-mask emission, and the MoE flip report rollup.
"""
import os

import pytest

from prismaquant.pin_2of4 import (
    ALL_MOE_PROJECTIONS,
    DEFAULT_MOE_PROJECTIONS,
    NVFP4_2OF4_MOE_BPP,
    LayerInfo,
    build_moe_flip_masks,
    build_moe_flip_report,
    is_moe_projection_legal,
    parse_moe_pin_spec,
    parse_moe_projection,
    parse_pin_spec,
    select_moe_pin_set,
)


def _proj(layer, expert, proj, k, n, h=1.0, msw=1.0, dense="NVFP4", ref=None,
          n_params=None):
    name = f"model.layers.{layer}.mlp.experts.{expert}.{proj}"
    return LayerInfo(
        name=name, in_features=k, out_features=n,
        n_params=n_params if n_params is not None else k * n,
        h_trace=h, mean_sq_weight=msw, dense_format=dense, reference_format=ref)


# geometry-clean: down proj in=I(%32), out=H(%128)
_I, _H = 128, 256


# --------------------------------------------------------------------------
# legality: only per-expert projections, never the router/gate
# --------------------------------------------------------------------------
def test_moe_legality_expert_projections():
    assert is_moe_projection_legal("model.layers.0.mlp.experts.3.down_proj")
    # gate/up only legal when in the allowed set
    assert not is_moe_projection_legal("model.layers.0.mlp.experts.3.gate_proj")
    assert is_moe_projection_legal(
        "model.layers.0.mlp.experts.3.gate_proj", ALL_MOE_PROJECTIONS)


def test_moe_legality_router_and_dense_never_legal():
    # the MoE router / gate Linear (no `.experts.N.`) is NEVER a candidate
    assert not is_moe_projection_legal("model.layers.0.mlp.gate")
    assert not is_moe_projection_legal("model.layers.0.mlp.gate.weight")
    # a plain standalone Linear is not an expert projection either
    assert not is_moe_projection_legal("model.layers.0.mlp.down_proj")
    # embed / head excluded
    assert not is_moe_projection_legal("model.experts.0.embed_tokens")


def test_parse_moe_projection():
    assert parse_moe_projection(
        "model.layers.7.mlp.experts.42.down_proj") == (7, 42, "down_proj")
    assert parse_moe_projection(
        "model.layers.0.mlp.experts.3.gate_proj.weight") == (0, 3, "gate_proj")
    assert parse_moe_projection("model.layers.0.mlp.gate") == (None, None, None)


# --------------------------------------------------------------------------
# selection: ranking, conservative budget, 2.75-bpp saving
# --------------------------------------------------------------------------
def test_select_ranks_and_uses_moe_bpp():
    # three down_proj experts, ascending sensitivity; auto:34% of 3 equal
    # layers fits exactly one (least sensitive).
    a = _proj(0, 0, "down_proj", _I, _H, h=1.0, msw=1.0, n_params=1000)
    b = _proj(0, 1, "down_proj", _I, _H, h=2.0, msw=1.0, n_params=1000)
    c = _proj(0, 2, "down_proj", _I, _H, h=3.0, msw=1.0, n_params=1000)
    res = select_moe_pin_set([a, b, c], parse_pin_spec("auto:34"))
    assert res.pinned == ["model.layers.0.mlp.experts.0.down_proj"]
    assert res.summary["nvfp4_2of4_bpp"] == NVFP4_2OF4_MOE_BPP
    # saved = n_params*(4.5-2.75)/8 = 1000*1.75/8 = 218.75
    rec = {r["name"]: r for r in res.layers}[a.name]
    assert rec["bytes_saved"] == pytest.approx(218.75)


def test_select_conservative_never_flips_all():
    layers = [_proj(0, e, "down_proj", _I, _H, h=float(e + 1), msw=1.0,
                    n_params=1000) for e in range(10)]
    res = select_moe_pin_set(layers, parse_pin_spec("auto:15"))
    # 15% of 10 equal layers -> exactly one flipped (conservative).
    assert len(res.pinned) == 1
    assert res.pinned[0] == "model.layers.0.mlp.experts.0.down_proj"


def test_gate_up_not_candidate_by_default():
    down = _proj(0, 0, "down_proj", _I, _H, 1.0, 1.0)
    gate = _proj(0, 0, "gate_proj", _H, _I, 0.0001, 0.0001)  # geometry-clean too
    res = select_moe_pin_set([down, gate], parse_pin_spec("auto:100"))
    assert res.pinned == ["model.layers.0.mlp.experts.0.down_proj"]
    rec = {r["name"]: r for r in res.layers}[gate.name]
    assert rec["reason"] == "not_profile_legal"


def test_gate_up_opt_in():
    down = _proj(0, 0, "down_proj", _I, _H, 1.0, 1.0)
    gate = _proj(0, 0, "gate_proj", _H, _I, 0.5, 1.0)   # in=H%32, out=I%128
    res = select_moe_pin_set([down, gate], parse_pin_spec("auto:100"),
                             allowed_projections=ALL_MOE_PROJECTIONS)
    assert set(res.pinned) == {
        "model.layers.0.mlp.experts.0.down_proj",
        "model.layers.0.mlp.experts.0.gate_proj",
    }


def test_geometry_rejection_per_projection():
    good = _proj(0, 0, "down_proj", _I, _H, 1.0, 1.0)
    bad_k = _proj(0, 1, "down_proj", 100, _H, 0.0, 0.0001)   # in=100 %32 fail
    bad_n = _proj(0, 2, "down_proj", _I, 200, 0.0, 0.0001)   # out=200 %128 fail
    res = select_moe_pin_set([good, bad_k, bad_n], parse_pin_spec("auto:100"))
    assert res.pinned == ["model.layers.0.mlp.experts.0.down_proj"]
    assert res.summary["geometry_failed"] == 2


def test_never_pin_reference_protected_expert():
    protected = _proj(0, 0, "down_proj", _I, _H, h=0.001, msw=0.001,
                      ref="FP8_E4M3")
    free = _proj(0, 1, "down_proj", _I, _H, h=1.0, msw=1.0, ref="NVFP4")
    res = select_moe_pin_set([protected, free], parse_pin_spec("auto:100"))
    assert protected.name not in res.pinned
    assert free.name in res.pinned


# --------------------------------------------------------------------------
# export flip-mask emission
# --------------------------------------------------------------------------
def test_build_moe_flip_masks_down_and_gate_up():
    pinned = [
        "model.layers.0.mlp.experts.1.down_proj",
        "model.layers.0.mlp.experts.3.down_proj",
        "model.layers.0.mlp.experts.2.gate_proj",
        "model.layers.0.mlp.experts.2.up_proj",
    ]
    masks = build_moe_flip_masks(pinned, {0: 4})
    # down_proj -> [E,1]; experts 1,3 flipped.
    down = masks[(0, "down_proj")]
    assert [row[0] for row in down] == [False, True, False, True]
    # gate_up_proj -> [E,2] (col0=gate, col1=up); expert 2 both flipped.
    gu = masks[(0, "gate_up_proj")]
    assert gu[2] == [True, True]
    assert gu[0] == [False, False]


def test_build_moe_flip_masks_ignores_out_of_range():
    masks = build_moe_flip_masks(
        ["model.layers.0.mlp.experts.9.down_proj"], {0: 4})  # expert 9 >= E=4
    assert masks == {}


# --------------------------------------------------------------------------
# flip report rollup
# --------------------------------------------------------------------------
def test_moe_flip_report_rollup_and_masks():
    layers = [
        _proj(0, 0, "down_proj", _I, _H, 1.0, 1.0, n_params=1000),
        _proj(0, 2, "down_proj", _I, _H, 2.0, 1.0, n_params=1000),
    ]
    res = select_moe_pin_set(layers, parse_pin_spec("auto:100"))
    report = build_moe_flip_report(res, num_experts_by_layer={0: 4})
    assert report["schema"] == "prismaquant.pin_2of4.moe_flip_report.v1"
    roll = report["moe_rollup"]["layer0.down_proj"]
    assert roll["experts"] == [0, 2]
    assert roll["n_experts_flipped"] == 2
    assert "layer0.down_proj" in report["flip_masks"]
    assert report["summary"]["nvfp4_2of4_bpp"] == NVFP4_2OF4_MOE_BPP


# --------------------------------------------------------------------------
# spec parsing via PIN_2OF4_MOE
# --------------------------------------------------------------------------
def test_parse_moe_pin_spec_env(monkeypatch):
    monkeypatch.setenv("PIN_2OF4_MOE", "auto:20")
    s = parse_moe_pin_spec()
    assert (s.mode, s.pct) == ("auto", 20.0)
    monkeypatch.delenv("PIN_2OF4_MOE", raising=False)
    # explicit list form
    s2 = parse_moe_pin_spec("model.layers.0.mlp.experts.1.down_proj")
    assert s2.mode == "explicit"
    assert s2.names == ("model.layers.0.mlp.experts.1.down_proj",)


def test_default_moe_projections():
    assert DEFAULT_MOE_PROJECTIONS == ("down_proj",)
