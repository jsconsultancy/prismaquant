"""Tests for the streamed production-render save path + cache assembler.

Regression context: build_production_cache materializes the full model and
was OOM-killed on a 72 GB source / 121 GB host. The streamed alternative
persists production renders during the (bounded-memory) cost stage and
assembles the ProductionWeightCache pickle without any model load. These
tests pin: byte-equivalence with the direct render primitive, joint NVFP4
fused-sibling coherence, BF16 exclusion, sidecar schemas, resume metadata,
and assembler failure modes.
"""
from __future__ import annotations

import json
import os
import pickle

import pytest
import torch
import torch.nn as nn

from prismaquant import format_registry as fr
from prismaquant.assemble_production_cache import (
    assemble_production_cache_from_dir,
)
from prismaquant.export_native_compressed import compute_nvfp4_global_real
from prismaquant.incremental_measure_quant_cost import (
    _expected_cost_shard_meta,
    _measure_production_render_dense,
)
from prismaquant.production_weight_cache import (
    ProductionWeightCache,
    render_production_weight,
)

IN_F, OUT_F, ROWS = 64, 48, 32

COST_LEVERS = {
    "gptq": True,
    "joint_scale_opt": True,
    "scale_sweep": False,
    "static_act_order": True,
    "nvfp4_scale_rule": os.environ.get("PRISMAQUANT_NVFP4_SCALE_RULE", "static_6"),
}


class FakeActCache:
    def __init__(self, acts: dict[str, torch.Tensor]):
        self.acts = acts

    def __contains__(self, name):
        return name in self.acts

    def load_with_row_indices(self, name):
        return self.acts[name], None


class TwoLinear(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.q_proj = nn.Linear(IN_F, OUT_F, bias=False)
        self.k_proj = nn.Linear(IN_F, OUT_F, bias=False)
        with torch.no_grad():
            self.q_proj.weight.copy_(torch.randn(OUT_F, IN_F, generator=g))
            self.k_proj.weight.copy_(torch.randn(OUT_F, IN_F, generator=g) * 3.0)


class FusedProfile:
    """Minimal profile: q_proj and k_proj are fused siblings."""

    def fused_sibling_group(self, qname):
        if qname.endswith(("q_proj", "k_proj")):
            return "attn_qkv"
        return None


def _acts(seed=1):
    g = torch.Generator().manual_seed(seed)
    return {
        "q_proj": torch.randn(ROWS, IN_F, generator=g),
        "k_proj": torch.randn(ROWS, IN_F, generator=g),
    }


def _run(module, tmp_path, profile=None, save=True):
    acts = _acts()
    return _measure_production_render_dense(
        module,
        act_cache=FakeActCache(acts),
        target_names={"q_proj", "k_proj"},
        specs=[fr.REGISTRY["NVFP4"], fr.REGISTRY["BF16"]],
        device="cpu",
        dtype=torch.float32,
        h_detail=None,
        profile=profile,
        log_prefix="[test]",
        render_save_dir=(tmp_path / "save") if save else None,
    ), acts


def test_save_dir_layout_and_bf16_excluded(tmp_path):
    module = TwoLinear()
    out, _ = _run(module, tmp_path, profile=None)
    save = tmp_path / "save"
    pts = sorted(p.name for p in save.glob("*.pt"))
    assert len(pts) == 2, "one NVFP4 .pt per Linear; BF16 must not be saved"
    manifest = json.loads((save / "render_manifest.json").read_text())
    assert {e["fmt"] for e in manifest["entries"]} == {"NVFP4"}
    assert {e["qname"] for e in manifest["entries"]} == {"q_proj", "k_proj"}
    assert manifest["levers"]["gptq"] is True
    side = json.loads((save / "activation_max_abs.json").read_text())
    assert set(side) == {"q_proj", "k_proj"}
    assert all(v > 0 for v in side.values())
    # Scores still produced for both formats.
    assert "NVFP4" in out["q_proj"] and "BF16" in out["q_proj"]
    assert out["q_proj"]["NVFP4"].get("render_path") == "production"


def test_singleton_render_matches_direct_primitive(tmp_path):
    """No profile -> no fused groups -> saved bytes == direct render."""
    module = TwoLinear()
    _, acts = _run(module, tmp_path, profile=None)
    save = tmp_path / "save"
    manifest = json.loads((save / "render_manifest.json").read_text())
    for e in manifest["entries"]:
        qname = e["qname"]
        W = dict(module.named_modules())[qname].weight.detach().to(torch.float32)
        X = acts[qname].to(torch.float32)
        expected = render_production_weight(
            W.clone(), "NVFP4",
            qname=qname,
            activations={qname: X},
            levers=dict(COST_LEVERS),
        )
        got = torch.load(save / e["file"], weights_only=True)
        assert torch.equal(got, expected.to(got.dtype)), qname


def test_fused_siblings_rendered_with_joint_global(tmp_path):
    module = TwoLinear()
    _, acts = _run(module, tmp_path, profile=FusedProfile())
    save = tmp_path / "save"
    joint = torch.stack([
        compute_nvfp4_global_real(module.q_proj.weight.detach().float()),
        compute_nvfp4_global_real(module.k_proj.weight.detach().float()),
    ]).max()
    for qname in ("q_proj", "k_proj"):
        W = dict(module.named_modules())[qname].weight.detach().to(torch.float32)
        X = acts[qname].to(torch.float32)
        expected = render_production_weight(
            W.clone(), "NVFP4",
            qname=qname,
            activations={qname: X},
            levers=dict(COST_LEVERS),
            joint_global_real=joint,
        )
        fname = json.loads((save / "render_manifest.json").read_text())
        entry = next(e for e in fname["entries"] if e["qname"] == qname)
        got = torch.load(save / entry["file"], weights_only=True)
        assert torch.equal(got, expected.to(got.dtype)), qname
    # max_abs unified across the fused group (export convention).
    side = json.loads((save / "activation_max_abs.json").read_text())
    assert side["q_proj"] == side["k_proj"]


def test_joint_changes_vs_singleton_for_mismatched_scales(tmp_path):
    """k_proj has 3x weight scale; the joint global must differ from
    q_proj's own -> saved q_proj bytes differ between profile/no-profile
    runs, proving the joint actually engaged."""
    m1, m2 = TwoLinear(), TwoLinear()
    _run(m1, tmp_path / "a", profile=None)
    _run(m2, tmp_path / "b", profile=FusedProfile())
    man_a = json.loads((tmp_path / "a/save/render_manifest.json").read_text())
    entry = next(e for e in man_a["entries"] if e["qname"] == "q_proj")
    wa = torch.load(tmp_path / "a/save" / entry["file"], weights_only=True)
    wb = torch.load(tmp_path / "b/save" / entry["file"], weights_only=True)
    assert not torch.equal(wa, wb)


def test_assemble_round_trip(tmp_path):
    module = TwoLinear()
    _run(module, tmp_path, profile=None)
    save = tmp_path / "save"
    cache = assemble_production_cache_from_dir(save)
    assert isinstance(cache, ProductionWeightCache)
    assert len(cache.weights) == 2
    assert cache.cache_dir == str(save)
    assert cache.activation_max_abs and cache.activation_max_abs["q_proj"] > 0
    assert cache.metadata["source"] == "incremental-cost-stream"
    t = cache.get("q_proj", "NVFP4")
    assert t is not None and t.shape == (OUT_F, IN_F)
    # Pickle round-trip (the artifact consumers load).
    blob = pickle.dumps(cache)
    again = pickle.loads(blob)
    assert again.get("k_proj", "NVFP4") is not None


def test_assemble_fails_loudly_on_partial_render(tmp_path):
    module = TwoLinear()
    _run(module, tmp_path, profile=None)
    save = tmp_path / "save"
    victim = next(save.glob("*.pt"))
    victim.unlink()
    with pytest.raises(FileNotFoundError, match="did not finish"):
        assemble_production_cache_from_dir(save)


def test_assemble_requires_manifest(tmp_path):
    with pytest.raises(FileNotFoundError, match="render manifest"):
        assemble_production_cache_from_dir(tmp_path)


def test_save_mode_changes_shard_reuse_meta():
    base = dict(model="m", probe_path="p", linear_include="x", shard_idx=0,
                activation_cache_dir="a", mode="batched", chunk_size=8,
                h_detail_dir=None, formats=["NVFP4"], render_path="production")
    plain = _expected_cost_shard_meta(**base)
    saved = _expected_cost_shard_meta(**base, render_save_dir="/tmp/d")
    assert plain != saved, "score-only shards must not satisfy save-mode resume"
    assert saved.get("render_save") is True


def test_is_visual_qname_convention():
    from prismaquant.production_weight_cache import is_visual_qname

    assert is_visual_qname("model.visual.blocks.0.attn.qkv")
    assert is_visual_qname("visual.blocks.3.mlp.linear_fc1")
    assert not is_visual_qname("model.layers.0.self_attn.q_proj")
    assert not is_visual_qname("mtp.layers.0.self_attn.q_proj")
    assert not is_visual_qname("model.layers.0.mlp.experts.gate_up_proj.3")


def test_export_expected_keys_exempt_uncached_visual(monkeypatch):
    """Uniform-stamped visual entries missing from the cache must not gate
    export (it direct-packs them); probe-covered gaps still fail."""
    from prismaquant import export_native_compressed as enc

    monkeypatch.setattr(enc, "_production_cache_lookup_key", lambda q, f: None)
    assignment = {
        "model.visual.blocks.0.attn.qkv": "NVFP4",
        "model.layers.0.mlp.experts.gate_up_proj": "NVFP4",
        "model.layers.0.self_attn.q_proj": "NVFP4",
        "model.layers.1.input_layernorm": "BF16",
    }

    # Default (_ALLOW_PACKED_EXPERT_RTN off): the visual entry is exempt, but a
    # packed-expert stack with no cache render is NOT — that is the
    # RTN-by-omission guard closed in 9971c3e ("render packed-MoE experts
    # through the shared GPTQ path"). Exempting it here unconditionally would
    # let ~91% of an MoE's params ship RTN-rendered while the allocator priced
    # GPTQ bytes, with nothing failing.
    monkeypatch.setattr(enc, "_ALLOW_PACKED_EXPERT_RTN", False)
    keys, missing = enc._production_cache_expected_keys(assignment)
    assert keys == []
    assert missing == [
        ("model.layers.0.mlp.experts.gate_up_proj", "NVFP4"),
        ("model.layers.0.self_attn.q_proj", "NVFP4"),
    ], missing

    # With the opt-in set (PRISMAQUANT_ALLOW_PACKED_EXPERT_RTN=1) the packed
    # expert becomes exempt and only the probe-covered dense gap remains.
    # Asserting BOTH sides is what makes this a test of the gate rather than a
    # test of whichever default happened to be compiled in.
    monkeypatch.setattr(enc, "_ALLOW_PACKED_EXPERT_RTN", True)
    keys, missing = enc._production_cache_expected_keys(assignment)
    assert keys == []
    assert missing == [("model.layers.0.self_attn.q_proj", "NVFP4")], missing
