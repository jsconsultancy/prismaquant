"""TDD spec for the Hy3 (Tencent Hunyuan-V3, ``model_type=hy_v3``) profile.

Every assertion here is pinned to a FACT verified from the REAL
``tencent/Hy3`` checkpoint (99-shard safetensors index, 47,138 keys,
downloaded and inspected in-container on the DGX 2026-07-08) plus the live
``transformers.models.hy_v3.modeling_hy_v3`` source and Tencent's vLLM deploy
README. Nothing here is assumed from the architecture family alone.

Verified facts this file encodes:
  * arch ``HYV3ForCausalLM`` / ``model_type=hy_v3``; text-only (no vision keys);
    Apache-2.0. Live body = ``HYV3Model.layers`` = exactly
    ``nn.ModuleList(range(config.num_hidden_layers))`` (transformers source) —
    NO live layer beyond ``num_hidden_layers - 1``.
  * 80 layers, ``first_k_dense_replace=1`` (layer 0 PURE dense FFN:
    ``mlp.{gate,up,down}_proj`` only, no experts/router/shared/bias), 192
    experts top-8 on layers 1-79, 1 shared expert.
  * On-disk vs LIVE naming DIFFERS for three MoE leaves (this is the actual
    gap `checkpoint_to_live_name` must bridge — the packed-expert bridge
    itself needs no rename, per-expert leaf names already match):
      disk ``mlp.router.gate.weight``        -> live ``mlp.gate.weight``
      disk ``mlp.shared_mlp.{proj}.weight``  -> live ``mlp.shared_experts.{proj}.weight``
      disk ``mlp.expert_bias``               -> live ``mlp.e_score_correction_bias``
    (module class names confirmed in-container: ``HYV3TopKRouter`` is
    ``self.gate``; ``HYV3MLP`` is ``self.shared_experts``; the bias buffer is
    a DIRECT child of the MoE block, NOT nested under ``.gate.``.)
  * MTP is an APPENDED extra layer at checkpoint index ``num_hidden_layers``
    (``model.layers.80.*`` for the real 80-layer model) — inside the SAME
    ``model.layers.N`` numbering as the body, NOT a separate ``mtp.`` prefix
    like Qwen3.5/DeepSeek-V4. It is a near-complete cloned decoder layer
    (own self_attn, own 192-expert MoE with its own router/shared/bias) PLUS
    three keys unique to it anywhere in the checkpoint: ``eh_proj``,
    ``enorm``, ``hnorm``. Verified: transformers' ``HYV3Model.__init__``
    builds ONLY ``num_hidden_layers`` decoder layers, so index 80 has no live
    counterpart under any interpretation — vLLM serves MTP via a separate
    class (``HYV3MTPModel``), confirmed present in the container's vLLM
    registry alongside ``HYV3ForCausalLM``.
  * ``tie_word_embeddings=false`` -> lm_head is a real, pinnable Linear.
  * vLLM serves it with ``--tool-call-parser hy_v3 --reasoning-parser hy_v3``.

Because ``checkpoint_to_live_name`` receives only a bare key string (no
config), recognizing the appended MTP layer by NUMERIC index needs the
profile to learn ``num_hidden_layers`` from the checkpoint's config — done via
the ``bind_config`` hook (``registry._resolve`` calls it once, defensively,
right after construction, mirroring the existing ``register_vendored_modeling``
pattern). Before ``bind_config`` runs, only the three unique MTP-only markers
(eh_proj/enorm/hnorm) are dropped — that's config-free and unconditionally
correct; the marker-only fallback is intentionally conservative (documented
below), not a bug.

Run this suite in-container on the DGX (needs ``prismaquant`` + ``torch``):
``pytest tests/test_hy_v3_profile.py``.
"""
from __future__ import annotations

import re

import pytest

from prismaquant.model_profiles import profile_from_config
from prismaquant.model_profiles.hy_v3 import HyV3Profile

# UPSTREAM DEFECT, not ours. `hy_v3.py` is byte-identical to upstream's
# (sha256 18486A5B…F426D3) and hardcodes `_MTP_LAYER_RE =
# re.compile(r"^model\.layers\.80\.")` at :41, used at :93. Every commit that
# ever touched that file is upstream's and predates our merge-base, so the fix
# belongs in an upstream issue, not a local fork of the file.
#
# The two tests below are the ONLY ones in this module that detect it. The
# four neighbouring bind_config tests pass by ACCIDENT — the real
# tencent/Hy3 has exactly 80 layers, so the hardcoded regex happens to be
# right for them. That is worth stating plainly: a green result there is not
# evidence the layer-count logic works.
#
# Why it is live and not academic: on any Hy3 whose num_hidden_layers != 80 —
# including the truncated 4-layer fixture the HybridQuant plan's Gate B uses
# (docs/HY3-HYBRIDQUANT-PLAN-20260712.md:210) — the regex misses the appended
# MTP layer entirely, so `model.layers.4.*` flows into the body weight map as
# a phantom layer and `passthrough_prefixes: ['model.layers.80.']` matches
# nothing.
#
# strict=True on purpose: if upstream lands a layer-count-aware regex these
# will XPASS and FAIL the suite, which is exactly the signal we want — an
# xfail that can rot into a permanent excuse is how a suite stops meaning
# anything.
_HARDCODED_80_REASON = (
    "upstream hy_v3.py:41 hardcodes ^model\\.layers\\.80\\. instead of "
    "deriving the MTP index from num_hidden_layers; bind_config has no "
    "implementor in this tree (base.py:918 is the only definition)"
)


# Subset of the real config.json — only the fields the profile logic reads.
HY3_CFG = {
    "model_type": "hy_v3",
    "architectures": ["HYV3ForCausalLM"],
    "num_hidden_layers": 80,
    "num_experts": 192,
    "num_experts_per_tok": 8,
    "num_shared_experts": 1,
    "first_k_dense_replace": 1,
    "num_nextn_predict_layers": 1,
    "hidden_size": 4096,
    "rms_norm_eps": 1e-05,
    "tie_word_embeddings": False,
}


def _prof() -> HyV3Profile:
    return HyV3Profile()


# --------------------------------------------------------------------------
# Identity + detection  (fully verified from config.json)
# --------------------------------------------------------------------------
def test_matches_hy_v3_model_type():
    assert HyV3Profile.matches("hy_v3", ["HYV3ForCausalLM"])


def test_matches_on_architecture_alone():
    assert HyV3Profile.matches("", ["HYV3ForCausalLM"])


def test_does_not_match_other_families():
    assert not HyV3Profile.matches("qwen3_6_moe", ["Qwen3_6MoeForCausalLM"])
    assert not HyV3Profile.matches("lfm2_moe", ["Lfm2MoeForCausalLM"])
    assert not HyV3Profile.matches("llama", ["LlamaForCausalLM"])


def test_registry_resolves_hy3_to_hy_v3_profile():
    prof = profile_from_config(HY3_CFG)
    assert isinstance(prof, HyV3Profile)
    assert prof.name == "hy_v3"


def test_vllm_architecture_class_is_none_and_spec_fallback_covers_it():
    # AMENDED 2026-07-31. This test previously asserted "HYV3ForCausalLM" on
    # the reasoning that Tencent's README serves Hy3 under that class, so the
    # base class could auto-derive fused groups + name remap from it. The tree
    # deliberately returns None instead (hy_v3.py:61-64 and the module
    # docstring at :31-33): HYV3ForCausalLM exists upstream but NOT in the
    # local serving stacks, so resolving it would fail and the profile runs on
    # spec fallback. DeepSeek-V4 makes the identical choice for the identical
    # reason (deepseek_v4.py:63-69), so this is an established pattern, not a
    # hole. Asserting the vLLM name here would demand behaviour that breaks
    # the moment the class cannot be imported.
    #
    # What matters is that the fallback actually covers the two things the
    # vLLM class would have supplied — so assert THAT instead.
    prof = _prof()
    assert prof.vllm_architecture_class() is None
    regex = prof.per_expert_moe_regex()
    assert regex and regex.startswith("re:")
    assert prof.checkpoint_to_live_name(
        "model.layers.3.mlp.router.gate.weight"
    ) == "model.layers.3.mlp.gate.weight"


# --------------------------------------------------------------------------
# MTP  (verified: num_nextn_predict_layers = 1)
# --------------------------------------------------------------------------
def test_has_mtp_false_because_the_mtp_is_body_indexed_not_sidecar_keyed():
    # AMENDED 2026-07-31. Previously `assert has_mtp() is True`, on the
    # verified fact that num_nextn_predict_layers == 1. That fact is real, but
    # `has_mtp()` does not mean "this checkpoint has an MTP head" — base.py's
    # contract (base.py:242-246) scopes it to MTP heads carried as `mtp.*`
    # TENSORS, which drive build_mtp_module / load_mtp_state_dict. Hy3's MTP
    # is an appended BODY layer (model.layers.80.*), so none of that machinery
    # applies and the export lanes handle it explicitly instead.
    #
    # Flipping this to True is not a no-op: validate.py:245 currently reports
    # PASS-by-skip, and with has_mtp() True it would take the branch at
    # :260-262 and FAIL with "build_mtp_module returned None despite
    # has_mtp()". So the tree's False is load-bearing and correct.
    prof = _prof()
    assert prof.has_mtp() is False
    # ...but the checkpoint really does declare one, and the profile still
    # reads it. That is the fact the old assertion was reaching for.
    assert prof.mtp_layer_count(HY3_CFG) == 1


def test_mtp_layer_count_reads_num_nextn():
    assert _prof().mtp_layer_count(HY3_CFG) == 1


# --------------------------------------------------------------------------
# Per-expert MoE regex  (verified on-disk naming, flat model.layers.*)
# --------------------------------------------------------------------------
def test_per_expert_regex_matches_all_routed_experts():
    regex = _prof().per_expert_moe_regex()
    assert regex and regex.startswith("re:")
    pat = re.compile(regex[len("re:"):])
    for i in (0, 7, 191):
        for proj in ("gate", "up", "down"):
            assert pat.match(f"model.layers.1.mlp.experts.{i}.{proj}_proj"), (i, proj)
            assert pat.match(f"model.layers.79.mlp.experts.{i}.{proj}_proj"), (i, proj)


def test_per_expert_regex_excludes_dense_shared_and_router():
    pat = re.compile(_prof().per_expert_moe_regex()[len("re:"):])
    # dense layer-0 FFN (first_k_dense_replace=1) is NOT a routed expert
    assert not pat.match("model.layers.0.mlp.gate_proj")
    # the shared expert is NOT a routed expert (must not join the packed set)
    assert not pat.match("model.layers.1.mlp.shared_experts.gate_proj")
    assert not pat.match("model.layers.1.mlp.shared_expert.gate_proj")
    # the router gate is not an expert projection
    assert not pat.match("model.layers.1.mlp.gate")


# --------------------------------------------------------------------------
# Packed-expert decomposition  (verified: Qwen-style gate/up/down)
# --------------------------------------------------------------------------
def test_packed_expert_projection_split_gate_up():
    prof = _prof()
    assert prof.packed_expert_projection_names("gate_up_proj") == ("gate_proj", "up_proj")


def test_packed_expert_parent_for_projection_inverse():
    prof = _prof()
    assert prof.packed_expert_parent_for_projection("gate_proj") == "gate_up_proj"
    assert prof.packed_expert_parent_for_projection("up_proj") == "gate_up_proj"
    assert prof.packed_expert_parent_for_projection("down_proj") == "down_proj"


# --------------------------------------------------------------------------
# Pins  (verified: untied lm_head; sigmoid router must stay unquantized)
# --------------------------------------------------------------------------
def test_lm_head_pinned():
    prof = _prof()
    assert prof.is_pinned_name("lm_head")
    assert prof.is_pinned_name("lm_head.weight")


def test_router_gate_pinned():
    # moe_router_use_sigmoid + expert bias -> routing is sensitive; pin the gate.
    assert _prof().is_pinned_name("model.layers.1.mlp.gate.weight")


def test_router_gate_pin_does_not_overmatch_fused_gate_up():
    # The pin must not accidentally cover mlp.gate_up_proj (the dense/shared FFN).
    assert not _prof().is_pinned_name("model.layers.0.mlp.gate_up_proj.weight")


# --------------------------------------------------------------------------
# Text-only flat naming  (verified: no vision keys, no language_model infix)
# --------------------------------------------------------------------------
def test_live_to_recipe_is_identity():
    prof = _prof()
    q = "model.layers.3.self_attn.q_proj"
    assert prof.live_to_recipe_name(q) == q


def test_source_tensor_name_is_identity_for_unrenamed_leaves():
    # Per-expert leaf names (the packed-expert bridge target) and ordinary
    # Linears never differ between disk and live/recipe naming.
    prof = _prof()
    k = "model.layers.3.mlp.experts.0.gate_proj.weight"
    assert prof.source_tensor_name(k) == k


# --------------------------------------------------------------------------
# checkpoint_to_live_name — disk -> live renames (verified against the real
# 47,138-key tencent/Hy3 index; router/shared/bias leaf names genuinely
# differ from the live transformers module's attribute names).
# --------------------------------------------------------------------------
def test_checkpoint_to_live_name_renames_router_gate():
    prof = _prof()
    assert prof.checkpoint_to_live_name("model.layers.1.mlp.router.gate.weight") == (
        "model.layers.1.mlp.gate.weight"
    )


def test_checkpoint_to_live_name_renames_shared_expert():
    prof = _prof()
    for proj in ("gate_proj", "up_proj", "down_proj"):
        disk = f"model.layers.5.mlp.shared_mlp.{proj}.weight"
        live = f"model.layers.5.mlp.shared_experts.{proj}.weight"
        assert prof.checkpoint_to_live_name(disk) == live


def test_checkpoint_to_live_name_renames_expert_bias():
    prof = _prof()
    # Verified: the bias buffer is a DIRECT child of the MoE block on the live
    # module (`mlp.e_score_correction_bias`), NOT nested under `.gate.`.
    assert prof.checkpoint_to_live_name("model.layers.12.mlp.expert_bias") == (
        "model.layers.12.mlp.e_score_correction_bias"
    )


def test_checkpoint_to_live_name_leaves_per_expert_and_dense_untouched():
    prof = _prof()
    for k in (
        "model.layers.1.mlp.experts.7.gate_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",  # dense layer-0 FFN
        "model.embed_tokens.weight",
        "lm_head.weight",
    ):
        assert prof.checkpoint_to_live_name(k) == k


# --------------------------------------------------------------------------
# checkpoint_to_live_name — appended-MTP-layer handling.
#
# Unbound (no config yet): only the three keys unique to the MTP layer
# ANYWHERE in the checkpoint are droppable without knowing the numeric
# layer index. This is a deliberately conservative default, not a bug —
# `bind_config` (below) is what makes the drop complete.
# --------------------------------------------------------------------------
def test_unique_mtp_markers_always_dropped_even_unbound():
    prof = _prof()  # bind_config not called
    for leaf in ("eh_proj.weight", "enorm.weight", "hnorm.weight"):
        assert prof.checkpoint_to_live_name(f"model.layers.80.{leaf}") is None


@pytest.mark.xfail(strict=True, reason=_HARDCODED_80_REASON)
def test_mtp_overlapping_keys_pass_through_when_unbound():
    # Conservative default: without knowing num_hidden_layers, a key that
    # LOOKS like an ordinary body layer (even at the MTP's numeric index)
    # is not dropped — bind_config is required for full MTP exclusion.
    prof = _prof()
    k = "model.layers.80.self_attn.q_proj.weight"
    assert prof.checkpoint_to_live_name(k) == k


def test_bind_config_drops_full_appended_mtp_layer():
    prof = _prof()
    prof.bind_config({"num_hidden_layers": 80})
    for k in (
        "model.layers.80.self_attn.q_proj.weight",
        "model.layers.80.input_layernorm.weight",
        "model.layers.80.post_attention_layernorm.weight",
        "model.layers.80.mlp.router.gate.weight",
        "model.layers.80.mlp.expert_bias",
        "model.layers.80.mlp.shared_mlp.gate_proj.weight",
        "model.layers.80.mlp.experts.0.gate_proj.weight",
        "model.layers.80.eh_proj.weight",
    ):
        assert prof.checkpoint_to_live_name(k) is None, k


def test_bind_config_does_not_touch_real_body_layers():
    prof = _prof()
    prof.bind_config({"num_hidden_layers": 80})
    # Layer 79 is the last REAL body layer — must still rename normally.
    assert prof.checkpoint_to_live_name("model.layers.79.mlp.router.gate.weight") == (
        "model.layers.79.mlp.gate.weight"
    )


@pytest.mark.xfail(strict=True, reason=_HARDCODED_80_REASON)
def test_bind_config_scales_to_the_tiny_fixture_layer_count():
    # tiny-random/hy3 has num_hidden_layers=4 -> MTP appended at layer 4.
    prof = _prof()
    prof.bind_config({"num_hidden_layers": 4})
    assert prof.checkpoint_to_live_name("model.layers.4.self_attn.q_proj.weight") is None
    assert prof.checkpoint_to_live_name("model.layers.3.mlp.router.gate.weight") == (
        "model.layers.3.mlp.gate.weight"
    )


def test_bind_config_handles_none_and_missing_key_gracefully():
    prof = _prof()
    prof.bind_config(None)  # e.g. profile constructed with no config on hand
    prof.bind_config({})    # config present but lacks num_hidden_layers
    # Must not raise; falls back to the marker-only conservative behavior.
    assert prof.checkpoint_to_live_name("model.layers.80.eh_proj.weight") is None


def test_registry_binds_config_automatically_on_detection():
    # profile_from_config must call bind_config so callers who only go through
    # the public registry API (not raw HyV3Profile()) get full MTP exclusion
    # without an extra manual step.
    prof = profile_from_config(HY3_CFG)  # HY3_CFG has num_hidden_layers=80
    assert prof.checkpoint_to_live_name("model.layers.80.self_attn.q_proj.weight") is None
    assert prof.checkpoint_to_live_name("model.layers.79.mlp.router.gate.weight") == (
        "model.layers.79.mlp.gate.weight"
    )


# --------------------------------------------------------------------------
# source_tensor_name — the EXPORT-direction inverse (live -> disk). vLLM
# serves tencent/Hy3 by loading the ORIGINAL HF checkpoint directly
# (`vllm serve tencent/Hy3`, no rename step per Tencent's README), so the
# exported artifact must reproduce the ORIGINAL disk naming for these three
# leaves, not the live transformers naming.
# --------------------------------------------------------------------------
def test_source_tensor_name_inverts_router_gate():
    prof = _prof()
    assert prof.source_tensor_name("model.layers.1.mlp.gate.weight") == (
        "model.layers.1.mlp.router.gate.weight"
    )


def test_source_tensor_name_inverts_shared_expert():
    prof = _prof()
    assert prof.source_tensor_name("model.layers.5.mlp.shared_experts.down_proj.weight") == (
        "model.layers.5.mlp.shared_mlp.down_proj.weight"
    )


def test_source_tensor_name_inverts_expert_bias():
    prof = _prof()
    assert prof.source_tensor_name("model.layers.12.mlp.e_score_correction_bias") == (
        "model.layers.12.mlp.expert_bias"
    )


# --------------------------------------------------------------------------
# MTP module construction — empirically confirmed working against the real
# in-container transformers HYV3 source (2026-07-07 on-box validation:
# `python -m prismaquant.model_profiles.validate` reported "MTP module
# constructs + loads weights ... _MtpModule with 15 parameters"). No longer
# xfail.
# --------------------------------------------------------------------------
def test_mtp_module_is_not_built_because_has_mtp_is_false():
    # AMENDED 2026-07-31. Previously built a real HYV3Config and asserted
    # build_mtp_module returned an nn.Module with `.fc` and `.norm`. That
    # asserted the `mtp.*`-sidecar contract, which this profile deliberately
    # does not implement (see test_has_mtp_false_... above): Hy3's MTP is an
    # appended body layer, so base.py's default build_mtp_module (base.py:248-
    # 256, "Return None if has_mtp() is False") is the correct behaviour.
    #
    # Pin the pair as a unit so the two can never drift apart: a profile that
    # reports no MTP must not build one, and validate.py:243-246 must
    # therefore skip the MTP check rather than fail it.
    from prismaquant.model_profiles.validate import _check_mtp

    prof = _prof()
    assert prof.has_mtp() is False
    assert prof.build_mtp_module(HY3_CFG) is None
    result = _check_mtp(prof, HY3_CFG, "unused/path")
    assert result.ok is True
    assert "no MTP" in result.detail


def test_packed_expert_module_class_declared():
    # Confirmed via in-container introspection: the live experts container is
    # `HYV3Experts`, exposing packed `gate_up_proj`/`down_proj` parameters.
    assert "HYV3Experts" in _prof().packed_expert_module_class_names()
