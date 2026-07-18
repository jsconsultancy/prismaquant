"""Registry-level vLLM-exportability gate (audit_questions.md Q1/Q2).

The serving-profile JSONs enumerate deny lists, so research-only formats
not on a list slip into allocator menus and export unreconciled tensors.
The registry flag is the single source of truth; the allocator denies
non-exportable formats for every vllm_* profile.
"""
from __future__ import annotations

from prismaquant import format_registry as fr
from prismaquant.allocator import _allowed_format

RESEARCH_ONLY = [
    "MXFP8_E5M2", "INT8_W8A16", "INT4_W4A16_g128",
]
PRODUCTION = ["NVFP4", "MXFP8_E4M3", "BF16", "FP8_E4M3"]
# Exportable and end-to-end validated (2026-06-12 smoke: export → vLLM load →
# coherent greedy decode in the dgx-vllm-eugr-nightly-mxfp6 derived image),
# but served through the Tier-1 dequant bridge — BF16 residency/throughput,
# and only loadable in that derived image. Admitted to vllm profiles when
# explicitly requested via FORMATS; never a production default until a real
# fp6 GEMM lands (AGENTS.md rule 4).
TIER1_RESEARCH_SERVING = ["MXFP6_E3M2", "MXFP6_E2M3"]
# NVFP4 2:4-structured-sparse: exportable + served through the sparse
# W4A4-2of4 block-scaled GEMM in the KVarN g5 fork image (docs/gb10-lowbit-
# sparse-optimization.md §1.6). Not a production default and never freely
# chosen by the allocator (the weight-MSE surrogate over-predicts 2:4 damage);
# it is PINNED per-layer via prismaquant.pin_2of4 onto the least-sensitive
# standalone Linears. Only legal on dense Linears — the profile denies it for
# 3D packed MoE experts (no sparse packed-MoE kernel).
SPARSE_PINNED_SERVING = ["NVFP4_2of4"]


def test_registry_flags_match_audit_gap_list():
    for name in RESEARCH_ONLY:
        assert fr.REGISTRY[name].exportable_to_vllm is False, name
    for name in PRODUCTION + TIER1_RESEARCH_SERVING + SPARSE_PINNED_SERVING:
        assert fr.REGISTRY[name].exportable_to_vllm is True, name


def test_nvfp4_2of4_dense_allowed_experts_denied():
    # The 2:4 sparse format is servable on standalone dense Linears but has no
    # 3D packed-MoE kernel, so the profile allows it on dense projections and
    # denies it on packed expert stacks. This is the serving-profile mirror of
    # the pin_2of4 "no 3D packed MoE experts" candidate rule.
    dense_name = "model.layers.0.self_attn.o_proj"
    expert_name = "model.layers.0.mlp.experts.down_proj"
    for fmt in SPARSE_PINNED_SERVING:
        assert _allowed_format("vllm_packed_moe", dense_name, fmt), fmt
        assert not _allowed_format("vllm_packed_moe", expert_name, fmt), fmt
        assert _allowed_format("research", dense_name, fmt), fmt


def test_vllm_profile_denies_research_only_formats():
    for fmt in RESEARCH_ONLY:
        assert not _allowed_format(
            "vllm_packed_moe", "model.layers.0.self_attn.q_proj", fmt
        ), fmt


def test_vllm_profile_keeps_production_formats():
    for fmt in PRODUCTION + TIER1_RESEARCH_SERVING:
        assert _allowed_format(
            "vllm_packed_moe", "model.layers.0.self_attn.q_proj", fmt
        ), fmt


def test_research_profile_unaffected():
    for fmt in RESEARCH_ONLY + PRODUCTION + TIER1_RESEARCH_SERVING:
        assert _allowed_format(
            "research", "model.layers.0.self_attn.q_proj", fmt
        ), fmt


def test_mxfp6_expert_gating_split_between_stock_and_derived_profiles():
    # Stock vllm_packed_moe must keep denying MXFP6 for packed experts (the
    # unpatched image has no MXFP6 MoE method); the derived-image profile
    # widens exactly that rule. Dense Linears allow MXFP6 in both.
    expert_name = "model.layers.0.mlp.experts.gate_up_proj"
    dense_name = "model.layers.0.self_attn.q_proj"
    for fmt in TIER1_RESEARCH_SERVING:
        assert not _allowed_format("vllm_packed_moe", expert_name, fmt), fmt
        assert _allowed_format("vllm_packed_moe_mxfp6", expert_name, fmt), fmt
        assert _allowed_format("vllm_packed_moe", dense_name, fmt), fmt
        assert _allowed_format("vllm_packed_moe_mxfp6", dense_name, fmt), fmt
    # the derived profile keeps the other vllm_packed_moe constraints
    assert not _allowed_format("vllm_packed_moe_mxfp6", dense_name, "MXFP4")
    assert not _allowed_format(
        "vllm_packed_moe_mxfp6", expert_name, "MXFP8_E5M2")
