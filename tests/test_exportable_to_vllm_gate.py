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


def test_registry_flags_match_audit_gap_list():
    for name in RESEARCH_ONLY:
        assert fr.REGISTRY[name].exportable_to_vllm is False, name
    for name in PRODUCTION + TIER1_RESEARCH_SERVING:
        assert fr.REGISTRY[name].exportable_to_vllm is True, name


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
