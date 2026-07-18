"""Consensus NVFP4 2:4-sparse pin-set selection (GB10 sm_121a).

Why this module exists
----------------------
The bits-vs-KL allocator (``allocator.py``) will never *choose* NVFP4_2of4:
the weight-MSE surrogate over-predicts the damage of zeroing 50% of the
weights, so the DP pre-filters 2:4 before measured KL can rescue it (see
``docs/gb10-lowbit-sparse-optimization.md`` §1.6 Phase-2). The design answer
is to *pin* a small, sensitivity-ranked set of the most robust standalone
Linears to 2:4 by construction, bypassing the surrogate entirely.

A prior naive attempt (flip ALL standalone Linears, no sensitivity ranking)
collapsed quality. The anti-recurrence discipline implemented here is
**ranked + conservative**: pin only the least-sensitive eligible layers, never
touch what the reference allocation protected, and cap the pinned footprint to
a byte budget.

The consensus pin-set (roadmap §4 Step 2, generalized from MXFP3 to 2:4):

    candidate = (bottom of the h_trace x mean_sq_weight ranking, ascending)
              INTERSECT (profile-legal dense standalone Linears:
                         down_proj / o_proj / out_proj families;
                         no fused qkv_proj/gate_up_proj, no 3D packed MoE
                         experts, no embed / lm_head)
              INTERSECT (layers that are 4-bit in the validated dense
                         allocation - "twin A")
              MINUS     (layers the reference allocation protected at
                         >= FP8 / BF16)

with a per-candidate geometry preflight (K % 32 == 0, N % 128 == 0 where
K = in_features, N = out_features) matching the sparse-MMA kernel constraints.

The sensitivity signal is ``h_trace x mean_sq_weight`` (perturbation-aware),
NOT raw h_trace: pruning perturbs a weight by ~ its own magnitude, so the
expected loss increment scales with the Fisher trace times the mean squared
weight, not the Fisher trace alone.

Outputs
-------
  * a layer_config *patch* flipping the pinned layers to NVFP4_2of4 (the
    ``canonicalize_format`` 2:4 path: nv_fp/bits=4 + ``sparse_2of4: true``),
  * ``flip_report.json`` (per-layer: shape, sensitivity score, rank
    percentile, bytes saved dense-NVFP4 -> 2:4 at 3.5 vs 4.5 bpp, geometry
    pass/fail, eligibility, pinned/skip reason),
  * a human-readable summary.

Pure CPU, no GPU dependency. The core selection is torch-free; only the
optional "compute mean_sq_weight from the model safetensors" path in the CLI
imports torch/safetensors, and it does so lazily.

CLI::

    python -m prismaquant.pin_2of4 \
        --probe probe.pkl \
        --dense-layer-config dense_layer_config.json \
        --reference-layer-config reference_layer_config.json \
        --pin-spec auto:15 \
        --model /models/Qwen3-27B \
        --output-patch pin_2of4_patch.json \
        --output-flip-report flip_report.json

``--pin-spec`` also reads the ``PIN_2OF4`` env var (``auto:<pct>`` or an
explicit comma-separated layer-name list), matching the run-pipeline.sh knob
convention.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from prismaquant.layer_config import canonicalize_format, strip_weight

# --------------------------------------------------------------------------
# Byte / geometry / policy constants (mirror the registry FormatSpec truth).
# --------------------------------------------------------------------------
# NVFP4 dense = 4 (weight) + 8/16 (fp8 scale) = 4.5 bpp.
# NVFP4 2:4   = 4*0.5 (half the weights) + 1.0 (2:4 index meta) + 8/16 = 3.5.
# (format_registry.py NVFP4 / NVFP4_2of4 effective_bits; keep in sync.)
DENSE_NVFP4_BPP: float = 4.5
NVFP4_2OF4_BPP: float = 3.5
# MoE per-expert 2:4 uses the MEASURED per-flipped-layer footprint from the live
# Phase-3 gate (PHASE3-RESULTS.md: 2.75 bpp for a flipped slice, -38.89% vs the
# 4.5 dense-NVFP4 bpp), not the design-era 3.5 estimate. Kept as a SEPARATE
# constant so the dense-Linear path's byte math (and its tests) are unchanged;
# the per-expert MoE flip report predicts savings at this measured rate.
NVFP4_2OF4_MOE_BPP: float = 2.75

# Sparse-MMA kernel constraints (docs/gb10-lowbit-sparse-optimization.md §1.6
# item 2: nvfp4_2of4_ext.cu needs K % 32; N is the m16n8k128 tile output dim).
GEOMETRY_K_MULTIPLE: int = 32   # K = in_features
GEOMETRY_N_MULTIPLE: int = 128  # N = out_features

DEFAULT_AUTO_PCT: float = 15.0

# Profile-legal standalone-Linear families. Start conservative: only the
# non-fused, non-packed projections whose 2:4 serving path is validated.
DEFAULT_ALLOWED_FAMILIES: tuple[str, ...] = ("down_proj", "o_proj", "out_proj")

# Never candidates, even if a name somehow matches a family suffix: fused
# projections, 3D packed MoE expert stacks, and the non-quantizable head/embed.
DENY_SUBSTRINGS: tuple[str, ...] = (
    "qkv_proj", "gate_up_proj", ".experts.", "embed", "lm_head",
)

# [nvfp4-2of4-moe] Per-EXPERT projection families eligible for 2:4. "down_proj"
# is the row-parallel analogue that was robust in the dense-Linear case, so it is
# the conservative default; gate/up are a separate opt-in (docs/MOE-2OF4-RESEARCH
# .md §9). The MoE router/gate Linear (`...mlp.gate`) never matches (it has no
# `.experts.N.` segment) and so is never a candidate -- an invariant, since
# 2:4-ing the router would corrupt routing itself.
DEFAULT_MOE_PROJECTIONS: tuple[str, ...] = ("down_proj",)
ALL_MOE_PROJECTIONS: tuple[str, ...] = ("down_proj", "gate_proj", "up_proj")
# Substrings that are NEVER a per-expert 2:4 candidate even inside an experts
# block (the router, shared-expert gate, embeddings/head).
MOE_DENY_SUBSTRINGS: tuple[str, ...] = ("embed", "lm_head")

# Dense 4-bit NVFP4 formats eligible to be flipped to 2:4.
DENSE_4BIT_FORMATS: frozenset[str] = frozenset({"NVFP4", "NVFP4A16"})

# A reference layer is "protected" (never pinned) when the reference/production
# quant kept it at >= FP8 / BF16. NVFP4 (4-bit) or lower in the reference is
# NOT protected.
REFERENCE_PROTECTED_MIN_BITS: int = 8

# Torch-free weight-bit classification for the formats that appear in dense /
# reference allocations (used only for the 4-bit and reference-protected
# gates). Unknown names fall back to a digit parse, then to 16 (protected).
_FORMAT_WEIGHT_BITS: dict[str, int] = {
    "NVFP4": 4, "NVFP4A16": 4, "NVFP4_2OF4": 4, "MXFP4": 4,
    "MXFP3_E2M0": 3,
    "FP8_E4M3": 8, "FP8_E5M2": 8, "FP8_SOURCE": 8,
    "MXFP8_E4M3": 8, "MXFP8_E5M2": 8,
    "MXFP6_E3M2": 6, "MXFP6_E2M3": 6,
    "BF16": 16, "FP16": 16, "FLOAT16": 16, "FP32": 32,
    "INT8_W8A16": 8, "INT4_W4A16_G128": 4,
    "Q2_K": 2, "Q3_K": 3, "Q4_K": 4, "Q5_K": 5, "Q6_K": 6, "Q8_0": 8,
    "IQ2_XXS": 2, "IQ2_XS": 2, "IQ2_S": 2, "IQ3_XXS": 3, "IQ3_S": 3,
    "IQ4_XS": 4, "IQ4_NL": 4,
}

# String-form aliases that ``canonicalize_format`` does not accept directly but
# that appear in real allocation JSONs (registry aliases). Torch-free.
_STRING_FORMAT_ALIASES: dict[str, str] = {
    "FP8": "FP8_E4M3", "FP8_DYNAMIC": "FP8_E4M3", "MXFP8": "MXFP8_E4M3",
}


# --------------------------------------------------------------------------
# Format helpers (torch-free).
# --------------------------------------------------------------------------
def normalize_format(entry: object) -> str:
    """Canonicalize a layer_config entry (dict / str / int) to a format name.

    Reuses ``layer_config.canonicalize_format`` for the well-defined cases and
    a small torch-free alias map for string forms it does not accept
    (FP8_SOURCE, FP8_DYNAMIC, ...). Unknown strings pass through upper-cased so
    the bit classifier can still make a decision.
    """
    if isinstance(entry, str):
        upper = entry.strip().upper()
        if upper in _STRING_FORMAT_ALIASES:
            return _STRING_FORMAT_ALIASES[upper]
        try:
            return canonicalize_format(entry)
        except ValueError:
            return upper
    return canonicalize_format(entry)


def format_weight_bits(canonical_name: str) -> int:
    """Best-effort nominal weight bit-width for a canonical format name."""
    name = str(canonical_name).strip().upper()
    if name in _FORMAT_WEIGHT_BITS:
        return _FORMAT_WEIGHT_BITS[name]
    digits = "".join(ch for ch in name if ch.isdigit())
    if digits:
        # First run of digits, e.g. "FP8_..." -> 8, "NVFP4..." -> 4.
        run = ""
        for ch in name:
            if ch.isdigit():
                run += ch
            elif run:
                break
        if run:
            return int(run)
    return 16


def is_dense_4bit(canonical_name: str) -> bool:
    """True iff the dense (twin A) format is a dense 4-bit NVFP4 format."""
    return str(canonical_name).strip().upper() in DENSE_4BIT_FORMATS


def is_reference_protected(reference_format: str | None) -> bool:
    """True iff the reference allocation protected this layer at >= FP8/BF16."""
    if reference_format is None:
        return False
    return format_weight_bits(reference_format) >= REFERENCE_PROTECTED_MIN_BITS


# --------------------------------------------------------------------------
# Profile-legality + geometry.
# --------------------------------------------------------------------------
def is_profile_legal(
    name: str, allowed_families: Sequence[str] = DEFAULT_ALLOWED_FAMILIES
) -> bool:
    """Profile-legal standalone Linear: matches an allowed family suffix and
    is not a fused / packed / head-or-embed tensor."""
    qname = strip_weight(str(name))
    if any(tok in qname for tok in DENY_SUBSTRINGS):
        return False
    tail = qname.rsplit(".", 1)[-1]
    return any(tail == fam or qname.endswith("." + fam) for fam in allowed_families)


def is_moe_projection_legal(
    name: str, allowed_families: Sequence[str] = DEFAULT_MOE_PROJECTIONS
) -> bool:
    """Per-EXPERT 2:4 legality: a `...experts.<int>.<proj>_proj` tensor whose
    projection is in ``allowed_families``.

    Unlike ``is_profile_legal`` (which DENIES ``.experts.``), this REQUIRES an
    ``.experts.<int>.`` segment, so the MoE router/gate Linear, shared-expert
    gate, embeddings, and head are never candidates. This is the deliberate
    inverse gate the MoE-2:4 milestone lifts (docs/MOE-2OF4-RESEARCH.md §9).
    """
    qname = strip_weight(str(name))
    if any(tok in qname for tok in MOE_DENY_SUBSTRINGS):
        return False
    if ".experts." not in qname:
        return False
    # Require an integer expert index right after `.experts.`.
    after = qname.split(".experts.", 1)[1]
    idx = after.split(".", 1)[0]
    if not idx.isdigit():
        return False
    tail = qname.rsplit(".", 1)[-1]
    return any(tail == fam or qname.endswith("." + fam) for fam in allowed_families)


def parse_moe_projection(name: str) -> tuple[int | None, int | None, str | None]:
    """Extract ``(layer_idx, expert_idx, projection)`` from an expert tensor name.

    Returns ``(None, None, None)`` when the name is not a per-expert projection.
    ``projection`` is one of ``gate_proj`` / ``up_proj`` / ``down_proj``.
    """
    qname = strip_weight(str(name))
    if ".experts." not in qname:
        return (None, None, None)
    layer_idx = None
    if ".layers." in qname:
        seg = qname.split(".layers.", 1)[1].split(".", 1)[0]
        if seg.isdigit():
            layer_idx = int(seg)
    after = qname.split(".experts.", 1)[1]
    parts = after.split(".")
    expert_idx = int(parts[0]) if parts and parts[0].isdigit() else None
    tail = qname.rsplit(".", 1)[-1]
    projection = tail if tail in ALL_MOE_PROJECTIONS else None
    return (layer_idx, expert_idx, projection)


def geometry_ok(in_features: int, out_features: int) -> tuple[bool, str]:
    """Sparse-MMA geometry preflight: K % 32 == 0 and N % 128 == 0."""
    k = int(in_features)
    n = int(out_features)
    ok_k = k > 0 and k % GEOMETRY_K_MULTIPLE == 0
    ok_n = n > 0 and n % GEOMETRY_N_MULTIPLE == 0
    detail = (
        f"K={k} %{GEOMETRY_K_MULTIPLE}=={k % GEOMETRY_K_MULTIPLE}, "
        f"N={n} %{GEOMETRY_N_MULTIPLE}=={n % GEOMETRY_N_MULTIPLE}"
    )
    return (ok_k and ok_n), detail


# --------------------------------------------------------------------------
# Byte accounting.
# --------------------------------------------------------------------------
def dense_nvfp4_bytes(n_params: int) -> float:
    """Bytes this layer occupies as dense NVFP4 (the eligible-budget basis)."""
    return float(n_params) * DENSE_NVFP4_BPP / 8.0


def bytes_saved_2of4(n_params: int) -> float:
    """Weight bytes saved flipping dense-NVFP4 -> 2:4 (4.5 - 3.5 bpp)."""
    return float(n_params) * (DENSE_NVFP4_BPP - NVFP4_2OF4_BPP) / 8.0


def sensitivity_score(h_trace: float, mean_sq_weight: float) -> float:
    """Perturbation-aware pinning signal: h_trace x mean_sq_weight.

    Lower == more robust == better 2:4 candidate. This is deliberately NOT
    raw h_trace (see the module docstring).
    """
    return float(h_trace) * float(mean_sq_weight)


# --------------------------------------------------------------------------
# Core data model.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LayerInfo:
    """Everything the consensus selection needs about one Linear."""
    name: str
    in_features: int          # K
    out_features: int         # N
    n_params: int
    h_trace: float
    mean_sq_weight: float
    dense_format: str         # canonical (twin A)
    reference_format: str | None = None  # canonical, or None if unlisted


@dataclass
class PinSpec:
    mode: str                 # "auto" | "explicit"
    pct: float | None = None
    names: tuple[str, ...] = ()
    raw: str = ""


@dataclass
class PinResult:
    pinned: list[str]                       # in pin order (score ascending)
    layers: list[dict]                      # per-layer report records (by name)
    summary: dict
    spec: PinSpec = field(default_factory=lambda: PinSpec("auto", DEFAULT_AUTO_PCT))


def parse_pin_spec(spec: str, default_pct: float = DEFAULT_AUTO_PCT) -> PinSpec:
    """Parse ``auto`` / ``auto:<pct>`` / ``name1,name2,...``."""
    raw = (spec or "").strip()
    if not raw or raw.lower() == "auto":
        return PinSpec("auto", pct=float(default_pct), raw=raw or "auto")
    low = raw.lower()
    if low.startswith("auto:"):
        pct_str = raw.split(":", 1)[1].strip()
        try:
            pct = float(pct_str)
        except ValueError as exc:
            raise ValueError(f"bad PIN_2OF4 auto percent: {spec!r}") from exc
        if not (0.0 <= pct <= 100.0):
            raise ValueError(f"PIN_2OF4 percent out of [0,100]: {pct}")
        return PinSpec("auto", pct=pct, raw=raw)
    names = tuple(strip_weight(s.strip()) for s in raw.split(",") if s.strip())
    if not names:
        raise ValueError(f"empty PIN_2OF4 explicit list: {spec!r}")
    return PinSpec("explicit", names=names, raw=raw)


def _base_record(
    layer: LayerInfo, allowed_families: Sequence[str],
    legality_fn=is_profile_legal, nvfp4_2of4_bpp: float = NVFP4_2OF4_BPP,
) -> dict:
    """Compute the shared, selection-independent per-layer report fields."""
    profile_legal = legality_fn(layer.name, allowed_families)
    dense4 = is_dense_4bit(layer.dense_format)
    ref_protected = is_reference_protected(layer.reference_format)
    geo_ok, geo_detail = geometry_ok(layer.in_features, layer.out_features)
    have_msw = layer.mean_sq_weight is not None and layer.mean_sq_weight > 0.0
    score = (
        sensitivity_score(layer.h_trace, layer.mean_sq_weight)
        if have_msw else None
    )
    eligible = bool(
        profile_legal and dense4 and (not ref_protected) and geo_ok and have_msw
    )
    if eligible:
        reason = "eligible"
    elif not profile_legal:
        reason = "not_profile_legal"
    elif not dense4:
        reason = f"dense_format_not_4bit:{layer.dense_format}"
    elif ref_protected:
        reason = f"reference_protected:{layer.reference_format}"
    elif not geo_ok:
        reason = f"geometry_fail:{geo_detail}"
    elif not have_msw:
        reason = "missing_mean_sq_weight"
    else:
        reason = "ineligible"
    return {
        "name": layer.name,
        "shape": [int(layer.out_features), int(layer.in_features)],
        "in_features": int(layer.in_features),
        "out_features": int(layer.out_features),
        "n_params": int(layer.n_params),
        "h_trace": float(layer.h_trace),
        "mean_sq_weight": (
            float(layer.mean_sq_weight) if layer.mean_sq_weight is not None else None
        ),
        "sensitivity_score": score,
        "rank_percentile": None,      # filled for eligible layers below
        "dense_format": layer.dense_format,
        "reference_format": layer.reference_format,
        "dense_nvfp4_bytes": dense_nvfp4_bytes(layer.n_params),
        "bytes_saved": float(layer.n_params) * (
            DENSE_NVFP4_BPP - nvfp4_2of4_bpp) / 8.0,
        "profile_legal": profile_legal,
        "dense_4bit": dense4,
        "reference_protected": ref_protected,
        "geometry_ok": geo_ok,
        "geometry_detail": geo_detail,
        "eligible": eligible,
        "pinned": False,
        "reason": reason,
    }


def select_pin_set(
    layers: Sequence[LayerInfo],
    spec: PinSpec,
    allowed_families: Sequence[str] = DEFAULT_ALLOWED_FAMILIES,
    legality_fn=is_profile_legal,
    nvfp4_2of4_bpp: float = NVFP4_2OF4_BPP,
) -> PinResult:
    """Consensus pin-set selection. Deterministic; pure; no I/O.

    ``auto`` mode pins the least-sensitive eligible layers whose combined dense
    footprint stays within ``pct`` percent of the eligible byte pool (a layer
    is added only while the running total stays <= budget -> conservative, and
    never overshoots the requested fraction). ``explicit`` mode pins exactly
    the named layers that pass every hard eligibility gate; the
    never-pin-reference-protected invariant holds in BOTH modes.

    ``legality_fn`` (default ``is_profile_legal``) selects the eligibility gate;
    the MoE per-expert path passes ``is_moe_projection_legal``. ``nvfp4_2of4_bpp``
    (default 3.5 for dense Linears; 2.75 for the measured MoE flip) sets the
    predicted per-flip byte saving.
    """
    records: dict[str, dict] = {}
    for layer in layers:
        records[layer.name] = _base_record(
            layer, allowed_families, legality_fn=legality_fn,
            nvfp4_2of4_bpp=nvfp4_2of4_bpp)

    eligible = [r for r in records.values() if r["eligible"]]
    # Deterministic ranking: ascending sensitivity, name as tie-breaker.
    eligible.sort(key=lambda r: (r["sensitivity_score"], r["name"]))
    n_elig = len(eligible)
    for i, rec in enumerate(eligible):
        rec["rank_percentile"] = (
            100.0 * i / (n_elig - 1) if n_elig > 1 else 0.0
        )

    total_eligible_bytes = sum(r["dense_nvfp4_bytes"] for r in eligible)
    budget_bytes: float | None = None
    pinned: list[str] = []

    if spec.mode == "auto":
        pct = float(spec.pct if spec.pct is not None else DEFAULT_AUTO_PCT)
        budget_bytes = pct / 100.0 * total_eligible_bytes
        running = 0.0
        for rec in eligible:  # ascending sensitivity == least sensitive first
            nxt = running + rec["dense_nvfp4_bytes"]
            if nxt <= budget_bytes + 1e-9:
                rec["pinned"] = True
                rec["reason"] = "pinned"
                pinned.append(rec["name"])
                running = nxt
            else:
                rec["reason"] = "over_byte_budget"
    elif spec.mode == "explicit":
        wanted = list(spec.names)
        elig_by_name = {r["name"]: r for r in eligible}
        for name in wanted:
            rec = records.get(name)
            if rec is None:
                # Named layer not in the inventory at all: record a stub so the
                # report is self-explanatory.
                records[name] = {
                    "name": name, "shape": None, "in_features": None,
                    "out_features": None, "n_params": None, "h_trace": None,
                    "mean_sq_weight": None, "sensitivity_score": None,
                    "rank_percentile": None, "dense_format": None,
                    "reference_format": None, "dense_nvfp4_bytes": 0.0,
                    "bytes_saved": 0.0, "profile_legal": False,
                    "dense_4bit": False, "reference_protected": False,
                    "geometry_ok": False, "geometry_detail": "not_in_inventory",
                    "eligible": False, "pinned": False,
                    "reason": "explicit_name_not_in_inventory",
                }
                continue
            if name in elig_by_name:
                rec["pinned"] = True
                rec["reason"] = "pinned"
                pinned.append(name)
            else:
                rec["reason"] = "explicit_but_" + rec["reason"]
        # Deterministic pin order for explicit mode too: ascending sensitivity.
        pinned.sort(key=lambda nm: (records[nm]["sensitivity_score"], nm))
    else:  # pragma: no cover - parse_pin_spec guards this
        raise ValueError(f"unknown pin mode: {spec.mode!r}")

    pinned_bytes = sum(records[nm]["dense_nvfp4_bytes"] for nm in pinned)
    total_saved = sum(records[nm]["bytes_saved"] for nm in pinned)
    geometry_failed = sum(
        1 for r in records.values()
        if r["profile_legal"] and r["dense_4bit"]
        and not r["reference_protected"] and not r["geometry_ok"]
    )
    ref_skipped = sum(
        1 for r in records.values()
        if r["profile_legal"] and r["dense_4bit"] and r["reference_protected"]
    )

    summary = {
        "mode": spec.mode,
        "auto_pct": (float(spec.pct) if spec.mode == "auto" else None),
        "allowed_families": list(allowed_families),
        "n_layers_considered": len(records),
        "n_eligible": n_elig,
        "n_pinned": len(pinned),
        "total_eligible_dense_bytes": total_eligible_bytes,
        "budget_bytes": budget_bytes,
        "pinned_dense_bytes": pinned_bytes,
        "pinned_fraction_of_eligible_bytes": (
            pinned_bytes / total_eligible_bytes if total_eligible_bytes else 0.0
        ),
        "total_bytes_saved": total_saved,
        "reference_protected_skipped": ref_skipped,
        "geometry_failed": geometry_failed,
        "dense_nvfp4_bpp": DENSE_NVFP4_BPP,
        "nvfp4_2of4_bpp": nvfp4_2of4_bpp,
    }

    layers_report = sorted(records.values(), key=lambda r: r["name"])
    return PinResult(pinned=pinned, layers=layers_report, summary=summary, spec=spec)


# --------------------------------------------------------------------------
# layer_config patch emission.
# --------------------------------------------------------------------------
# Full nv_fp AutoRound config for a flipped layer when the dense entry is a
# bare string/int (mirrors format_registry._nv_autoround(4, 16, 4); kept as a
# torch-free literal so this module has no registry/torch import).
_NVFP4_2OF4_AUTOROUND: dict = {
    "bits": 4, "group_size": 16, "sym": True, "data_type": "nv_fp",
    "act_bits": 4, "act_group_size": 16, "act_sym": True,
    "act_data_type": "nv_fp4_with_static_gs", "act_dynamic": True,
    "sparse_2of4": True,
}


def _flip_entry(dense_entry: object) -> dict:
    """Turn a dense-NVFP4 layer_config entry into an NVFP4_2of4 entry.

    Preserves the dense dict's other fields (act config, group_size) and only
    adds the ``sparse_2of4`` flag so ``canonicalize_format`` routes it to
    NVFP4_2OF4. Bare strings / ints become the full AutoRound literal.
    """
    if isinstance(dense_entry, Mapping):
        out = dict(dense_entry)
        out["data_type"] = "nv_fp"
        out["bits"] = 4
        out.setdefault("group_size", 16)
        out["sparse_2of4"] = True
        return out
    return dict(_NVFP4_2OF4_AUTOROUND)


def build_layer_config_patch(
    dense_layer_config: Mapping[str, object], pinned_names: Sequence[str]
) -> dict:
    """Fixed-format patch: {pinned_qname: NVFP4_2of4 entry}. Sorted keys.

    Every emitted entry round-trips through ``canonicalize_format`` to
    ``NVFP4_2OF4`` (invariant checked here so a malformed patch never reaches
    export).
    """
    by_stripped = {strip_weight(str(k)): (k, v) for k, v in dense_layer_config.items()}
    patch: dict[str, dict] = {}
    for name in sorted(set(pinned_names)):
        key = strip_weight(str(name))
        dense_entry = by_stripped.get(key, (key, None))[1]
        entry = _flip_entry(dense_entry)
        if canonicalize_format(entry) != "NVFP4_2OF4":  # pragma: no cover
            raise ValueError(
                f"flip for {name!r} did not canonicalize to NVFP4_2OF4: {entry!r}"
            )
        patch[key] = entry
    return patch


# --------------------------------------------------------------------------
# Human-readable summary.
# --------------------------------------------------------------------------
def human_summary(result: PinResult) -> str:
    s = result.summary
    lines: list[str] = []
    lines.append("=== NVFP4 2:4 consensus pin-set ===")
    lines.append(
        f"mode={s['mode']}"
        + (f" pct={s['auto_pct']:g}%" if s["mode"] == "auto" else "")
        + f"  families={','.join(s['allowed_families'])}"
    )
    lines.append(
        f"considered={s['n_layers_considered']}  eligible={s['n_eligible']}  "
        f"pinned={s['n_pinned']}  "
        f"ref-protected-skipped={s['reference_protected_skipped']}  "
        f"geometry-failed={s['geometry_failed']}"
    )
    if s["budget_bytes"] is not None:
        lines.append(
            f"eligible-bytes={s['total_eligible_dense_bytes']/1e6:.2f} MB  "
            f"budget={s['budget_bytes']/1e6:.2f} MB  "
            f"pinned-bytes={s['pinned_dense_bytes']/1e6:.2f} MB "
            f"({100*s['pinned_fraction_of_eligible_bytes']:.1f}% of eligible)"
        )
    lines.append(
        f"weight bytes saved (dense-NVFP4 {s['dense_nvfp4_bpp']} -> 2:4 "
        f"{s['nvfp4_2of4_bpp']} bpp): {s['total_bytes_saved']/1e6:.2f} MB"
    )
    if result.pinned:
        lines.append("")
        lines.append("pinned layers (least-sensitive first):")
        by_name = {r["name"]: r for r in result.layers}
        for name in result.pinned:
            r = by_name[name]
            lines.append(
                f"  {name}  shape={r['shape']}  "
                f"score={r['sensitivity_score']:.4g}  "
                f"pct={r['rank_percentile']:.1f}  "
                f"saved={r['bytes_saved']/1e6:.3f} MB"
            )
    else:
        lines.append("(no layers pinned)")
    return "\n".join(lines)


def build_flip_report(result: PinResult) -> dict:
    return {
        "schema": "prismaquant.pin_2of4.flip_report.v1",
        "pin_spec": result.spec.raw,
        "summary": result.summary,
        "pinned": list(result.pinned),
        "layers": result.layers,
    }


# --------------------------------------------------------------------------
# CLI plumbing: load probe / allocations / mean_sq_weight, build inventory.
# --------------------------------------------------------------------------
def _load_json(path: str | Path) -> object:
    return json.loads(Path(path).read_text())


def load_probe_stats(path: str | Path) -> dict[str, dict]:
    """Load the merged sensitivity-probe pickle and return its ``stats`` map."""
    with open(path, "rb") as fh:
        payload = pickle.load(fh)
    try:
        from prismaquant.schemas import validate_probe_payload
        validate_probe_payload(payload, str(path))
    except Exception as exc:  # keep going on soft-schema drift, but be loud
        print(f"[pin-2of4] WARNING: probe schema check: {exc}", flush=True)
    stats = payload.get("stats") if isinstance(payload, Mapping) else None
    if not isinstance(stats, Mapping):
        raise ValueError(f"{path}: probe has no 'stats' mapping")
    return {str(k): dict(v) for k, v in stats.items() if isinstance(v, Mapping)}


def load_allocation(path: str | Path) -> dict[str, object]:
    """Load a layer_config / assignment JSON -> {stripped qname: raw entry}.

    Accepts a top-level {qname: entry} object or a {"assignment": {...}}
    wrapper (validated-frontier shape). Entries stay RAW (dict/str/int) so the
    patch can preserve the dense dict fields; format classification uses
    ``normalize_format``.
    """
    payload = _load_json(path)
    raw = None
    if isinstance(payload, Mapping):
        raw = payload.get("assignment")
        if raw is None:
            raw = payload
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: expected a layer_config / assignment object")
    return {strip_weight(str(k)): v for k, v in raw.items() if str(k).strip()}


def resolve_mean_sq_weights(
    names: Sequence[str],
    probe_stats: Mapping[str, dict],
    weight_stats: Mapping[str, object] | None,
    model_path: str | None,
) -> dict[str, float]:
    """Source mean_sq_weight per layer.

    Priority: explicit --weight-stats JSON, then a probe stats field
    (``mean_sq_weight`` / ``weight_sq_mean`` / ``msw``) if a future probe
    carries one, then computed from the model safetensors on CPU. Layers with
    no source are omitted (the selection records them as
    ``missing_mean_sq_weight``).
    """
    out: dict[str, float] = {}

    def _from_map(m: Mapping[str, object], name: str) -> float | None:
        v = m.get(name)
        if v is None:
            v = m.get(name + ".weight")
        if isinstance(v, Mapping):
            for key in ("mean_sq_weight", "weight_sq_mean", "msw"):
                if key in v:
                    return float(v[key])
            return None
        if isinstance(v, (int, float)):
            return float(v)
        return None

    remaining = set(names)
    if weight_stats:
        for name in list(remaining):
            v = _from_map(weight_stats, name)
            if v is not None:
                out[name] = v
                remaining.discard(name)

    for name in list(remaining):
        entry = probe_stats.get(name)
        if isinstance(entry, Mapping):
            for key in ("mean_sq_weight", "weight_sq_mean", "msw"):
                if key in entry and entry[key] is not None:
                    out[name] = float(entry[key])
                    remaining.discard(name)
                    break

    if remaining and model_path:
        computed = _mean_sq_weight_from_model(sorted(remaining), model_path)
        out.update(computed)

    return out


def _mean_sq_weight_from_model(
    names: Sequence[str], model_path: str
) -> dict[str, float]:
    """Compute mean(w^2) per Linear from the model safetensors (CPU only).

    Lazy torch/safetensors import so the rest of the module stays torch-free.
    """
    import torch  # noqa: F401  (safetensors returns torch tensors)
    from safetensors import safe_open

    root = Path(model_path)
    shard_files = sorted(root.glob("*.safetensors"))
    if not shard_files:
        print(
            f"[pin-2of4] WARNING: no *.safetensors under {model_path}; "
            "cannot compute mean_sq_weight from the model",
            flush=True,
        )
        return {}
    want = {n: n + ".weight" for n in names}
    tensor_to_name = {v: k for k, v in want.items()}
    out: dict[str, float] = {}
    for shard in shard_files:
        with safe_open(str(shard), framework="pt", device="cpu") as fh:
            keys = set(fh.keys())
            for tname, name in list(tensor_to_name.items()):
                if tname in keys:
                    w = fh.get_tensor(tname).to(torch.float32)
                    out[name] = float(w.pow(2).mean().item())
                    tensor_to_name.pop(tname, None)
        if not tensor_to_name:
            break
    return out


def build_inventory(
    probe_stats: Mapping[str, dict],
    dense_alloc: Mapping[str, object],
    reference_alloc: Mapping[str, object],
    mean_sq_weights: Mapping[str, float],
    *,
    weight_shapes: Mapping[str, tuple[int, int]] | None = None,
) -> list[LayerInfo]:
    """Join probe stats + dense/reference allocations into LayerInfo records.

    The candidate universe is the dense allocation (only layers the twin-A
    allocation actually assigned) intersected with the probe (need h_trace).
    """
    reference_canon = {
        name: normalize_format(entry) for name, entry in reference_alloc.items()
    }
    inventory: list[LayerInfo] = []
    for name, dense_entry in dense_alloc.items():
        stat = probe_stats.get(name)
        if not isinstance(stat, Mapping) or stat.get("h_trace") is None:
            continue
        in_f = stat.get("in_features")
        out_f = stat.get("out_features")
        if (in_f is None or out_f is None) and weight_shapes and name in weight_shapes:
            out_f, in_f = weight_shapes[name]
        n_params = stat.get("n_params")
        if n_params is None and in_f and out_f:
            n_params = int(in_f) * int(out_f)
        inventory.append(
            LayerInfo(
                name=name,
                in_features=int(in_f or 0),
                out_features=int(out_f or 0),
                n_params=int(n_params or 0),
                h_trace=float(stat["h_trace"]),
                mean_sq_weight=float(mean_sq_weights.get(name, 0.0)),
                dense_format=normalize_format(dense_entry),
                reference_format=reference_canon.get(name),
            )
        )
    inventory.sort(key=lambda li: li.name)
    return inventory


# --------------------------------------------------------------------------
# [nvfp4-2of4-moe] Per-EXPERT pin-set selection + export flip-mask emission.
# --------------------------------------------------------------------------
def parse_moe_pin_spec(
    spec: str | None = None, default_pct: float = DEFAULT_AUTO_PCT
) -> PinSpec:
    """Parse the MoE pin spec, defaulting to the ``PIN_2OF4_MOE`` env var.

    Same grammar as ``parse_pin_spec`` (``auto`` / ``auto:<pct>`` / explicit
    comma-separated per-expert names), matching the run-pipeline.sh knob
    ``PIN_2OF4_MOE=auto:<pct>|<list>``.
    """
    if spec is None:
        spec = os.environ.get("PIN_2OF4_MOE", "auto:15")
    return parse_pin_spec(spec, default_pct=default_pct)


def select_moe_pin_set(
    projections: Sequence[LayerInfo],
    spec: PinSpec,
    allowed_projections: Sequence[str] = DEFAULT_MOE_PROJECTIONS,
) -> PinResult:
    """Consensus per-EXPERT 2:4 pin-set selection.

    Each ``LayerInfo`` describes ONE expert projection
    (``...experts.<e>.<proj>_proj``). Ranking, conservative byte budgeting, the
    geometry preflight (down: K=I%32/N=H%128; gate/up: K=H%32/N=I%128 -- both
    covered by ``geometry_ok(in_features, out_features)``), and the
    never-pin-reference-protected invariant are the SAME engine the dense-Linear
    path uses (``select_pin_set``), with the MoE legality gate and the measured
    2.75-bpp flip saving swapped in. This is the conservative, ranked, PARTIAL
    pin knob the Phase-3 quality lesson requires -- it NEVER flips all experts:
    ``auto:<pct>`` caps the flipped footprint to a small byte fraction.
    """
    return select_pin_set(
        projections, spec,
        allowed_families=allowed_projections,
        legality_fn=is_moe_projection_legal,
        nvfp4_2of4_bpp=NVFP4_2OF4_MOE_BPP,
    )


# Map a per-expert projection name to (export packed-param, n_sub, sub-column).
_MOE_PROJ_TO_PACKED: dict[str, tuple[str, int, int]] = {
    "gate_proj": ("gate_up_proj", 2, 0),
    "up_proj": ("gate_up_proj", 2, 1),
    "down_proj": ("down_proj", 1, 0),
}


def build_moe_flip_masks(
    pinned_names: Sequence[str],
    num_experts_by_layer: Mapping[int, int],
) -> dict[tuple[int, str], list[list[bool]]]:
    """Turn the pinned per-expert projections into export flip masks.

    Returns ``{(layer_idx, packed_param): mask}`` where ``mask`` is an
    ``[E][n_sub]`` list of bools (``n_sub`` = 2 for ``gate_up_proj`` cols
    gate|up, 1 for ``down_proj``). This is exactly the ``flip_mask`` the export
    branch ``_quantize_3d_packed(..., moe_2of4_flip=(mask, n_sub))`` consumes to
    2:4-mask only the pin-selected (expert, sub-projection) slices. Torch-free
    (plain nested lists; the exporter wraps with ``torch.as_tensor``).
    """
    masks: dict[tuple[int, str], list[list[bool]]] = {}
    for name in pinned_names:
        layer_idx, expert_idx, proj = parse_moe_projection(name)
        if proj is None or layer_idx is None or expert_idx is None:
            continue
        if proj not in _MOE_PROJ_TO_PACKED:
            continue
        packed, n_sub, col = _MOE_PROJ_TO_PACKED[proj]
        E = num_experts_by_layer.get(layer_idx)
        if not E or expert_idx >= E:
            continue
        key = (layer_idx, packed)
        if key not in masks:
            masks[key] = [[False] * n_sub for _ in range(E)]
        masks[key][expert_idx][col] = True
    return masks


def build_moe_flip_report(
    result: PinResult,
    num_experts_by_layer: Mapping[int, int] | None = None,
) -> dict:
    """Flip report for the MoE per-expert pin set: the base per-projection detail
    plus a per-(layer, packed-param) rollup and the export flip masks."""
    report = build_flip_report(result)
    report["schema"] = "prismaquant.pin_2of4.moe_flip_report.v1"
    # Per-layer / per-projection rollup of the pinned set.
    rollup: dict[str, dict] = {}
    for name in result.pinned:
        layer_idx, expert_idx, proj = parse_moe_projection(name)
        key = f"layer{layer_idx}.{proj}"
        r = rollup.setdefault(
            key, {"layer": layer_idx, "projection": proj, "experts": []})
        r["experts"].append(expert_idx)
    for r in rollup.values():
        r["experts"] = sorted(x for x in r["experts"] if x is not None)
        r["n_experts_flipped"] = len(r["experts"])
    report["moe_rollup"] = rollup
    if num_experts_by_layer is not None:
        masks = build_moe_flip_masks(result.pinned, num_experts_by_layer)
        report["flip_masks"] = {
            f"layer{li}.{pp}": m for (li, pp), m in masks.items()
        }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m prismaquant.pin_2of4",
        description="Select and emit the consensus NVFP4 2:4-sparse pin-set "
                    "(sensitivity-ranked, conservative; bypasses the weight-MSE "
                    "surrogate that would otherwise pre-filter 2:4).",
    )
    parser.add_argument("--probe", required=True,
                        help="Merged sensitivity-probe pickle (provides h_trace, "
                             "n_params, in/out_features per Linear).")
    parser.add_argument("--dense-layer-config", required=True,
                        help="Validated dense allocation (twin A): which layers "
                             "are 4-bit NVFP4. layer_config / assignment JSON.")
    parser.add_argument("--reference-layer-config", required=True,
                        help="Reference/production allocation: what was protected "
                             "at >= FP8/BF16. Those layers are never pinned.")
    parser.add_argument("--pin-spec",
                        default=os.environ.get("PIN_2OF4", "auto:15"),
                        help="'auto:<pct>' (pct of eligible bytes, default from "
                             "PIN_2OF4 env or auto:15) or an explicit "
                             "comma-separated layer-name list.")
    parser.add_argument("--allowed-families",
                        default=",".join(DEFAULT_ALLOWED_FAMILIES),
                        help="Comma-separated standalone-Linear family suffixes "
                             "eligible for 2:4 (default: down_proj,o_proj,out_proj).")
    parser.add_argument("--weight-stats", default=None,
                        help="Optional JSON {qname: mean_sq_weight} (or nested "
                             "{qname: {mean_sq_weight: ...}}). Skips model reads.")
    parser.add_argument("--model", default=None,
                        help="Optional model dir with *.safetensors to compute "
                             "mean_sq_weight = mean(w^2) per Linear on CPU when "
                             "--weight-stats / the probe do not carry it.")
    parser.add_argument("--output-patch", required=True,
                        help="Output layer_config patch JSON (pinned layers only).")
    parser.add_argument("--output-flip-report", required=True,
                        help="Output flip_report.json.")
    parser.add_argument("--output-summary", default=None,
                        help="Optional path for the human-readable summary text.")
    parser.add_argument("--output-merged-config", default=None,
                        help="Optional path to write the full dense config with "
                             "the pinned layers flipped in place.")
    args = parser.parse_args(argv)

    spec = parse_pin_spec(args.pin_spec)
    allowed_families = tuple(
        f.strip() for f in args.allowed_families.split(",") if f.strip()
    )

    probe_stats = load_probe_stats(args.probe)
    dense_alloc = load_allocation(args.dense_layer_config)
    reference_alloc = load_allocation(args.reference_layer_config)

    weight_stats = None
    if args.weight_stats:
        ws = _load_json(args.weight_stats)
        if isinstance(ws, Mapping):
            weight_stats = ws
        else:
            print(f"[pin-2of4] WARNING: --weight-stats {args.weight_stats} is "
                  "not a JSON object; ignoring", flush=True)

    candidate_names = sorted(set(dense_alloc) & set(probe_stats))
    mean_sq_weights = resolve_mean_sq_weights(
        candidate_names, probe_stats, weight_stats, args.model
    )
    missing = [n for n in candidate_names if n not in mean_sq_weights]
    if missing:
        print(
            f"[pin-2of4] WARNING: {len(missing)} candidate layers have no "
            "mean_sq_weight (pass --weight-stats or --model); they are treated "
            f"as ineligible. sample: {missing[:5]}",
            flush=True,
        )

    inventory = build_inventory(
        probe_stats, dense_alloc, reference_alloc, mean_sq_weights
    )
    result = select_pin_set(inventory, spec, allowed_families=allowed_families)

    patch = build_layer_config_patch(dense_alloc, result.pinned)
    flip_report = build_flip_report(result)
    summary_text = human_summary(result)

    out_patch = Path(args.output_patch)
    out_patch.parent.mkdir(parents=True, exist_ok=True)
    out_patch.write_text(json.dumps(patch, indent=2, sort_keys=True) + "\n")

    out_report = Path(args.output_flip_report)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(flip_report, indent=2, sort_keys=True) + "\n")

    if args.output_summary:
        Path(args.output_summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_summary).write_text(summary_text + "\n")

    if args.output_merged_config:
        merged = {strip_weight(str(k)): v for k, v in dense_alloc.items()}
        merged.update(patch)
        mp = Path(args.output_merged_config)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")

    print(summary_text, flush=True)
    print(
        f"[pin-2of4] patch -> {out_patch}  flip_report -> {out_report}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
