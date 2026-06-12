#!/usr/bin/env python3
"""export_native_compressed.py — materialize a PrismaQuant recipe as a
standard `compressed-tensors` checkpoint that vLLM serves natively.

This is the unified export path. Decoder layers are streamed from
safetensors one at a time: the model skeleton is built on meta via
`init_empty_weights`, head + embed + norm + lm_head + rotary stay
resident, and each decoder layer flows disk → quantize → emit → unload.
Small models pay the no-op cost of a LayerCache large enough to keep
everything resident; big models (Qwen3.5-122B at 244 GB BF16) fit
through the same path on a 121 GB host.

Reads the per-tensor format assignment produced by `allocator.py`
(layer_config.json) and emits a directory containing:

  - `model-*.safetensors` (sharded), with each Linear / packed-MoE
    tensor written under the standard compressed-tensors schema:
        <name>.weight_packed         (uint8, 4-bit packed for NVFP4)
        <name>.weight_scale          (fp8_e4m3fn for NVFP4 / e8m0 for MXFP8)
        <name>.weight_global_scale   (fp32, NVFP4 only)
        <name>.input_global_scale    (fp32, A4/A8 formats only)
    OR `<name>.weight` (passthrough in the source storage dtype) for
    layers in the uncompressed bucket.

  - `model.safetensors.index.json` matching the safetensors layout

  - `config.json` carrying a `quantization_config` with
    `format = mixed-precision` and one config_group per nominated
    format. Targets are explicit per-Linear regex anchors so vLLM's
    compressed-tensors dispatcher routes every parameter to the right
    scheme without ambiguity.

  - `mixed_native_manifest.json` summarizing the export (format
    histogram, ignore list, source recipe path) for traceability.

  - tokenizer / config files copied verbatim from the source.

Why this exists separately from llmcompressor's oneshot:
  - llmcompressor's QuantizationModifier matches nn.Linear modules. It
    does not handle 3D packed-expert tensors (Qwen3.5/3.6's
    `gate_up_proj` / `down_proj`), which silently fall back to dense
    bf16 in the standard pipeline.
  - llmcompressor pins transformers <5; transformers v5 is required to
    load Qwen3.6 (`qwen3_5_moe`). The two cannot coexist.

This exporter pins to transformers v5 for model load, uses the
compressed-tensors lib's `pack_fp4_to_uint8` reference (inlined to
avoid the lib's transformers-coupled `__init__`), and writes the
on-disk layout directly. vLLM's existing `compressed_tensors` and
`compressed_tensors_moe_w4a4_nvfp4` schemes load the result without
patches.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import time
from contextlib import contextmanager
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Callable, Iterable, Sequence

import torch
import torch.nn as nn
try:
    from accelerate import init_empty_weights
except ModuleNotFoundError:
    @contextmanager
    def init_empty_weights():
        with torch.device("meta"):
            yield
from safetensors.torch import save_file

from .allocator_candidates import check_format_applicability
from .expert_prune import raise_expert_prune_disabled
from .layer_config import (
    canonicalize_assignment as _canonicalize_assignment,
    canonicalize_format,
)
from .model_profiles.qwen3_5 import Qwen3_5Profile
from .schemas import validate_layer_config_payload, validate_prune_manifest_payload
from .awq import (
    AwqSearchTarget,
    legacy_activation_awq_scale,
    search_awq_scale,
)

# ---------------------------------------------------------------------------
# NVFP4 packing (inlined from compressed-tensors fp4_quantized.py to avoid
# importing the library's __init__ which pulls in transformers internals
# that are not stable across the 4.x → 5.x break).
# ---------------------------------------------------------------------------
FLOAT_TO_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
NVFP4_MAX = 6.0     # max(|FLOAT_TO_E2M1|)
FP8_E4M3_MAX = 448.0  # max representable in torch.float8_e4m3fn
NVFP4_SCALE_RULE_ENV = "PRISMAQUANT_NVFP4_SCALE_RULE"
NVFP4_SCALE_RULE_STATIC_6 = "static_6"
NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE = "four_over_six_mse"
_NVFP4_SCALE_RULE_ALIASES = {
    "": NVFP4_SCALE_RULE_STATIC_6,
    "default": NVFP4_SCALE_RULE_STATIC_6,
    "static": NVFP4_SCALE_RULE_STATIC_6,
    "static_6": NVFP4_SCALE_RULE_STATIC_6,
    "six": NVFP4_SCALE_RULE_STATIC_6,
    "6": NVFP4_SCALE_RULE_STATIC_6,
    "4/6": NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE,
    "4over6": NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE,
    "four_over_six": NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE,
    "four_over_six_mse": NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE,
    "mse": NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE,
}

# Back-compat exports for unit tests that validate the Qwen3.5 naming
# and per-expert catch-all contract via the historical helper symbols.
_COMPAT_QWEN_PROFILE = Qwen3_5Profile()
PER_EXPERT_MOE_REGEX = _COMPAT_QWEN_PROFILE.per_expert_moe_regex()


def _to_vllm_internal_name(checkpoint_name: str) -> str:
    """Compatibility helper kept for unit tests.

    The production path is profile-driven via `profile.to_vllm_internal_name`;
    this helper preserves the historical Qwen3.5/3.6 mapping semantics
    without depending on a local vLLM install.
    """
    name = checkpoint_name
    if name.startswith("mtp."):
        return name
    if name == "lm_head":
        return "language_model.lm_head"
    if name.startswith("model.visual."):
        return name[len("model."):]
    if name.startswith("model.language_model."):
        return "language_model.model." + name[len("model.language_model."):]
    if (name.startswith("model.layers.")
            or name.startswith("model.embed_tokens")
            or name.startswith("model.norm")
            or name == "model"):
        return "language_model.model." + name[len("model."):]
    return name


def _nvfp4_codebook(device, dtype=torch.float32) -> torch.Tensor:
    return torch.tensor(FLOAT_TO_E2M1, device=device, dtype=dtype)


def resolve_nvfp4_scale_rule(raw: str | None = None) -> str:
    """Canonicalize the NVFP4 block-scale rule.

    ``static_6`` is the compressed-tensors/llm-compressor default: every
    16-value block maps its maximum magnitude to FP4 code ±6.  FourOverSix
    evaluates max-to-6 and max-to-4 and keeps the lower block-MSE scale while
    preserving the same NVFP4 on-disk schema and vLLM runtime kernel.
    """
    if raw is None:
        raw = os.environ.get(NVFP4_SCALE_RULE_ENV, NVFP4_SCALE_RULE_STATIC_6)
    key = str(raw).strip().lower().replace("-", "_")
    try:
        return _NVFP4_SCALE_RULE_ALIASES[key]
    except KeyError as exc:
        allowed = ", ".join(
            sorted({NVFP4_SCALE_RULE_STATIC_6, NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE})
        )
        raise ValueError(
            f"unsupported {NVFP4_SCALE_RULE_ENV}={raw!r}; "
            f"expected one of: {allowed}"
        ) from exc


def _nvfp4_scale_rule_from_env() -> str:
    override = globals().get("_NVFP4_SCALE_RULE", None)
    if override is not None:
        return resolve_nvfp4_scale_rule(str(override))
    return resolve_nvfp4_scale_rule()


def _decode_nvfp4_indices(
    fp4_idx: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    cb = _nvfp4_codebook(fp4_idx.device, dtype=torch.float32)
    abs_idx = fp4_idx & 0x7
    sign = -((fp4_idx >> 3).to(torch.float32) * 2 - 1)
    return sign * cb[abs_idx] * scale.unsqueeze(-1)


def _nvfp4_mse_for_group_scale(
    grouped: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    in_grid = (grouped / scale.unsqueeze(-1).clamp_min(1e-12)).clamp(
        -NVFP4_MAX, NVFP4_MAX,
    )
    fp4_idx = _round_to_codebook(in_grid)
    dq = _decode_nvfp4_indices(fp4_idx, scale)
    return (grouped - dq).pow(2).sum(dim=-1)


def _select_nvfp4_group_scales(
    grouped: torch.Tensor,
    *,
    scale_rule: str | None = None,
) -> torch.Tensor:
    """Return per-block real NVFP4 scales for ``grouped[..., group_size]``.

    The returned tensor has shape ``grouped.shape[:-1]``.  This function is
    the single scale-selection point used by RTN, GPTQ block quantization,
    scale-sweep initialization, packed experts, and final export packing.
    """
    rule = (
        _nvfp4_scale_rule_from_env()
        if scale_rule is None
        else resolve_nvfp4_scale_rule(scale_rule)
    )
    max_abs = grouped.abs().amax(dim=-1).clamp_min(1e-12)
    scale_6 = max_abs / NVFP4_MAX
    if rule == NVFP4_SCALE_RULE_STATIC_6:
        return scale_6
    if rule == NVFP4_SCALE_RULE_FOUR_OVER_SIX_MSE:
        scale_4 = max_abs / 4.0
        mse_6 = _nvfp4_mse_for_group_scale(grouped, scale_6)
        mse_4 = _nvfp4_mse_for_group_scale(grouped, scale_4)
        return torch.where(mse_4 < mse_6, scale_4, scale_6)
    raise AssertionError(f"unhandled NVFP4 scale rule: {rule!r}")


def _round_to_codebook(values_in_grid: torch.Tensor) -> torch.Tensor:
    """Round per-element values (already scaled into the [-6, +6]
    NVFP4 grid) to the nearest codebook entry, using bucketize on the
    sorted absolute codebook. O(N log K) instead of O(N · K).

    Returns a Long tensor of 4-bit indices in [0, 15], where bit 3 is
    the sign bit and bits 0-2 are the abs-codebook index.
    """
    cb = _nvfp4_codebook(values_in_grid.device, dtype=torch.float32)
    abs_x = values_in_grid.abs().contiguous()
    idx = torch.bucketize(abs_x, cb)        # insertion: cb[idx-1] <= x < cb[idx]
    idx_lo = (idx - 1).clamp_min(0).clamp_max(cb.numel() - 1)
    idx_hi = idx.clamp_max(cb.numel() - 1)
    lo_v = cb[idx_lo]
    hi_v = cb[idx_hi]
    pick_hi = (hi_v - abs_x).abs() < (abs_x - lo_v).abs()
    abs_idx = torch.where(pick_hi, idx_hi, idx_lo).long()
    sign_bit = torch.signbit(values_in_grid).to(torch.long) << 3
    return abs_idx + sign_bit                # [..., shape]; values 0-15


def _canonical_export_format(fmt: str) -> str:
    fmt_u = str(fmt).upper()
    if fmt_u == "NVFP4_CLIPPED":
        return "NVFP4"
    if fmt_u == "MXFP8_E4M3":
        return "MXFP8"
    return fmt


def _resolve_act_clip_quantile(default: str = "0.999") -> float | None:
    """Return the effective activation-clip quantile for GPTQ scoring."""
    raw = os.environ.get("PRISMAQUANT_ACT_CLIP_QUANTILE", default)
    if not raw:
        return None
    try:
        q = float(raw)
    except ValueError:
        return None
    return q if 0.0 < q < 1.0 else None


def _normalize_act_clip_rescale(mode: str | None) -> str:
    if mode is None:
        mode = os.environ.get("PRISMAQUANT_ACT_CLIP_RESCALING", "none")
    normalized = str(mode).strip().lower().replace("-", "_")
    if normalized in {"", "0", "false", "no", "off", "none"}:
        return "none"
    if normalized in {"rbc", "row_rms", "row_l2", "rms"}:
        raise RuntimeError(
            "PrismaClip-RBC activation rescaling is disabled pending "
            "investigation: the 2026-05-12 Qwen3.5-0.8B smoke regressed KL "
            "and was about 10x slower in production-cache fill."
        )
    if normalized in {"row_mean_abs", "mean_abs", "l1"}:
        raise RuntimeError(
            "PrismaClip-RBC activation rescaling is disabled pending "
            "investigation: the 2026-05-12 Qwen3.5-0.8B smoke regressed KL "
            "and was about 10x slower in production-cache fill."
        )
    raise ValueError(
        f"unknown activation clip rescale mode {mode!r}; "
        "expected none, row_rms, or row_mean_abs"
    )


def _act_clip_rescale_max(default: float = 8.0) -> float:
    try:
        value = float(os.environ.get("PRISMAQUANT_ACT_CLIP_RBC_MAX_RESCALE", default))
    except Exception:
        value = default
    return max(1.0, min(float(value), 1024.0))


def _rescale_clipped_activation_matrix(
    original: torch.Tensor,
    clipped: torch.Tensor,
    *,
    mode: str,
) -> torch.Tensor:
    """Rescale clipped activation rows for PrismaClip-RBC.

    Row-RMS mode preserves each row's pre-clipping energy after clamping its
    extremes. This keeps outlier rows visible to the optimizer while reducing
    the dominance of the outlier channel itself. The cap prevents a heavily
    clipped row from being amplified into a new pathological objective.
    """
    mode = _normalize_act_clip_rescale(mode)
    if mode == "none" or original.numel() == 0:
        return clipped
    if mode == "row_rms":
        orig_stat = original.pow(2).mean(dim=1, keepdim=True).sqrt()
        clip_stat = clipped.pow(2).mean(dim=1, keepdim=True).sqrt()
    elif mode == "row_mean_abs":
        orig_stat = original.abs().mean(dim=1, keepdim=True)
        clip_stat = clipped.abs().mean(dim=1, keepdim=True)
    else:
        raise ValueError(f"unsupported activation clip rescale mode {mode!r}")
    scale = orig_stat / clip_stat.clamp_min(1e-12)
    scale = torch.nan_to_num(scale, nan=1.0, posinf=1.0, neginf=1.0)
    scale = scale.clamp(min=1.0, max=_act_clip_rescale_max())
    return clipped * scale


def _activation_matrix_for_gptq(
    activations: torch.Tensor,
    cols: int,
    *,
    device: torch.device | None = None,
    clip_threshold: float | None = None,
    clip_quantile: float | None = None,
    clip_rescale: str | None = None,
    row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Flatten activations and apply the same optional clipping used by GPTQ.

    This is intentionally shared by the Hessian build, damping sweep
    evaluator, and do-no-harm gate. Mixing clipped optimization with
    unclipped local gates caused the full quality-win stack to undo part
    of the activation-clipping gain.
    """
    X = activations.detach().to(torch.float32)
    if device is not None:
        X = X.to(device)
    X = X.reshape(-1, cols)
    if clip_threshold is not None and clip_threshold > 0.0 and X.numel() > 0:
        thresh = torch.tensor(
            float(clip_threshold), device=X.device, dtype=X.dtype)
        X_clipped = X.clamp(min=-thresh, max=thresh)
        X = _rescale_clipped_activation_matrix(
            X,
            X_clipped,
            mode=_normalize_act_clip_rescale(clip_rescale),
        )
    else:
        q = _resolve_act_clip_quantile() if clip_quantile is None else clip_quantile
        if q is not None and 0.0 < q < 1.0 and X.numel() > 0:
            thresh = X.abs().quantile(float(q), dim=1, keepdim=True)
            X = X.clamp(min=-thresh, max=thresh)
    if row_weights is not None and X.numel() > 0:
        rw = _normalize_fisher_row_weights(row_weights, X.shape[0], X.device)
        if rw is not None:
            X = X * rw.sqrt().unsqueeze(1).to(dtype=X.dtype)
    return X


def _normalize_fisher_row_weights(
    row_weights: torch.Tensor | None,
    n_rows: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Return non-negative Fisher row weights normalized to mean 1.

    The h-detail probe stores per-token gradient² weights.  For a local
    least-squares GPTQ objective, `X.T @ diag(g²) @ X` is equivalent to
    scaling each activation row by `sqrt(g²)`.  Normalizing the selected
    slice to mean 1 preserves the scale expected by the existing damping
    candidates and local error gates.
    """
    if row_weights is None or n_rows <= 0:
        return None
    try:
        rw = row_weights.detach().reshape(-1).to(device=device, dtype=torch.float32)
    except Exception:
        return None
    if rw.numel() < n_rows:
        return None
    rw = rw[:n_rows]
    rw = torch.where(torch.isfinite(rw), rw, torch.zeros_like(rw))
    rw = rw.clamp_min(0.0)
    mean = rw.mean()
    if not torch.isfinite(mean) or float(mean.item()) <= 0.0:
        return None
    rw = rw / mean.clamp_min(1e-12)
    try:
        clip = float(os.environ.get("PRISMAQUANT_FISHER_GPTQ_ROW_WEIGHT_CLIP", "64"))
    except Exception:
        clip = 64.0
    if clip > 0.0:
        rw = rw.clamp_max(float(clip))
        mean2 = rw.mean()
        if torch.isfinite(mean2) and float(mean2.item()) > 0.0:
            rw = rw / mean2.clamp_min(1e-12)
    return rw


def _activation_col_importance_for_gptq(
    activations: torch.Tensor,
    cols: int,
    *,
    device: torch.device | None = None,
    clip_threshold: float | None = None,
    clip_quantile: float | None = None,
    clip_rescale: str | None = None,
    row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    X = _activation_matrix_for_gptq(
        activations,
        cols,
        device=device,
        clip_threshold=clip_threshold,
        clip_quantile=clip_quantile,
        clip_rescale=clip_rescale,
        row_weights=row_weights,
    )
    if X.numel() == 0:
        return torch.ones(cols, device=device, dtype=torch.float32)
    return X.pow(2).mean(dim=0).clamp_min(1e-12)


def pack_fp4_indices(fp4_indices: torch.Tensor, last_dim: int) -> torch.Tensor:
    """Pack a tensor of 4-bit indices (final dim must be even) into
    uint8, two indices per byte. Preserves leading dimensions.
    """
    if last_dim % 2 != 0:
        raise ValueError("nvfp4 pack requires an even last dim")
    pairs = fp4_indices.reshape(*fp4_indices.shape[:-1], last_dim // 2, 2)
    return (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8)


DEFAULT_INPUT_GLOBAL_SCALE = 1.0  # placeholder; overridden by calibration

# FP4 E2M1 maximum representable value. Used to rescale activations so
# they fit inside the FP4 grid after the per-tensor scale divide.
_FP4_E2M1_MAX = 6.0


def compute_nvfp4_input_global_scale(activations: torch.Tensor) -> float:
    """Per-tensor input_global_scale from cached activations.

    Returns `max(|activations|) / 6.0` so that `a / input_global_scale`
    lies in [-6, 6] — the representable range of FP4 E2M1 for per-group
    quant downstream. Activations can be any shape; we flatten for the
    max.
    """
    max_abs = float(activations.detach().abs().max().item())
    if max_abs <= 0.0:
        return float(DEFAULT_INPUT_GLOBAL_SCALE)
    # Use reciprocal convention matching vLLM's CompressedTensorsW4A4Nvfp4
    # which interprets input_global_scale as a *reciprocal* scale factor
    # applied when computing activation-quant group scales: a_q = a * s.
    # So s = FP4_MAX / max_abs means scaled_a ∈ [-FP4_MAX, +FP4_MAX].
    return _FP4_E2M1_MAX / max_abs


# Module-level cache populated by main() when --activation-cache-dir is
# provided. `_quantize_2d`'s NVFP4 branch consults it by recipe-name
# when no explicit override is passed in. Keyed by the recipe name
# (post-profile.live_to_recipe_name remap). None means "not computed".
_INPUT_GLOBAL_SCALES: dict[str, float] | None = None

# Module-level raw-activation cache populated by main() when
# --activation-cache-dir is provided AND any of the activation-aware
# passes (--awq / --gptq / --act-weighted-round) is enabled. Keyed
# by recipe name; values are 2D `[N, in_features]` float32 tensors
# (lazily upcast from the on-disk bfloat16 for numerical stability
# during Hessian + per-channel stats). None means "not loaded".
_CACHED_ACTIVATIONS: object | None = None
_ACTIVATION_CACHE_FINGERPRINT: dict[str, object] | None = None


class _LazyActivationCache:
    """ActivationIndex-backed mapping with a dict-like `.get()`.

    Export only needs a Linear's calibration rows while quantizing that
    one Linear. Preloading every activation tensor as float32 keeps
    tens of GiB resident for the entire export and OOMs large MoE
    checkpoints before the sharded writer runs. Keep scale calibration
    eager, but make raw activation reads demand-driven.

    TODO(perf): this whole probe -> cost -> export activation flow needs
    a larger redesign. Thousands of tiny `.pt` activation files plus
    late whole-checkpoint materialization are avoidable; use per-layer
    activation bundles and streaming safetensors writes.
    """

    def __init__(self, index):
        self.index = index
        self.loads = 0

    def get(self, name: str):
        if name not in self.index:
            return None
        self.loads += 1
        return self.index.load(name).to(torch.float32)


def _resolve_perturbed_x_export_inputs(root: str | Path) -> tuple[Path, Path]:
    """Return (layer_config, activation_cache_dir) from an iteration output."""
    root = Path(root)
    layer_config = root / "final_layer_config.json"
    summary_path = root / "summary.json"
    cache_dir: Path | None = None
    if summary_path.is_file():
        with open(summary_path) as f:
            summary = json.load(f)
        if summary.get("final_layer_config"):
            layer_config = Path(summary["final_layer_config"])
            if not layer_config.is_absolute():
                layer_config = root / layer_config
        iterations = summary.get("iterations") or []
        if iterations:
            cache_info = iterations[-1].get("cache", {})
            cache_raw = cache_info.get("cache_dir")
            if cache_raw:
                cache_dir = Path(cache_raw)
                if not cache_dir.is_absolute():
                    cache_dir = root / cache_dir
    if cache_dir is None:
        caches = sorted(root.glob("activation_cache_iter_*"))
        if caches:
            cache_dir = caches[-1]
    if not layer_config.is_file():
        raise FileNotFoundError(
            f"perturbed-X layer config not found at {layer_config}"
        )
    if cache_dir is None or not cache_dir.is_dir():
        raise FileNotFoundError(
            f"perturbed-X activation cache not found under {root}"
        )
    return layer_config, cache_dir


class _LazyFisherDiagCache:
    """HDetailIndex-backed lazy cache for per-Linear Fisher diagonal.

    Mirrors `_LazyActivationCache` but loads `h_diag` tensors of shape
    `[out, in]` from the probe's per-Linear `.pt` blobs. Returns None
    when the requested name isn't in the index — caller (GPTQ wrapper)
    falls back to unweighted Hessian. Loads are demand-driven so the
    full Fisher cache (typically a few GB) doesn't sit resident."""

    def __init__(self, index):
        self.index = index
        self.loads = 0

    def get(self, name: str):
        if name not in self.index:
            return None
        self.loads += 1
        try:
            return self.index.load(name).to(torch.float32)
        except Exception:
            return None


def _activation_index_fingerprint(index, cache_dir: Path) -> dict[str, object]:
    """Cheap cache identity for export-cache invalidation.

    The layer export cache stores quantized tensors whose values depend
    on activation-cache contents. Hash names plus file size/mtime so
    changing the activation cache or pointing at a different cache dir
    invalidates stale layer_NNN.pt files without reading tensor bytes.
    """
    import hashlib
    import json as _json

    paths = getattr(index, "_paths", {})
    rows = []
    for name, path in sorted(paths.items()):
        st = path.stat()
        rows.append([name, path.name, st.st_size, st.st_mtime_ns])
    digest = hashlib.sha256(
        _json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    return {
        "path": str(cache_dir.resolve()),
        "n_files": len(rows),
        "hash": digest,
    }


def _production_cache_format_candidates(fmt: str) -> tuple[str, ...]:
    fmt_u = str(fmt).upper()
    if fmt_u == "NVFP4_CLIPPED":
        return ("NVFP4_CLIPPED",)
    if fmt_u == "MXFP8":
        return ("MXFP8", "MXFP8_E4M3")
    if fmt_u == "MXFP8_E4M3":
        return ("MXFP8_E4M3", "MXFP8")
    return (fmt_u,)


def _production_cache_name_candidates(name: str) -> tuple[str, ...]:
    names = [name]
    if name.endswith(".weight"):
        names.append(name[:-len(".weight")])
    if name.startswith("model.language_model."):
        names.append("model." + name[len("model.language_model."):])
    return tuple(dict.fromkeys(names))


def _production_cache_lookup_key(name: str, fmt: str):
    cache = _PRODUCTION_WEIGHT_CACHE
    if cache is None:
        return None
    if hasattr(cache, "resolve_key"):
        key = cache.resolve_key(name, fmt)
        if key is not None:
            return key
    weights = getattr(cache, "weights", {}) or {}
    for cand_name in _production_cache_name_candidates(name):
        for cand_fmt in _production_cache_format_candidates(fmt):
            key = (cand_name, cand_fmt)
            if key in weights:
                return key
    return None


def _load_production_cache_variant_map(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    with open(path) as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError("--production-cache-variant-map must contain a JSON object")
    raw = payload.get("chosen_cache_variants")
    if raw is None:
        numeric = payload.get("numeric_variants")
        if isinstance(numeric, dict):
            raw = numeric.get("chosen_cache_variants")
    if raw is None:
        raw = payload
    if not isinstance(raw, dict):
        raise ValueError(
            "--production-cache-variant-map must be a qname->cache-format map "
            "or a probe payload containing chosen_cache_variants"
        )
    out: dict[str, str] = {}
    for qname, fmt in raw.items():
        q = str(qname).strip()
        f = str(fmt).strip().upper()
        if not q or not f:
            continue
        out[q] = f
    return out


def _production_cache_expected_keys(
    assignment: dict[str, str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    keys: list[tuple[str, str]] = []
    missing: list[tuple[str, str]] = []
    for qname, fmt in assignment.items():
        cache_fmt = str(fmt).upper()
        if _canonical_export_format(cache_fmt) == "BF16":
            continue
        key = _production_cache_lookup_key(qname, cache_fmt)
        if key is None:
            missing.append((qname, cache_fmt))
        else:
            keys.append(key)
    return keys, missing


def _production_cache_fingerprint(
    cache,
    expected_keys: Sequence[tuple[str, str]],
) -> dict[str, object]:
    """Cheap identity for direct production-cache export.

    The direct path packs already-rendered GPTQ/scale-sweep weights. Bind the
    export layer cache to the backing shard names, mtimes, lever metadata, and
    activation-scale summary so a stale export cache cannot be reused across
    production-cache changes.
    """
    import hashlib
    import json as _json

    weights = getattr(cache, "weights", {}) or {}
    cache_dir = getattr(cache, "cache_dir", None)
    rows = []
    for key in sorted(set(expected_keys)):
        value = weights.get(key)
        if isinstance(value, torch.Tensor):
            rows.append([key[0], key[1], "tensor",
                         list(value.shape), str(value.dtype)])
            continue
        if value is None:
            rows.append([key[0], key[1], "missing"])
            continue
        path = Path(str(value))
        if cache_dir and not path.is_absolute():
            path = Path(cache_dir) / path
        try:
            st = path.stat()
            rows.append([key[0], key[1], path.name, st.st_size, st.st_mtime_ns])
        except OSError:
            rows.append([key[0], key[1], path.name, "missing"])
    act = getattr(cache, "activation_max_abs", None) or {}
    act_digest = hashlib.sha256(
        _json.dumps(act, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    metadata = dict(getattr(cache, "metadata", {}) or {})
    metadata_digest = hashlib.sha256(
        _json.dumps(
            metadata,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode()
    ).hexdigest()[:16]
    digest = hashlib.sha256(
        _json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    return {
        "path": str(Path(cache_dir).resolve()) if cache_dir else None,
        "n_entries": len(rows),
        "hash": digest,
        "activation_max_abs_hash": act_digest,
        "metadata_hash": metadata_digest,
        "halo": metadata.get("halo", {"mode": "off"}),
        "levers": dict(getattr(cache, "levers", {}) or {}),
    }


def _production_cache_scales(cache) -> dict[str, float]:
    activation_max_abs = getattr(cache, "activation_max_abs", None) or {}
    scales = {
        name: (6.0 / float(max_abs))
        for name, max_abs in activation_max_abs.items()
        if max_abs and float(max_abs) > 0.0
    }
    return _unify_input_global_scales_across_fused_siblings(scales)


def _production_cache_awq_scale(
    cache,
    name: str,
    *,
    width: int,
    device: torch.device,
) -> torch.Tensor | None:
    scales = getattr(cache, "awq_scales", None) or {}
    for cand in _production_cache_name_candidates(name):
        scale = scales.get(cand)
        if scale is None:
            continue
        if not isinstance(scale, torch.Tensor):
            try:
                scale = torch.as_tensor(scale)
            except Exception:
                continue
        if scale.numel() != int(width):
            continue
        return scale.to(device=device, dtype=torch.float32).clamp_min(1e-12)
    return None


def _production_cache_fold_scale_enabled(cache) -> bool:
    """Whether a production cache needs predecessor fold scales at export.

    AWQ and SmoothQuant both store their precomputed per-channel fold scales in
    `ProductionWeightCache.awq_scales`. The name is historical; export only
    cares that a norm-predecessor fold was solved and must be materialized.
    """
    if cache is None:
        return False
    if not bool(getattr(cache, "awq_scales", None)):
        return False
    levers = getattr(cache, "levers", {}) or {}
    return bool(levers.get("awq", False) or levers.get("smoothquant", False))


def _source_weight_shape_for_recipe(
    src_model: str,
    recipe_key: str,
) -> list[int] | None:
    idx_path = Path(src_model) / "model.safetensors.index.json"
    if not idx_path.exists():
        return None
    with open(idx_path) as f:
        weight_map = json.load(f).get("weight_map", {})
    candidates = [recipe_key + ".weight"]
    if recipe_key.startswith("model."):
        candidates.append(
            "model.language_model." + recipe_key[len("model."):] + ".weight"
        )
    for ckpt_key in dict.fromkeys(candidates):
        shard = weight_map.get(ckpt_key)
        if shard is None:
            continue
        from safetensors import safe_open
        with safe_open(str(Path(src_model) / shard), framework="pt") as sf:
            return list(sf.get_slice(ckpt_key).get_shape())
    return None


def _coerce_runtime_legal_assignment(
    src_model: str,
    assignment: dict[str, str],
) -> tuple[dict[str, str], list[tuple[str, list[int]]]]:
    """Adjust assignments that the target runtime cannot execute.

    vLLM's current FlashInfer MXFP8 linear kernel requires output
    dimension >= 128. Qwen3.6's GDN linear-attention in_proj_a/b shards can be
    96-wide; exporting those as MXFP8 produces a checkpoint that loads but
    fails on vLLM's profile run. BF16 is conservative for quality and keeps
    the runtime contract explicit.
    """
    out = dict(assignment)
    coerced: list[tuple[str, list[int]]] = []
    for qname, fmt in assignment.items():
        if _canonical_export_format(fmt) != "MXFP8":
            continue
        shape = _source_weight_shape_for_recipe(src_model, qname)
        if shape is None or len(shape) != 2:
            continue
        verdict = check_format_applicability(
            tuple(shape),
            "MXFP8",
            qname=qname,
            target_profile="research",
        )
        if not verdict.legal:
            out[qname] = "BF16"
            coerced.append((qname, shape))
    return out, coerced


def _allocator_target_profile_for_audit(profile) -> str | None:
    name = str(getattr(profile, "name", "") or "")
    if name in {"qwen3_5", "qwen3_5_dense", "qwen3"}:
        return "vllm_qwen3_5_packed_moe"
    return None


def _bf16_upgrade_audit(
    src_model: str,
    assignment: dict[str, str],
    bf16_passthrough: set[str],
    runtime_coerced: Sequence[tuple[str, list[int]]],
    profile,
) -> dict[str, object]:
    """Classify BF16 entries by immutability, runtime gates, or allocation.

    This is intentionally a manifest audit, not a policy change. It tells us
    which BF16 Linears are immutable/passthrough, which were forced by runtime
    format support, and which are real numerical/budget choices where enhanced
    MXFP8/FP8 may be worth trying next.
    """
    coerced = {name: shape for name, shape in runtime_coerced}
    target_profile = _allocator_target_profile_for_audit(profile)
    candidate_formats = ("MXFP8_E4M3", "MXFP8_E5M2", "FP8_E4M3", "FP8_E5M2")
    entries: list[dict[str, object]] = []
    counts: dict[str, int] = {}

    for qname, fmt in sorted(assignment.items()):
        if _canonical_export_format(fmt) != "BF16":
            continue
        shape = coerced.get(qname) or _source_weight_shape_for_recipe(src_model, qname)
        shape_tuple = tuple(shape) if shape is not None else None
        if qname in bf16_passthrough:
            reason = "passthrough_or_immutable"
        elif qname in coerced:
            reason = "runtime_coerced_from_mxfp8"
        else:
            verdicts: dict[str, dict[str, object]] = {}
            any_legal = False
            for cand_fmt in candidate_formats:
                if shape_tuple is None or len(shape_tuple) != 2:
                    verdicts[cand_fmt] = {
                        "legal": False,
                        "reason": "shape_unknown",
                        "detail": "",
                    }
                    continue
                verdict = check_format_applicability(
                    shape_tuple,
                    cand_fmt,
                    qname=qname,
                    target_profile=target_profile,
                )
                verdicts[cand_fmt] = {
                    "legal": bool(verdict.legal),
                    "reason": verdict.reason,
                    "detail": verdict.detail,
                }
                any_legal = any_legal or bool(verdict.legal)
            if not any_legal:
                reason = "no_vllm_supported_8bit_candidate"
            elif verdicts.get("MXFP8_E4M3", {}).get("legal"):
                reason = "allocator_selected_bf16_mxfp8_legal"
            else:
                reason = "allocator_selected_bf16_alternate_8bit_legal"
        counts[reason] = counts.get(reason, 0) + 1
        entry: dict[str, object] = {
            "name": qname,
            "reason": reason,
            "shape": list(shape) if shape is not None else None,
        }
        if reason.startswith("allocator_selected") or reason == "no_vllm_supported_8bit_candidate":
            verdicts = {}
            for cand_fmt in candidate_formats:
                if shape_tuple is None or len(shape_tuple) != 2:
                    verdicts[cand_fmt] = {"legal": False, "reason": "shape_unknown"}
                else:
                    verdict = check_format_applicability(
                        shape_tuple,
                        cand_fmt,
                        qname=qname,
                        target_profile=target_profile,
                    )
                    verdicts[cand_fmt] = {
                        "legal": bool(verdict.legal),
                        "reason": verdict.reason,
                        "detail": verdict.detail,
                    }
            entry["eight_bit_candidates"] = verdicts
        entries.append(entry)

    return {
        "counts": counts,
        "entries": entries,
        "target_profile": target_profile,
    }


def _production_cache_prefetch_assignment(
    assignment: dict[str, str],
    *,
    prefix: str | None = None,
) -> int:
    cache = _PRODUCTION_WEIGHT_CACHE
    if cache is None or not hasattr(cache, "prefetch"):
        return 0
    keys: list[tuple[str, str]] = []
    for qname, fmt in assignment.items():
        if prefix is not None and not (qname == prefix or qname.startswith(prefix + ".")):
            continue
        cache_fmt = str(fmt).upper()
        if _canonical_export_format(cache_fmt) == "BF16":
            continue
        key = _production_cache_lookup_key(qname, cache_fmt)
        if key is not None:
            keys.append(key)
    if not keys:
        return 0
    return int(cache.prefetch(keys, max_workers=_PRODUCTION_CACHE_PREFETCH_WORKERS))


def _pack_production_cached_2d(
    linear_name: str,
    fmt: str,
    *,
    nvfp4_global_real_override: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor] | None:
    """Pack a pre-rendered production weight for export.

    ProductionWeightCache stores dequantized weights after the production
    numerical passes. For export we only need to re-pack those weights into the
    native compressed-tensors layout; running GPTQ/scale-sweep again would
    measure a different artifact.
    """
    cache = _PRODUCTION_WEIGHT_CACHE
    if cache is None:
        return None
    cache_fmt = str(fmt).upper()
    fmt = _canonical_export_format(cache_fmt)
    key = _production_cache_lookup_key(linear_name, cache_fmt)
    if key is None:
        return None
    w = cache.get(key[0], key[1])
    if w is None:
        return None
    target_device = device or torch.device("cpu")
    awq_s = _production_cache_awq_scale(
        cache,
        key[0],
        width=int(w.shape[1]) if getattr(w, "dim", lambda: 0)() == 2 else 0,
        device=target_device,
    )
    if fmt == "NVFP4":
        w_work = w.to(device=target_device, dtype=torch.float32)
        if awq_s is not None:
            w_work = w_work * awq_s.unsqueeze(0)
        wp, ws, wg = quantize_dequantize_nvfp4(
            w_work,
            group_size=16,
            global_real_override=nvfp4_global_real_override,
        )
        input_scale = (
            _INPUT_GLOBAL_SCALES.get(linear_name) if _INPUT_GLOBAL_SCALES
            else None
        )
        if input_scale is None:
            input_scale = DEFAULT_INPUT_GLOBAL_SCALE
        return {
            "weight_packed": wp,
            "weight_scale": ws,
            "weight_global_scale": wg.reshape(1) if wg.dim() == 0 else wg,
            "input_global_scale": torch.tensor(
                [float(input_scale)], dtype=torch.float32, device=target_device,
            ),
        }
    if fmt == "MXFP8":
        # MXFP8 scale-sweep chooses explicit E8M0 group scales. The production
        # cache stores dequantized weights for KL/polish, not the uint8 scale
        # tensor. Repacking a dequantized tensor can legally choose a different
        # E8M0 scale when no value saturates the group, so when the activation
        # cache is available we recompute the MXFP8 render from source weights
        # through `_quantize_2d` instead of using the dequant cache directly.
        cache_levers = getattr(cache, "levers", {}) or {}
        if (
            bool(cache_levers.get("scale_sweep", False))
            and _CACHED_ACTIVATIONS is not None
            and awq_s is None
        ):
            return None
        w_work = w.to(device=target_device, dtype=torch.float32)
        if awq_s is not None:
            w_work = w_work * awq_s.unsqueeze(0)
        q, qs = quantize_dequantize_mxfp8(w_work, group_size=32)
        return {"weight": q, "weight_scale": qs}
    if fmt == "FP8_E4M3":
        w_work = w.to(device=target_device, dtype=torch.float32)
        if awq_s is not None:
            w_work = w_work * awq_s.unsqueeze(0)
        q, qs = quantize_dequantize_fp8_dynamic(w_work)
        return {"weight": q, "weight_scale": qs}
    if fmt == "BF16":
        return {"weight": w.to(device=target_device, dtype=torch.bfloat16)}
    return None

# Module-level flag bundle that controls which activation-aware
# passes run when `_quantize_2d` is invoked from main()'s streaming
# loop. Kept as module-level state (mirroring _INPUT_GLOBAL_SCALES)
# so we don't have to thread 3 boolean kwargs through every call
# site — unit tests pass the flags directly via kwargs.
_ACT_AWARE_FLAGS: dict[str, bool] = {
    "awq": False,
    "gptq": False,
    "awq_round": False,
    "scale_sweep": False,
}
_NVFP4_SCALE_RULE: str | None = None
_PRODUCTION_WEIGHT_CACHE = None
_PRODUCTION_CACHE_FINGERPRINT: dict[str, object] | None = None
_PRODUCTION_CACHE_PREFETCH_WORKERS = 4

# Proper-AWQ fold scales: maps target Linear recipe name -> float32 1D
# tensor `s[in_features]` that was folded into the predecessor RMSNorm
# γ and simultaneously multiplied into the target's weight IN-PLACE by
# `_awq_fold_layer_predecessors`. Populated per-layer by the streaming
# loop. The entry is only used downstream to DIVIDE the cached
# activations for GPTQ and activation-weighted rounding — at runtime
# vLLM will feed `a/s` into the Linear because γ already has 1/s folded
# in, so for any error-minimization pass that references cached
# activations, we must divide by `s` to match the runtime distribution.
# The weight path does not consult this dict: weights have already been
# pre-scaled in-place by the fold pass.
_AWQ_PROPER_SCALES: dict[str, torch.Tensor] = {}

# Targets whose predecessor is a non-linearity (softmax, silu*up, linear-
# attn recurrent state, etc.). Proper AWQ cannot fold into these, so AWQ
# leaves them unscaled. GPTQ / scale_sweep are independent and still run.
_AWQ_SKIP_LEAF_NAMES = frozenset({
    "o_proj",          # attention V->softmax@V->o_proj path
    "down_proj",       # silu(gate) * up nonlinear product
    "out_proj",        # DeltaNet internal recurrent state
})


# ---------------------------------------------------------------------------
# Activation-aware quantization passes (closed-form, no iterative search).
#
# All three reuse the probe's already-cached activations; none of them
# perform gradient-based optimization. Composed in the NVFP4 path of
# `_quantize_2d`:  AWQ rescale → per-group RTN → GPTQ error prop →
# activation-weighted rounding polish.
# ---------------------------------------------------------------------------
def _awq_channel_scale(activations: torch.Tensor, eps: float = 1e-4,
                       clamp_ratio: float = 10.0,
                       ) -> torch.Tensor:
    """Legacy activation-only AWQ scale kept for ablation compatibility.

    The production AWQ path no longer uses this fixed alpha=0.5 formula.
    `_awq_fold_layer_predecessors` now calls the AWQ-v2 output-MSE scale
    search in `prismaquant.awq`. Tests still exercise this helper because it
    documents the old behavior and provides a useful control.
    """
    return legacy_activation_awq_scale(
        activations,
        eps=eps,
        clamp_ratio=clamp_ratio,
    )


def _awq_rescale_weight(weight: torch.Tensor, activations: torch.Tensor
                        ) -> tuple[torch.Tensor, torch.Tensor]:
    """AWQ-style per-input-channel rescaling of a 2D `[out, in]` weight.

    APPROXIMATE AWQ: the true AWQ algorithm (Lin et al. 2023) folds the
    reciprocal per-channel scale `1/s[c]` into the PREVIOUS layer's
    output (usually a LayerNorm or a residual add), so the inference-
    time composition `Q(W*s) @ (x/s) ≈ Q(W*s) · (1/s) @ x = Q(W*s) / s @ x`
    recovers `W @ x` up to quant noise. We can't fold the reciprocal
    back through the network at export time without knowing the full
    graph.

    Instead: rescale `W * s` to bias the FP4 group-scale math toward
    high-activation channels (they get finer grid resolution because
    the per-group max-abs along the scaled input dim is dominated by
    the scaled-up channels), quantize in that space, then divide out
    `s` from the dequantized result before storage. Net effect: quant
    noise in the final stored weight is redistributed — high-activation
    channels get proportionally less noise per unit of activation
    energy, at the cost of more noise in low-activation channels
    (whose contribution to the output is dampened anyway).

    Returns `(W_scaled, s)` where `W_scaled = W * s[None, :]` is ready
    for group-quant and `s` is the per-input-channel scale the caller
    must divide out post-quant (`W_dq_final = W_dq_scaled / s`).
    """
    if weight.shape[1] != activations.shape[-1]:
        raise ValueError(
            f"AWQ rescale: weight.in={weight.shape[1]} ≠ "
            f"act.in={activations.shape[-1]}"
        )
    s = _awq_channel_scale(activations).to(weight.device)
    W_scaled = weight.to(torch.float32) * s.unsqueeze(0)
    return W_scaled, s


def _awq_joint_channel_scale(
    activations_list: list[torch.Tensor], eps: float = 1e-4,
    clamp_ratio: float = 10.0,
) -> torch.Tensor:
    """Legacy joint activation-only AWQ scale for older tests."""
    if not activations_list:
        raise ValueError("AWQ joint scale requires activations")
    combined = torch.cat(
        [a.detach().to(torch.float32).reshape(-1, a.shape[-1])
         for a in activations_list],
        dim=0,
    )
    return legacy_activation_awq_scale(
        combined,
        eps=eps,
        clamp_ratio=clamp_ratio,
    )


# ---------------------------------------------------------------------------
# Proper AWQ: fold reciprocal into predecessor (RMSNorm γ) with weight
# pre-scaling of EVERY reader of that γ. This is the only way to preserve
# the math invariant across mixed-format readers and packed-expert tensors.
#
# Invariant (per γ we fold):
#   γ_new := γ / s
#   For every reader M of γ:   M.W_new[:, in] := M.W[:, in] * s[in]
# then at runtime:    M(γ_new · x) = M.W_new · (γ/s · x) = (M.W * s) · (γ/s · x)
#                   = M.W · γ · x  =  M_original(γ · x)           (identity)
#
# The scale `s` is computed from the NVFP4 readers' cached activations
# (those are the readers we want to minimize quant error for). But the
# fold applies to ALL readers — NVFP4, MXFP8, BF16, packed experts.
# Missing this for any reader breaks the identity: γ feeds `x/s` but the
# reader still uses `W`, producing `(γ/s·x) · W` ≠ `γ·x · W`.
# ---------------------------------------------------------------------------

# Maps a layer-relative submodule path (or packed-expert param name) to
# the name of its predecessor RMSNorm on the decoder layer. Readers
# whose predecessor is nonlinear ("skip") do NOT participate in AWQ —
# neither the γ nor the reader's weight are touched.
#
# The mapping is indexed by LEAF NAME (last dotted segment) because both
# dense Linears and packed-expert param names share a flat leaf-name
# space at their respective containers. Submodule-path prefixes are used
# to disambiguate (e.g. `self_attn.q_proj` vs a hypothetical top-level
# `q_proj`).
_AWQ_PREDECESSOR_KIND: dict[str, str] = {
    # Full-attention path.
    "q_proj": "input_layernorm",
    "k_proj": "input_layernorm",
    "v_proj": "input_layernorm",
    "o_proj": "skip",
    # Linear-attention (DeltaNet) path.
    "in_proj_qkv": "input_layernorm",
    "in_proj_z": "input_layernorm",
    "in_proj_a": "input_layernorm",
    "in_proj_b": "input_layernorm",
    "out_proj": "skip",
    # MLP path (dense, shared_expert, and packed-expert readers that
    # sit directly on `post_attention_layernorm(hidden)` — gate_proj /
    # up_proj / gate_up_proj / w1 / w3 all read the LN output).
    "gate_proj": "post_attention_layernorm",
    "up_proj": "post_attention_layernorm",
    "gate_up_proj": "post_attention_layernorm",
    "w1": "post_attention_layernorm",
    "w3": "post_attention_layernorm",
    # MoE router — also reads directly from post_attention_layernorm.
    # Qwen variants call it `gate`, Gemma/Mixtral call it `router`,
    # DeepSeek calls it `router.classifier`. We catch the common leaf
    # names here; `_awq_discover_layer_readers` adds a positional
    # check so other aliases still fold correctly.
    "gate": "post_attention_layernorm",
    "router": "post_attention_layernorm",
    # Nonlinear predecessors — do not fold.
    "down_proj": "skip",
    "w2": "skip",
}

# Packed-expert param names that read from `post_attention_layernorm`
# (i.e. their input dim is the LN output dim) vs those that don't.
_PACKED_READERS_OF_POST_LN = frozenset({
    "gate_proj", "up_proj", "gate_up_proj", "w1", "w3",
})

_AWQ_SEARCH_FORMATS = frozenset({"NVFP4", "MXFP8", "MXFP8_E4M3", "FP8_E4M3"})


def _awq_format_group_size(fmt: str) -> int:
    fmt = _canonical_export_format(fmt)
    if fmt == "NVFP4":
        return 16
    if fmt == "MXFP8":
        return 32
    return 0


def _dequantize_export_2d(result: dict[str, torch.Tensor], fmt: str) -> torch.Tensor:
    fmt = _canonical_export_format(fmt)
    if fmt == "NVFP4":
        return result["_w_dq"].to(torch.float32)
    if fmt == "MXFP8":
        if "weight" not in result or "weight_scale" not in result:
            raise ValueError("MXFP8 result missing weight/weight_scale")
        return _mxfp8_dequantize_grouped(
            result["weight"].reshape(
                result["weight"].shape[0],
                result["weight"].shape[1] // 32,
                32,
            ),
            result["weight_scale"],
        ).reshape(result["weight"].shape).to(torch.float32)
    if fmt == "FP8_E4M3":
        if "weight" not in result or "weight_scale" not in result:
            raise ValueError("FP8 result missing weight/weight_scale")
        return result["weight"].to(torch.float32) * result["weight_scale"].to(torch.float32)
    raise ValueError(f"AWQ renderer does not support format {fmt!r}")


def _render_awq_scaled_2d(
    weight_scaled: torch.Tensor,
    activations_scaled: torch.Tensor,
    fmt: str,
    *,
    linear_name: str,
    nvfp4_global_real_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Render a scaled AWQ candidate and return dequantized scaled weights."""
    fmt = _canonical_export_format(fmt)
    if fmt not in {"NVFP4", "MXFP8", "FP8_E4M3"}:
        raise ValueError(f"AWQ scaled render unsupported for {fmt}")
    prev_flags = dict(_ACT_AWARE_FLAGS)
    try:
        _ACT_AWARE_FLAGS["awq"] = False
        result = _quantize_2d(
            weight_scaled,
            fmt,
            linear_name=linear_name,
            nvfp4_global_real_override=nvfp4_global_real_override,
            cached_activations=activations_scaled,
            awq_enabled=False,
            gptq_enabled=bool(prev_flags.get("gptq", False)),
            awq_round_enabled=bool(prev_flags.get("awq_round", False)),
            scale_sweep_enabled=bool(prev_flags.get("scale_sweep", False)),
            compute_only=(fmt == "NVFP4"),
        )
    finally:
        _ACT_AWARE_FLAGS.clear()
        _ACT_AWARE_FLAGS.update(prev_flags)
    return _dequantize_export_2d(result, fmt)


def _awq_discover_layer_readers(
    layer_mod: "nn.Module",
) -> dict["nn.Module", list[dict]]:
    """Enumerate every reader of every RMSNorm predecessor in the layer.

    Returns a dict mapping each predecessor module (γ-holder) to a list
    of reader records. Each reader record is one of:

      linear reader:
        {"kind": "linear", "sub_name": "self_attn.q_proj",
         "leaf": "q_proj", "mod": <nn.Linear>, "in_features": int}

      packed-expert reader:
        {"kind": "packed", "sub_name": "mlp.experts", "leaf": "gate_proj",
         "mod": <ExpertsModule>, "param_name": "gate_proj",
         "in_features": int}

    All modules that read the γ are included — regardless of their
    assigned format (NVFP4 / MXFP8 / BF16). The caller decides which
    readers contribute ACTIVATIONS (NVFP4 only) to compute the scale,
    but every reader is still weight-scaled by that scale.

    Predecessors whose kind is "skip" (post-nonlinearity readers like
    o_proj, down_proj) are excluded: those are not in the returned dict
    because there's no γ we can fold into on that path.
    """
    buckets: dict["nn.Module", list[dict]] = defaultdict(list)
    # First pass: nn.Linear readers.
    for sub_name, mod in layer_mod.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = sub_name.rsplit(".", 1)[-1]
        kind = _AWQ_PREDECESSOR_KIND.get(leaf)
        if kind is None or kind == "skip":
            continue
        try:
            pred_mod = layer_mod.get_submodule(kind)
        except AttributeError:
            continue
        if getattr(pred_mod, "weight", None) is None:
            continue
        buckets[pred_mod].append({
            "kind": "linear",
            "sub_name": sub_name,
            "leaf": leaf,
            "mod": mod,
            "in_features": int(mod.weight.shape[1]),
        })
    # Second pass: packed-experts readers. Params whose in-dim is the
    # post_attention_layernorm output participate; params after a
    # nonlinearity (down_proj / w2) are skipped.
    for sub_name, mod in layer_mod.named_modules():
        if not _is_packed_experts_module(mod):
            continue
        try:
            post_ln = layer_mod.get_submodule("post_attention_layernorm")
        except AttributeError:
            continue
        if getattr(post_ln, "weight", None) is None:
            continue
        for pn in _packed_experts_param_names(mod):
            if pn not in _PACKED_READERS_OF_POST_LN:
                continue
            p = getattr(mod, pn)
            if p.dim() != 3:
                continue
            in_features = int(p.shape[2])
            # Sanity: the γ we're about to fold into has dim matching the
            # reader's input dim. If not, skip this reader — folding would
            # corrupt. This guards against exotic layouts (e.g. gate_up_proj
            # shaped [E, 2*hidden, in] where in != hidden).
            if int(post_ln.weight.shape[-1]) != in_features:
                continue
            buckets[post_ln].append({
                "kind": "packed",
                "sub_name": sub_name,
                "leaf": pn,
                "mod": mod,
                "param_name": pn,
                "in_features": in_features,
            })
    return buckets


def _awq_fold_layer_predecessors(
    layer_mod: "nn.Module",
    layer_qname: str,
    assignment: dict[str, str],
    profile,
    activation_lookup: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Apply the proper-AWQ fold pass in-place on one resident decoder
    layer.

    Invariant established per predecessor γ:
        γ      ← γ / s
        M.W    ← M.W * s  (for every reader M of γ — Linear or packed)

    For each predecessor γ we:
      1. Enumerate every reader (all formats: NVFP4, MXFP8, BF16, packed
         experts). The `_awq_discover_layer_readers` helper finds them.
      2. Search the joint scale `s` over quantized readers that have cached
         activations, using real rendered-weight output MSE. NVFP4, MXFP8, and
         FP8_E4M3 readers can contribute; BF16 readers do not affect the score
         but are still scaled so the identity holds.
      3. If no quantized reader has cached activations, skip this γ entirely.
      4. Fold `γ /= s` once, and multiply every reader's weight by `s`
         on the input dim in-place. For nn.Linear, scale `.weight.data`
         on columns (dim 1). For packed experts, scale the 3D param
         `.data` on dim 2 (`[E, out, in]`).

    Returns `{recipe_key -> s}` for every quantized LINEAR reader. This dict is
    used downstream by `_quantize_2d` to divide cached activations by `s` when
    running GPTQ / activation-weighted scale search: at runtime the reader sees
    `a/s`, so local objectives must match.
    """
    readers_by_pred = _awq_discover_layer_readers(layer_mod)
    if not readers_by_pred:
        return {}

    per_target_scale: dict[str, torch.Tensor] = {}
    for pred_mod, readers in readers_by_pred.items():
        quantized_readers: list[dict] = []
        targets: list[AwqSearchTarget] = []
        for r in readers:
            # Build full qname. For Linear readers, sub_name already
            # ends in the leaf (e.g. `self_attn.q_proj`). For packed
            # experts, sub_name is the experts module (`mlp.experts`)
            # and the param_name is the suffix (`gate_proj`).
            if layer_qname:
                full = f"{layer_qname}.{r['sub_name']}"
            else:
                full = r["sub_name"]
            if r["kind"] == "packed":
                full = f"{full}.{r['param_name']}"
            recipe_key = profile.live_to_recipe_name(full)
            r["recipe_key"] = recipe_key
            r["full"] = full
            fmt = _canonical_export_format(assignment.get(recipe_key, "BF16"))
            r["fmt"] = fmt
            if fmt not in _AWQ_SEARCH_FORMATS:
                continue
            if r["kind"] != "linear":
                # Packed-expert activations are keyed by the experts
                # module qname (not per-param), and the recipe key for
                # the param itself doesn't match that cache key. Skip
                # packed experts in the scale computation; they still
                # get scaled below.
                quantized_readers.append(r)
                continue
            acts = activation_lookup.get(recipe_key)
            if acts is None:
                quantized_readers.append(r)
                continue
            lin_mod: nn.Linear = r["mod"]
            targets.append(AwqSearchTarget(
                name=recipe_key,
                fmt=fmt,
                weight=lin_mod.weight.detach().to(device=device, dtype=torch.float32),
                activations=acts.to(device=device, dtype=torch.float32),
                group_size=_awq_format_group_size(fmt),
            ))
            quantized_readers.append(r)

        if not targets:
            # No quantized Linear with cached activations reads this γ.
            continue

        # Sanity-check dim agreement across readers. All target activations
        # have `a.shape[-1] == in_features`. All other readers
        # must agree on in_features (because they all read the same γ).
        in_features = targets[0].activations.shape[-1]
        for r in readers:
            if r["in_features"] != in_features:
                raise RuntimeError(
                    f"[awq-fold] inconsistent in_features in layer "
                    f"{layer_qname!r}: γ at {type(pred_mod).__name__} "
                    f"feeds reader {r['sub_name']!r}.{r['leaf']} "
                    f"(in={r['in_features']}) but AWQ target has "
                    f"in={in_features}. Aborting — fold would corrupt.")

        def _render_target(idx, w_scaled, a_scaled, scale):
            target = targets[idx]
            return _render_awq_scaled_2d(
                w_scaled,
                a_scaled,
                target.fmt,
                linear_name=target.name,
            )

        from prismaquant.awq import DEFAULT_AWQ_MIN_GAIN

        try:
            search = search_awq_scale(
                targets,
                _render_target,
                n_grid=int(os.environ.get("PRISMAQUANT_AWQ_GRID", "20")),
                duo_scaling=os.environ.get("PRISMAQUANT_AWQ_DUO", "1")
                not in {"0", "false", "False", "no", "NO"},
                clamp_ratio=float(os.environ.get("PRISMAQUANT_AWQ_CLAMP", "10.0")),
                min_gain=float(os.environ.get(
                    "PRISMAQUANT_AWQ_MIN_GAIN",
                    str(DEFAULT_AWQ_MIN_GAIN),
                )),
            )
            s = search.scale.to(device)
        except Exception as exc:
            if os.environ.get("PRISMAQUANT_AWQ_STRICT", "0") not in {
                "0", "", "false", "False", "no", "NO",
            }:
                raise
            print(
                f"[awq-fold] layer {layer_qname}: search failed for "
                f"{len(targets)} targets ({exc}); skipping fold",
                flush=True,
            )
            continue
        s_safe = s.clamp_min(1e-12)

        # 1) Fold γ /= s (in-place on the layer-resident RMSNorm).
        gamma = pred_mod.weight
        g = gamma.detach().to(torch.float32).to(device)
        g_folded = g / s_safe
        gamma.data.copy_(g_folded.to(device=gamma.device, dtype=gamma.dtype))

        # 2) Scale every reader's weight on the input dim. In-place on
        # the resident weight storage. Both nn.Linear (2D) and packed
        # experts (3D [E, out, in]) receive the same logical update.
        for r in readers:
            if r["kind"] == "linear":
                lin_mod: nn.Linear = r["mod"]
                w = lin_mod.weight
                w_scaled = (w.detach().to(torch.float32).to(device)
                            * s.unsqueeze(0))
                w.data.copy_(w_scaled.to(device=w.device, dtype=w.dtype))
            elif r["kind"] == "packed":
                experts_mod = r["mod"]
                pn = r["param_name"]
                param = getattr(experts_mod, pn)
                # Scale on the in dim (index 2). Broadcast to [E, out, in].
                p_scaled = (param.detach().to(torch.float32).to(device)
                            * s.reshape(1, 1, -1))
                param.data.copy_(
                    p_scaled.to(device=param.device, dtype=param.dtype))
            else:
                raise RuntimeError(f"unknown reader kind: {r['kind']!r}")

        # 3) Report scale for each quantized LINEAR reader so `_quantize_2d`
        # can divide cached activations by `s` for GPTQ / scale-sweep.
        # Packed experts don't have per-param cached activations (they
        # share a single `experts`-module cache under a different key),
        # so emitting a scale for them would mislead `_quantize_2d`'s
        # lookup. The weight is already pre-scaled via the in-place
        # fold; when the packed path runs downstream it just quantizes
        # the scaled weights directly.
        for r in quantized_readers:
            if r["kind"] == "linear":
                per_target_scale[r["recipe_key"]] = s

    return per_target_scale


def _awq_fold_layer_precomputed_scales(
    layer_mod: "nn.Module",
    layer_qname: str,
    assignment: dict[str, str],
    profile,
    scale_lookup: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Apply AWQ folds from scales precomputed by ProductionWeightCache."""
    readers_by_pred = _awq_discover_layer_readers(layer_mod)
    if not readers_by_pred:
        return {}

    per_target_scale: dict[str, torch.Tensor] = {}
    for pred_mod, readers in readers_by_pred.items():
        chosen: torch.Tensor | None = None
        quantized_readers: list[dict] = []
        for r in readers:
            full = f"{layer_qname}.{r['sub_name']}" if layer_qname else r["sub_name"]
            if r["kind"] == "packed":
                full = f"{full}.{r['param_name']}"
            recipe_key = profile.live_to_recipe_name(full)
            r["recipe_key"] = recipe_key
            fmt = _canonical_export_format(assignment.get(recipe_key, "BF16"))
            if fmt not in _AWQ_SEARCH_FORMATS:
                continue
            scale = scale_lookup.get(recipe_key)
            if scale is None:
                continue
            if scale.numel() != int(r["in_features"]):
                raise RuntimeError(
                    f"[awq-fold] precomputed scale width {scale.numel()} "
                    f"does not match {recipe_key} in_features={r['in_features']}"
                )
            scale = scale.to(device=device, dtype=torch.float32).clamp_min(1e-12)
            if chosen is None:
                chosen = scale
            elif not torch.allclose(chosen, scale, rtol=1e-4, atol=1e-6):
                raise RuntimeError(
                    f"[awq-fold] inconsistent precomputed scales under "
                    f"{layer_qname}: {recipe_key} differs from sibling scale"
                )
            quantized_readers.append(r)
        if chosen is None:
            continue

        in_features = int(chosen.numel())
        for r in readers:
            if r["in_features"] != in_features:
                raise RuntimeError(
                    f"[awq-fold] inconsistent in_features in layer "
                    f"{layer_qname!r}: reader {r['sub_name']!r}.{r['leaf']} "
                    f"has {r['in_features']} but AWQ scale has {in_features}"
                )

        gamma = pred_mod.weight
        g = gamma.detach().to(torch.float32).to(device)
        gamma.data.copy_((g / chosen).to(device=gamma.device, dtype=gamma.dtype))
        for r in readers:
            if r["kind"] == "linear":
                w = r["mod"].weight
                w_scaled = w.detach().to(torch.float32).to(device) * chosen.unsqueeze(0)
                w.data.copy_(w_scaled.to(device=w.device, dtype=w.dtype))
            elif r["kind"] == "packed":
                param = getattr(r["mod"], r["param_name"])
                p_scaled = (
                    param.detach().to(torch.float32).to(device)
                    * chosen.reshape(1, 1, -1)
                )
                param.data.copy_(p_scaled.to(device=param.device, dtype=param.dtype))

        for r in quantized_readers:
            if r["kind"] == "linear":
                per_target_scale[r["recipe_key"]] = chosen

    return per_target_scale


def _gptq_obs_rounding_nvfp4(
    weight: torch.Tensor, activations: torch.Tensor,
    group_size: int = 16, damp: float = 0.01,
    global_real_override: torch.Tensor | None = None,
    clip_threshold: float | None = None,
    clip_rescale: str | None = None,
    fisher_row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """GPTQ one-shot OBS rounding for NVFP4 weights.

    Standard GPTQ (Frantar et al. 2022): build the activation covariance
    `H = X^T X + λ·diag(H)`, invert via Cholesky, then round columns in
    blocks (group_size=16 matching NVFP4's group structure). Error from
    each block's quant is propagated to the remaining columns via
    `H_inv`, which is the closed-form OBS update for least-squares loss
    `||W - W_q||_H^2`.

    Returns the dequantized, error-propagated weight `[out, in]`
    (float32). The caller still runs NVFP4 packing on this tensor to
    produce on-disk storage — the bits end up the same as if we had
    quantized `weight` directly but with a smaller output-space error.

    `damp = 0.01` adds `0.01·mean(diag(H))` to `diag(H)` for Cholesky
    stability. `global_real_override` threads through for fused-sibling
    consistency (same semantics as `quantize_dequantize_nvfp4`).
    """
    W = weight.to(torch.float32).clone()
    rows, cols = W.shape
    if cols % group_size != 0:
        raise ValueError(f"GPTQ requires group_size={group_size} ∤ {cols}")

    # #42: per-token activation clipping to reduce Hessian condition
    # number. PRISMAQUANT_ACT_CLIP_QUANTILE in (0,1) clamps each token's
    # activations to ±|q-th percentile| of |x|. 0.999 removes ~4 extreme
    # outliers per 4k-dim row; condition number drops materially with
    # near-zero impact on bulk distribution. Set "0" or out-of-range to
    # disable. The same clipped matrix is used by local gates/sweeps so
    # those gates score the objective the candidate was optimized under.
    X = _activation_matrix_for_gptq(
        activations,
        cols,
        device=W.device,
        clip_threshold=clip_threshold,
        clip_rescale=clip_rescale,
        row_weights=fisher_row_weights,
    )
    # H = X^T X; guard against near-zero diagonal (dead channels).
    H = X.t() @ X                                         # [in, in]
    diag_mean = torch.diagonal(H).mean().clamp_min(1e-12)
    H.diagonal().add_(damp * diag_mean)

    # Dead-channel handling (standard GPTQ trick): columns with zero
    # diagonal get set to identity-like so the Cholesky succeeds, and
    # we zero those weight columns.
    dead = torch.diagonal(H) <= 0
    if dead.any():
        H[dead, dead] = 1.0
        W[:, dead] = 0.0

    # Compute Cholesky + inverse. We follow the GPTQ paper's trick of
    # computing an upper-triangular inverse (`torch.cholesky_inverse`
    # then Cholesky again) so the column-wise update becomes a simple
    # multiplication by an upper-triangular factor.
    try:
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        # Upper-triangular factor U such that U^T U = Hinv (GPTQ uses U
        # directly for the column updates).
        U = torch.linalg.cholesky(Hinv, upper=True)
    except Exception:
        # Fall back to RTN if the Cholesky numerically fails (rare:
        # extreme activation degeneracy).  Returning the original weight
        # here is not a valid NVFP4 render in compute_only/cache paths and
        # can make downstream local-MSE gates see an impossible zero error.
        return _rtn_dequant_nvfp4(
            weight,
            group_size=group_size,
            global_real_override=global_real_override,
        )

    # Target NVFP4 grid. Pre-compute the per-tensor global_real so the
    # per-block quantization uses the same outer scale as the final
    # on-disk packing (otherwise error propagation would be under an
    # inconsistent scale). This mirrors quantize_dequantize_nvfp4.
    if global_real_override is not None:
        global_real = global_real_override.to(weight.device).clamp_min(1e-12).float()
    else:
        grouped_full = W.reshape(rows, cols // group_size, group_size)
        s_g_real_full = _select_nvfp4_group_scales(grouped_full)
        global_real = (s_g_real_full.amax() / FP8_E4M3_MAX).clamp_min(1e-12)

    cb = _nvfp4_codebook(W.device, dtype=torch.float32)   # [8] abs values
    # Build signed grid once: the 16 possible FP4 values.
    signed_grid = torch.cat([cb, -cb[1:]]).to(W.device)   # dedup 0

    for block_start in range(0, cols, group_size):
        block_end = min(block_start + group_size, cols)
        block = W[:, block_start:block_end]                # [rows, group_size]

        # Per-block RTN to NVFP4: per-row max within this block gives
        # the per-group scale (matching quantize_dequantize_nvfp4).
        s_g_real = _select_nvfp4_group_scales(block).unsqueeze(-1)
        # fp8 per-group scale in the [0, 448] range after /global_real.
        fp8_scale_real = (s_g_real / global_real).clamp(0, FP8_E4M3_MAX)
        # Effective per-element scale = fp8_scale_real * global_real.
        eff_scale = (fp8_scale_real * global_real).clamp_min(1e-12)
        in_grid = block / eff_scale                        # scaled into [-6, 6]
        in_grid = in_grid.clamp(-NVFP4_MAX, NVFP4_MAX)
        fp4_idx = _round_to_codebook(in_grid)              # [rows, group_size]
        # Decode to value (signed codebook).
        abs_idx = fp4_idx & 0x7
        sign = -((fp4_idx >> 3).to(torch.float32) * 2 - 1)
        q_vals = sign * cb[abs_idx]                        # [rows, group_size]
        block_dq = q_vals * eff_scale                      # [rows, group_size]
        block_err = block - block_dq                       # [rows, group_size]

        # Propagate error to the remaining columns. Using the
        # upper-triangular factor U (Hinv = U^T U), the closed-form
        # update from GPTQ's paper (eq. 5) is:
        #   W[:, j+1:] -= (err / U[j,j]) · U[j, j+1:]
        # applied one column at a time within the block. Because we
        # quantize the whole block at once, the within-block error
        # propagation is skipped — the block's per-group scale is
        # already set, so per-column updates within the block would
        # re-trigger quantization.  The between-block propagation
        # handles inter-group error.
        if block_end < cols:
            # Treat each column's error as propagating with its own
            # diagonal divisor U[j,j], then dot with the row slice.
            # Batched: err_block / diag(U[block]) @ U[block, rest]
            U_block_diag = torch.diagonal(U)[block_start:block_end].clamp_min(1e-12)
            U_offdiag = U[block_start:block_end, block_end:]   # [gs, rest]
            prop = (block_err / U_block_diag.unsqueeze(0)) @ U_offdiag  # [rows, rest]
            W[:, block_end:] = W[:, block_end:] - prop

        W[:, block_start:block_end] = block_dq

    return W


def _gptq_obs_rounding_nvfp4_swept(
    weight: torch.Tensor, activations: torch.Tensor,
    group_size: int = 16,
    global_real_override: torch.Tensor | None = None,
    damp_candidates: tuple[float, ...] = (0.001, 0.005, 0.01, 0.05, 0.1),
    clip_threshold: float | None = None,
    clip_rescale: str | None = None,
    fisher_row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-Linear GPTQ damping sweep.

    For each candidate damping value, run the standard
    `_gptq_obs_rounding_nvfp4` and measure the Hessian-weighted
    reconstruction error `tr((W − W_q)^T H (W − W_q))`. Return the
    rounded weight from the candidate with the smallest error.

    Cost: ~|candidates|× the unswept call (Cholesky+propagation
    repeats per candidate). Memory: `H` is recomputed each pass; we
    keep only the best `W_q` so far. For the typical 5-candidate
    sweep on a 4k×4k Linear, total wallclock ≈ 5× single-damp.

    Quality: typically 0.02–0.05 PPL gain on Llama-class models
    because the optimal damping varies by Linear (attention out-proj
    likes higher damp; MLP gate/up like lower).

    Caller convention matches `_gptq_obs_rounding_nvfp4`. When the
    Cholesky fallback fires (degenerate H), we return the best
    successful pass; if all fail, we return the unswept fallback.
    """
    W_orig = weight.to(torch.float32)
    X = _activation_matrix_for_gptq(
        activations,
        weight.shape[1],
        device=weight.device,
        clip_threshold=clip_threshold,
        clip_rescale=clip_rescale,
        row_weights=fisher_row_weights,
    )
    H_full = X.t() @ X  # [in, in], shared evaluator

    best_w = None
    best_err = float("inf")
    for damp in damp_candidates:
        try:
            w_q = _gptq_obs_rounding_nvfp4(
                weight, activations, group_size=group_size,
                damp=damp, global_real_override=global_real_override,
                clip_threshold=clip_threshold,
                clip_rescale=clip_rescale,
                fisher_row_weights=fisher_row_weights,
            )
        except Exception:
            continue
        # Hessian-weighted reconstruction error (no damp injected here —
        # we want raw H for fair comparison across candidates).
        diff = W_orig - w_q.to(torch.float32)
        err = float(torch.einsum("oi,ij,oj->", diff, H_full, diff))
        if err < best_err:
            best_err = err
            best_w = w_q
    if best_w is None:
        return _rtn_dequant_nvfp4(
            W_orig,
            group_size=group_size,
            global_real_override=global_real_override,
        )
    return best_w


def _activation_weighted_round_nvfp4(
    weight: torch.Tensor, activations: torch.Tensor,
    group_size: int = 16,
    global_real_override: torch.Tensor | None = None,
    clip_threshold: float | None = None,
    clip_rescale: str | None = None,
    fisher_row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """For each weight, pick the NVFP4 grid neighbor (above or below)
    that minimizes per-column `|Δw|² · E[|a|²]`.

    Closed-form, no iteration: evaluate both rounding choices, keep
    the one with lower activation-weighted squared error per column.
    Returns dequantized weight `[out, in]` (float32) — caller still
    runs the NVFP4 packer on it, and because each weight lands on a
    valid grid point, the packed result matches this dequantized
    tensor bit-for-bit.
    """
    W = weight.to(torch.float32).contiguous()
    rows, cols = W.shape
    if cols % group_size != 0:
        raise ValueError(f"act-round requires group_size={group_size} ∤ {cols}")

    if clip_threshold is not None and clip_threshold > 0.0:
        a = _activation_matrix_for_gptq(
            activations,
            cols,
            device=W.device,
            clip_threshold=clip_threshold,
            clip_rescale=clip_rescale,
            row_weights=fisher_row_weights,
        )
    else:
        a = _activation_matrix_for_gptq(
            activations,
            cols,
            device=W.device,
            clip_quantile=0.0,
            row_weights=fisher_row_weights,
        )
    # Per-input-channel importance = E[a^2]. Clamp to avoid degenerate
    # channels (all-zero activations) making rounding indifferent.
    col_importance = a.pow(2).mean(dim=0).clamp_min(1e-12)     # [in]

    # Compute per-tensor outer scale consistently with
    # quantize_dequantize_nvfp4.
    grouped = W.reshape(rows, cols // group_size, group_size)
    s_g_real = _select_nvfp4_group_scales(grouped)
    if global_real_override is not None:
        global_real = global_real_override.to(W.device).clamp_min(1e-12).float()
    else:
        global_real = (s_g_real.amax() / FP8_E4M3_MAX).clamp_min(1e-12)
    fp8_scale_real = (s_g_real / global_real).clamp(0, FP8_E4M3_MAX)
    eff_scale = (fp8_scale_real * global_real).unsqueeze(-1).clamp_min(1e-12)
    # Scale into grid.
    in_grid = grouped / eff_scale                                # [rows, n_g, gs]

    cb = _nvfp4_codebook(W.device, dtype=torch.float32)          # [8]
    abs_x = in_grid.abs()
    idx = torch.bucketize(abs_x, cb)
    idx_lo = (idx - 1).clamp_min(0).clamp_max(cb.numel() - 1)
    idx_hi = idx.clamp_max(cb.numel() - 1)
    lo_v = cb[idx_lo]
    hi_v = cb[idx_hi]
    sign = torch.where(in_grid >= 0, 1.0, -1.0)
    neigh_lo = sign * lo_v
    neigh_hi = sign * hi_v
    # Deltas in grid space. Convert to weight space by multiplying
    # eff_scale. That preserves the per-column importance weighting
    # on real Δw² (what actually enters the output-space error).
    delta_lo = (neigh_lo - in_grid) * eff_scale                  # [rows, n_g, gs]
    delta_hi = (neigh_hi - in_grid) * eff_scale
    # col_importance broadcast: [cols] → [1, n_g, gs]
    col_imp = col_importance.reshape(1, cols // group_size, group_size)
    err_lo = delta_lo.pow(2) * col_imp
    err_hi = delta_hi.pow(2) * col_imp
    pick_hi = err_hi < err_lo
    chosen = torch.where(pick_hi, neigh_hi, neigh_lo)            # [rows, n_g, gs]

    W_dq = (chosen * eff_scale).reshape(rows, cols)
    return W_dq


def _scale_sweep_nvfp4(
    weight: torch.Tensor, activations: torch.Tensor,
    group_size: int = 16,
    global_real_override: torch.Tensor | None = None,
    grid: int = 32,
    span: tuple[float, float] = (0.5, 1.5),
    reference_weight: torch.Tensor | None = None,
    clip_threshold: float | None = None,
    clip_rescale: str | None = None,
    fisher_row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-group joint (scale, rounding) closed-form polish.

    For each NVFP4 group, sweep `grid` candidate scales spanning
    `[span[0]·s0, span[1]·s0]`, where s0 is the default max-abs scale
    derived from the pre-pass weight. For each candidate scale, run RTN
    on the NVFP4 codebook and compute the activation-weighted MSE
    `sum_j a_j²·(w_orig,j - w_q,j)²` against the ORIGINAL (pre-pass)
    weight. Keep the configuration minimizing MSE per group, with an
    improve-or-keep gate against whatever `weight` is coming in (which
    may already be post-GPTQ / post-awq_round).

    `reference_weight`: the pre-pass (float32) weight used to measure
    MSE. Defaults to `weight` (the post-pass state) when not supplied
    — in that case the gate degenerates to "improve over no-op" which
    is not useful. Callers who want the gate to work should pass the
    original weight explicitly.

    Closed-form analog of AutoRound's SGD on per-weight V offsets:
    AutoRound searches a continuous relaxation; we enumerate the
    discrete scale dimension directly. Per-weight rounding at each
    scale is RTN (optimal conditional on the scale).

    Output is a dequantized tensor on valid NVFP4 grid points under the
    new per-group scales. The downstream packer re-derives fp8_scale
    through the active NVFP4 scale rule; FourOverSix gives the packer a
    second legal max-to-4 representation when max-to-6 would lose a swept
    scale choice.
    """
    W_in = weight.to(torch.float32).contiguous()
    W_ref = (reference_weight if reference_weight is not None else W_in
             ).to(torch.float32).contiguous()
    if W_in.shape != W_ref.shape:
        raise ValueError(
            f"scale-sweep: weight shape {tuple(W_in.shape)} != "
            f"reference_weight shape {tuple(W_ref.shape)}")
    rows, cols = W_in.shape
    if cols % group_size != 0:
        raise ValueError(f"scale-sweep requires group_size={group_size} ∤ {cols}")

    if clip_threshold is not None and clip_threshold > 0.0:
        a = _activation_matrix_for_gptq(
            activations,
            cols,
            device=W_in.device,
            clip_threshold=clip_threshold,
            clip_rescale=clip_rescale,
            row_weights=fisher_row_weights,
        )
    else:
        a = _activation_matrix_for_gptq(
            activations,
            cols,
            device=W_in.device,
            clip_quantile=0.0,
            row_weights=fisher_row_weights,
        )
    col_importance = a.pow(2).mean(dim=0).clamp_min(1e-12)  # [in]

    # Use the REFERENCE weight to set the default per-group scale (s0)
    # and to measure MSE against.
    ref_grouped = W_ref.reshape(rows, cols // group_size, group_size)
    in_grouped = W_in.reshape(rows, cols // group_size, group_size)
    s_g_real = _select_nvfp4_group_scales(ref_grouped)
    if global_real_override is not None:
        global_real = global_real_override.to(W_in.device).clamp_min(1e-12).float()
    else:
        global_real = (s_g_real.amax() / FP8_E4M3_MAX).clamp_min(1e-12)
    fp8_scale_real = (s_g_real / global_real).clamp(0, FP8_E4M3_MAX)
    eff_scale0 = (fp8_scale_real * global_real).unsqueeze(-1).clamp_min(1e-12)

    # Full NVFP4 symmetric codebook (15 levels; duplicated 0 is harmless).
    cb_pos = _nvfp4_codebook(W_in.device, dtype=torch.float32)  # [8] non-neg
    cb = torch.cat([-cb_pos.flip(0), cb_pos[1:]], dim=0)  # [15] signed
    col_imp = col_importance.reshape(1, cols // group_size, group_size)  # [1, n_g, gs]

    # Incoming per-group MSE against reference.
    init_mse = (col_imp * (ref_grouped - in_grouped).pow(2)).sum(dim=-1)  # [rows, n_g]

    # Sweep scales. The full intermediate tensor
    # [rows, n_g, grid, gs, 15] would peak at >70 GB for a 12288-row
    # Linear × 192 groups × 32 scales × 16 weights × 15 codes × 4 B.
    # Chunk over rows so peak memory stays bounded regardless of size.
    mults = torch.linspace(span[0], span[1], grid,
                           device=W_in.device, dtype=torch.float32)  # [grid]

    # Target per-chunk intermediate budget: ~2 GB max on the biggest
    # tensor `d = [chunk, n_g, grid, gs, len(cb)]` (float32).
    n_g = cols // group_size
    bytes_per_row = n_g * grid * group_size * cb.numel() * 4
    chunk_target = max(1, (2 * 1024 * 1024 * 1024) // max(1, bytes_per_row))
    row_chunk = min(rows, int(chunk_target))

    result_groups = torch.empty_like(ref_grouped)
    for r0 in range(0, rows, row_chunk):
        r1 = min(r0 + row_chunk, rows)
        scales_c = eff_scale0[r0:r1].squeeze(-1).unsqueeze(-1) * mults  # [c, n_g, grid]
        ref_c = ref_grouped[r0:r1]
        in_c = in_grouped[r0:r1]
        init_mse_c = init_mse[r0:r1]

        gexp = ref_c.unsqueeze(2)                   # [c, n_g, 1, gs]
        sexp = scales_c.unsqueeze(3)                # [c, n_g, grid, 1]
        v = gexp / sexp                             # [c, n_g, grid, gs]
        d = (v.unsqueeze(-1) - cb).abs()            # [c, n_g, grid, gs, 15]
        idx = d.argmin(dim=-1)                      # [c, n_g, grid, gs]
        del d, v
        Wq_cand = cb[idx] * sexp                    # [c, n_g, grid, gs]
        del idx
        err = col_imp.unsqueeze(2) * (gexp - Wq_cand).pow(2)  # [c, n_g, grid, gs]
        mse = err.sum(dim=-1)                        # [c, n_g, grid]
        del err
        best = mse.argmin(dim=-1)                    # [c, n_g]
        bidx = best.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, group_size)
        chosen_Wq = Wq_cand.gather(2, bidx).squeeze(2)           # [c, n_g, gs]
        chosen_mse = mse.gather(2, best.unsqueeze(-1)).squeeze(-1)  # [c, n_g]
        del Wq_cand, mse, best, bidx

        use_new = chosen_mse < init_mse_c
        result_groups[r0:r1] = torch.where(
            use_new.unsqueeze(-1).expand(-1, -1, group_size),
            chosen_Wq,
            in_c,
        )
    return result_groups.reshape(rows, cols)


def compute_nvfp4_global_real(weight: torch.Tensor, group_size: int = 16
                              ) -> torch.Tensor:
    """Return the per-tensor `global_real` that NVFP4 packing would
    pick for `weight` alone. Useful for fused-sibling pre-pass: caller
    takes the max across siblings and passes the joint value back into
    `quantize_dequantize_nvfp4(global_real_override=...)`."""
    rows, cols = weight.shape
    grouped = weight.float().reshape(rows, cols // group_size, group_size)
    s_g_real = _select_nvfp4_group_scales(grouped)
    return (s_g_real.amax() / FP8_E4M3_MAX).clamp_min(1e-12)


def quantize_dequantize_nvfp4(
    weight: torch.Tensor, group_size: int = 16,
    global_real_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply NVFP4 RTN to a 2D `[rows, cols]` weight and return the
    on-disk triple `(weight_packed, weight_scale, weight_global_scale)`
    in the **compressed-tensors NVFP4 convention**:

      - per-group dequant scale  s_g_real from active NVFP4 scale rule
        (`static_6` maps max-abs(group) to ±6; FourOverSix also tests ±4)
      - per-tensor outer scale   global   = max(s_g_real) / FP8_E4M3_MAX
        (so the fp8-stored per-group scale stays inside [0, 448])
      - on-disk weight_scale (fp8) = s_g_real / global  ∈ [0, 448]
      - on-disk weight_global_scale = 1 / global  (DIVISOR)
        vLLM inverts on load: `layer.weight_global_scale = 1/loaded`
        → recovers `global` and applies it as the per-tensor multiplier
        in the NVFP4 GEMM.

    Dequant in the kernel: `weight ≈ codebook[index] · weight_scale_fp8 · global`

    `global_real_override` lets a caller force a particular per-tensor
    scale — used for fused siblings (q/k/v, gate/up) that vLLM expects
    to share one global_scale slot. Pass the max across the sibling
    group's natural global_real values.
    """
    rows, cols = weight.shape
    if cols % group_size != 0:
        raise ValueError(f"NVFP4 group_size={group_size} ∤ {cols}")
    n_groups = cols // group_size
    grouped = weight.float().reshape(rows, n_groups, group_size)
    s_g_real = _select_nvfp4_group_scales(grouped)                       # the actual per-group scale
    if global_real_override is not None:
        global_real = global_real_override.to(weight.device).clamp_min(1e-12)
    else:
        global_real = (s_g_real.amax() / FP8_E4M3_MAX).clamp_min(1e-12)  # scalar
    fp8_scale_real = (s_g_real / global_real).clamp(0, FP8_E4M3_MAX)     # [rows, n_groups], in [0, 448]
    # Per-element grid mapping: weight / (fp8_scale_real * global_real) = weight / s_g_real
    in_grid = grouped / s_g_real.unsqueeze(-1).clamp_min(1e-12)          # [rows, n_groups, group_size]
    fp4_idx = _round_to_codebook(in_grid).reshape(rows, cols)
    weight_packed = pack_fp4_indices(fp4_idx, cols)
    return (
        weight_packed,
        fp8_scale_real.to(torch.float8_e4m3fn),
        (1.0 / global_real).to(torch.float32).reshape(1),  # divisor convention
    )


def _rtn_dequant_nvfp4(
    weight: torch.Tensor, group_size: int = 16,
    global_real_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """RTN to NVFP4 grid, returning FP32 dequantized weights (no GPTQ
    error propagation, no scale sweep). Used by the do-no-harm gate
    (#do-no-harm) to compare against post-GPTQ/sweep state and revert
    if a Linear locally regressed."""
    rows, cols = weight.shape
    if cols % group_size != 0:
        raise ValueError(f"NVFP4 group_size={group_size} ∤ {cols}")
    n_groups = cols // group_size
    W = weight.float()
    grouped = W.reshape(rows, n_groups, group_size)
    s_g_real = _select_nvfp4_group_scales(grouped)
    if global_real_override is not None:
        global_real = global_real_override.to(weight.device).clamp_min(1e-12).float()
    else:
        global_real = (s_g_real.amax() / FP8_E4M3_MAX).clamp_min(1e-12)
    fp8_scale_real = (s_g_real / global_real).clamp(0, FP8_E4M3_MAX)
    eff_scale = (fp8_scale_real * global_real).unsqueeze(-1).clamp_min(1e-12)
    in_grid = (grouped / eff_scale).clamp(-NVFP4_MAX, NVFP4_MAX)
    fp4_idx = _round_to_codebook(in_grid)
    cb = _nvfp4_codebook(weight.device, dtype=torch.float32)
    abs_idx = fp4_idx & 0x7
    sign = -((fp4_idx >> 3).to(torch.float32) * 2 - 1)
    q_vals = sign * cb[abs_idx]
    return (q_vals * eff_scale).reshape(rows, cols)


def quantize_dequantize_nvfp4_packed(
    packed: torch.Tensor, group_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-expert NVFP4 packing for a 3D `[E, M, N]` packed tensor.
    Each expert gets its own `global_real` (so the weight_global_scale
    output has shape `[E]`); the on-disk values are divisors (1/scale)
    matching the compressed-tensors convention.
    """
    E, M, N = packed.shape
    if N % group_size != 0:
        raise ValueError(f"NVFP4 group_size={group_size} ∤ {N}")
    g = N // group_size
    grouped = packed.float().reshape(E, M, g, group_size)
    s_g_real = _select_nvfp4_group_scales(grouped)                          # [E, M, g]
    global_real = (s_g_real.reshape(E, -1).amax(dim=-1) / FP8_E4M3_MAX).clamp_min(1e-12)  # [E]
    fp8_scale_real = (s_g_real / global_real.view(E, 1, 1)).clamp(0, FP8_E4M3_MAX)
    in_grid = grouped / s_g_real.unsqueeze(-1).clamp_min(1e-12)
    fp4_idx = _round_to_codebook(in_grid).reshape(E, M, N)
    weight_packed = pack_fp4_indices(fp4_idx, N)
    return (
        weight_packed,
        fp8_scale_real.to(torch.float8_e4m3fn),
        (1.0 / global_real).to(torch.float32),
    )


# ---------------------------------------------------------------------------
# MXFP8 packing (E4M3 element format, E8M0 per-group scale).
# ---------------------------------------------------------------------------
MXFP8_E4M3_MAX = 448.0   # max representable in fp8_e4m3fn
MXFP4_E2M1_MAX = NVFP4_MAX


def _mxfp4_quantize_grouped(grouped: torch.Tensor
                            ) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute MXFP4 packed E2M1 values + E8M0 scale for grouped weights.

    `grouped` must have the per-group axis in the final dimension
    (size 32 for the OCP MXFP4 layout). The returned packed tensor has
    two FP4 codes per byte along that final axis, and the scale tensor is
    uint8 E8M0 with the final group axis removed.
    """
    group_size = grouped.shape[-1]
    if group_size % 2 != 0:
        raise ValueError("MXFP4 packing requires an even group size")
    s_g_real = grouped.abs().amax(dim=-1).clamp_min(2.0 ** -127) / MXFP4_E2M1_MAX
    # Use ceil so the scaled values never exceed the representable E2M1
    # range. This mirrors the MXFP8 export path and avoids saturation at
    # group maxima after the scale is quantized to E8M0.
    e8m0 = torch.ceil(torch.log2(s_g_real)).clamp(-127, 127)
    s_g = torch.pow(2.0, e8m0)
    quant_grid = (grouped / s_g.unsqueeze(-1).clamp_min(2.0 ** -127)).clamp(
        -MXFP4_E2M1_MAX, MXFP4_E2M1_MAX,
    )
    fp4_idx = _round_to_codebook(quant_grid)
    packed = pack_fp4_indices(fp4_idx, group_size)
    e8m0_uint8 = (e8m0 + 127).to(torch.int32).clamp(0, 255).to(torch.uint8)
    return packed, e8m0_uint8


def quantize_dequantize_mxfp4(weight: torch.Tensor, group_size: int = 32
                              ) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply MXFP4 RTN with E8M0 per-group scale to a 2D weight.

    On-disk schema (compressed-tensors `mxfp4-pack-quantized` format):
      - weight_packed: uint8, shape (rows, cols // 2)
      - weight_scale:  uint8 E8M0, shape (rows, cols // group_size)
    """
    rows, cols = weight.shape
    if cols % group_size != 0:
        raise ValueError(f"MXFP4 group_size={group_size} ∤ {cols}")
    grouped = weight.float().reshape(rows, cols // group_size, group_size)
    packed, e8m0_uint8 = _mxfp4_quantize_grouped(grouped)
    return packed.reshape(rows, cols // 2), e8m0_uint8


def quantize_dequantize_mxfp4_packed(packed: torch.Tensor, group_size: int = 32
                                     ) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply MXFP4 RTN to a 3D packed-experts tensor `[E, M, N]`."""
    E, M, N = packed.shape
    if N % group_size != 0:
        raise ValueError(f"MXFP4 group_size={group_size} ∤ {N}")
    grouped = packed.float().reshape(E, M, N // group_size, group_size)
    qpacked, e8m0_uint8 = _mxfp4_quantize_grouped(grouped)
    return qpacked.reshape(E, M, N // 2), e8m0_uint8


def _mxfp8_quantize_grouped(grouped: torch.Tensor
                            ) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute MXFP8 quantized values + E8M0 scale for an arbitrary
    rank-N tensor whose LAST dim is the per-group axis (size group_size).

    Returns:
      - quant_fp8: same shape as `grouped`, dtype torch.float8_e4m3fn
      - e8m0_uint8: same shape minus the last dim, uint8 (E8M0)

    Care: with E8M0 round-to-nearest the per-group scale can be
    slightly smaller than max-abs/MXFP8_E4M3_MAX, which would push
    quant_grid past 448 (fp8_e4m3fn max) and produce NaN on cast.
    We use ceil() on log2 to guarantee s_g >= max-abs/MXFP8_E4M3_MAX,
    keeping all quant_grid values inside the representable range.
    """
    s_g_real = grouped.abs().amax(dim=-1).clamp_min(2.0 ** -127) / MXFP8_E4M3_MAX
    log2_s = torch.log2(s_g_real)
    e8m0 = torch.ceil(log2_s).clamp(-127, 127)
    s_g = torch.pow(2.0, e8m0)
    quant_grid = grouped / s_g.unsqueeze(-1).clamp_min(2.0 ** -127)
    # Defensive clamp against numerical edge cases at the saturation boundary.
    quant_grid = quant_grid.clamp(-MXFP8_E4M3_MAX, MXFP8_E4M3_MAX)
    quant_fp8 = quant_grid.to(torch.float8_e4m3fn)
    e8m0_uint8 = (e8m0 + 127).to(torch.int32).clamp(0, 255).to(torch.uint8)
    return quant_fp8, e8m0_uint8


def quantize_dequantize_mxfp8(weight: torch.Tensor, group_size: int = 32
                              ) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply MXFP8 (E4M3) RTN with E8M0 per-group scale to a 2D weight.

    On-disk schema (compressed-tensors `mxfp8-quantized` format):
      - weight_packed: torch.float8_e4m3fn, same shape as weight
      - weight_scale:  uint8 E8M0, shape (rows, cols // group_size)
    """
    rows, cols = weight.shape
    if cols % group_size != 0:
        raise ValueError(f"MXFP8 group_size={group_size} ∤ {cols}")
    grouped = weight.float().reshape(rows, cols // group_size, group_size)
    quant_fp8, e8m0_uint8 = _mxfp8_quantize_grouped(grouped)
    return quant_fp8.reshape(rows, cols), e8m0_uint8


def _mxfp8_dequantize_grouped(
    quant_fp8: torch.Tensor,
    e8m0_uint8: torch.Tensor,
) -> torch.Tensor:
    e8m0 = e8m0_uint8.to(torch.int16).to(torch.float32) - 127.0
    scale = torch.pow(
        torch.tensor(2.0, device=quant_fp8.device, dtype=torch.float32),
        e8m0.to(quant_fp8.device),
    )
    return quant_fp8.to(torch.float32) * scale.unsqueeze(-1)


def _mxfp8_scale_sweep_quantize(
    weight: torch.Tensor,
    activations: torch.Tensor,
    *,
    group_size: int = 32,
    clip_threshold: float | None = None,
    clip_rescale: str | None = None,
    fisher_row_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Activation-weighted E8M0 scale search for MXFP8 E4M3.

    MXFP8 has enough mantissa precision that GPTQ-style error propagation is
    usually not worth the cost. The scale, however, is exponent-only E8M0;
    max-abs/ceil is conservative and can waste resolution. Searching nearby
    exponents per row/group is cheap, vLLM-compatible, and preserves the exact
    compressed-tensors MXFP8 representation.
    """
    rows, cols = weight.shape
    if cols % group_size != 0:
        raise ValueError(f"MXFP8 scale sweep requires group_size={group_size} ∤ {cols}")
    W = weight.to(torch.float32)
    grouped = W.reshape(rows, cols // group_size, group_size)
    raw_shifts = os.environ.get("PRISMAQUANT_MXFP8_SCALE_SWEEP_SHIFTS", "0")
    try:
        shifts = [int(x.strip()) for x in raw_shifts.split(",") if x.strip()]
    except Exception:
        shifts = [0]
    if not shifts:
        shifts = [0]
    if shifts == [0]:
        quant_fp8, e8m0_uint8 = _mxfp8_quantize_grouped(grouped)
        dequant = _mxfp8_dequantize_grouped(quant_fp8, e8m0_uint8)
        return quant_fp8.reshape(rows, cols), e8m0_uint8, dequant.reshape(rows, cols)

    col_importance = _activation_col_importance_for_gptq(
        activations,
        cols,
        device=W.device,
        clip_threshold=clip_threshold,
        clip_rescale=clip_rescale,
        row_weights=fisher_row_weights,
    ).reshape(1, cols // group_size, group_size)

    max_abs = grouped.abs().amax(dim=-1).clamp_min(2.0 ** -127)
    base_e = torch.ceil(torch.log2(max_abs / MXFP8_E4M3_MAX)).clamp(-127, 127)
    shift_t = torch.tensor(shifts, device=W.device, dtype=torch.float32)

    best_err: torch.Tensor | None = None
    best_e: torch.Tensor | None = None
    for shift in shift_t:
        e = (base_e + shift).clamp(-127, 127)
        scale = torch.pow(
            torch.tensor(2.0, device=W.device, dtype=torch.float32),
            e,
        )
        grid = (grouped / scale.unsqueeze(-1).clamp_min(2.0 ** -127)).clamp(
            -MXFP8_E4M3_MAX,
            MXFP8_E4M3_MAX,
        )
        q = grid.to(torch.float8_e4m3fn).to(torch.float32)
        dq = q * scale.unsqueeze(-1)
        err = ((grouped - dq).pow(2) * col_importance).sum(dim=-1)
        if best_err is None:
            best_err = err
            best_e = e
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_e = torch.where(take, e, best_e)

    assert best_e is not None
    scale = torch.pow(
        torch.tensor(2.0, device=W.device, dtype=torch.float32),
        best_e,
    )
    grid = (grouped / scale.unsqueeze(-1).clamp_min(2.0 ** -127)).clamp(
        -MXFP8_E4M3_MAX,
        MXFP8_E4M3_MAX,
    )
    quant_fp8 = grid.to(torch.float8_e4m3fn)
    e8m0_uint8 = (best_e + 127).to(torch.int32).clamp(0, 255).to(torch.uint8)
    dequant = _mxfp8_dequantize_grouped(quant_fp8, e8m0_uint8)
    return quant_fp8.reshape(rows, cols), e8m0_uint8, dequant.reshape(rows, cols)


def quantize_dequantize_mxfp8_packed(packed: torch.Tensor, group_size: int = 32
                                     ) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply MXFP8 RTN to a 3D packed-experts tensor `[E, M, N]`.

    Returns:
      - weight_packed: float8_e4m3fn `[E, M, N]`
      - weight_scale:  uint8 E8M0   `[E, M, N//group_size]`
    """
    E, M, N = packed.shape
    if N % group_size != 0:
        raise ValueError(f"MXFP8 group_size={group_size} ∤ {N}")
    grouped = packed.float().reshape(E, M, N // group_size, group_size)
    quant_fp8, e8m0_uint8 = _mxfp8_quantize_grouped(grouped)
    return quant_fp8.reshape(E, M, N), e8m0_uint8


def quantize_dequantize_fp8_dynamic(weight: torch.Tensor
                                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 W8A8 dynamic per-channel weight quantization.

    Matches vLLM's CompressedTensorsW8A8Fp8 expectation:
      - weight: torch.float8_e4m3fn, shape `[out, in]`
      - weight_scale: torch.float32, shape `[out, 1]` (per-channel)

    Per-channel scale = max-abs(row) / fp8_max. Dynamic-token activation
    quantization is handled at runtime by vLLM (no on-disk activation
    scale needed).
    """
    rows, cols = weight.shape
    w_f = weight.float()
    s = w_f.abs().amax(dim=-1, keepdim=True).clamp_min(2.0 ** -127) / MXFP8_E4M3_MAX
    quant = (w_f / s).clamp(-MXFP8_E4M3_MAX, MXFP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return quant, s.to(torch.float32)


def quantize_dequantize_fp8_dynamic_packed(packed: torch.Tensor
                                           ) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-expert FP8 W8A8 dynamic per-channel for `[E, M, N]` packed.

    Returns weight `[E, M, N]` fp8 and scale `[E, M, 1]` fp32.
    """
    E, M, N = packed.shape
    p_f = packed.float()
    s = p_f.abs().amax(dim=-1, keepdim=True).clamp_min(2.0 ** -127) / MXFP8_E4M3_MAX
    quant = (p_f / s).clamp(-MXFP8_E4M3_MAX, MXFP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return quant, s.to(torch.float32)


def _explicit_regex(name: str) -> str:
    """Anchor a Linear name as a compressed-tensors regex target."""
    return f"re:^{name.replace('.', '[.]')}$"


# Matches a vLLM-internal per-expert Linear qname, e.g.
#   model.layers.10.mlp.experts.0.gate_proj
# (Qwen3.5 / MiniMax / Gemma4 layouts all normalize to this form via the
# profile's `to_vllm_internal_name`.)
_PER_EXPERT_LINEAR_RE = re.compile(
    r"^(?P<prefix>.*[.])layers[.](?P<L>\d+)[.](?P<inner>.*mlp)[.]"
    r"experts[.](?P<E>\d+)[.](?P<proj>gate|up|down)_proj$"
)


def _build_target_list(vllm_names: list[str]) -> list[str]:
    """Emit compressed-tensors regex targets with per-expert Linears
    collapsed from 1-per-expert enumerations to one compact regex per
    (layer-prefix, projection) pair.

    Why: without collapsing, a 256-expert / 62-layer MoE produces ~47k
    explicit regex targets in config_groups. vLLM's
    `find_matched_target` does an O(n²) per-Linear walk through this
    list with Python's built-in `re.match` LRU cache (bounded to ~512
    distinct patterns), so the cache thrashes and scheme dispatch
    takes hours. Collapsing shrinks that to ~(layers × projs × active
    formats) regexes — typically a few hundred — and scheme dispatch
    completes in seconds.

    Names that aren't per-expert Linears pass through as explicit
    `re:^...$` regexes (same output as before).

    Within a (layer, proj) bucket, if every expert index 0..N-1 is
    present we emit a `[0-9]+` regex; sparse subsets get an enumerated
    alternation.
    """
    from collections import defaultdict

    bucketed: dict[tuple[str, int, str, str], set[int]] = defaultdict(set)
    passthrough: list[str] = []
    # Pre-formed regex targets (e.g. the packed-MoE per-expert regex
    # build_quantization_config emits) must pass through verbatim.
    # Double-wrapping them via _explicit_regex would produce an
    # unmatchable `re:^re:^...$$`.
    preformed_regex: list[str] = []
    for n in vllm_names:
        if n.startswith("re:"):
            preformed_regex.append(n)
            continue
        m = _PER_EXPERT_LINEAR_RE.match(n)
        if not m:
            passthrough.append(n)
            continue
        prefix = m.group("prefix")
        L = int(m.group("L"))
        inner = m.group("inner")
        proj = m.group("proj")
        E = int(m.group("E"))
        bucketed[(prefix, L, inner, proj)].add(E)

    collapsed: list[str] = []
    for (prefix, L, inner, proj), _experts in sorted(bucketed.items()):
        prefix_r = prefix.replace(".", "[.]")
        inner_r = inner.replace(".", "[.]")
        # Always emit the [0-9]+ wildcard for the expert position. vLLM's
        # FusedMoE.get_moe_method probes the synthetic name `experts.0.X_proj`
        # against this regex, and the saved checkpoint uses dense renumbered
        # eids (0..K-1) — so any literal alternation built from the source
        # checkpoint's *original* eids would miss expert 0 whenever expert 0
        # was pruned out. Per FusedMoE semantics every kept expert in a layer
        # shares the same scheme, so wildcarding is also semantically correct.
        expr = "[0-9]+"
        collapsed.append(
            f"re:^{prefix_r}layers[.]{L}[.]{inner_r}[.]experts[.]{expr}"
            f"[.]{proj}_proj$"
        )

    out = (
        [_explicit_regex(n) for n in sorted(passthrough)]
        + sorted(preformed_regex)
        + sorted(collapsed)
    )
    return out


# ---------------------------------------------------------------------------
# Module / parameter discovery — mirrors what install_packed_expert_hooks
# detects, so the export sees the same units as the probe.
# ---------------------------------------------------------------------------
_PACKED_EXPERT_PARAM_NAMES = {
    "gate_up_proj", "down_proj", "w1", "w2", "w3",
    "gate_proj", "up_proj",
}


def _is_packed_experts_module(module: nn.Module) -> bool:
    cls_name = type(module).__name__.lower()
    if "expert" not in cls_name:
        return False
    for n, p in module.named_parameters(recurse=False):
        if (isinstance(p, nn.Parameter)
                and p.dim() == 3
                and n in _PACKED_EXPERT_PARAM_NAMES):
            return True
    return False


def _packed_experts_param_names(module: nn.Module) -> list[str]:
    return sorted(
        n for n, p in module.named_parameters(recurse=False)
        if (isinstance(p, nn.Parameter)
            and p.dim() == 3
            and n in _PACKED_EXPERT_PARAM_NAMES)
    )


# ---------------------------------------------------------------------------
# Prune-manifest plumbing (REAP-style expert drop + reindex)
# ---------------------------------------------------------------------------
# Sidecar file written by the allocator next to `layer_config.json` as
# `<layer_config>.prune.json`. One entry per MoE layer that had experts
# dropped, keyed by router qname (e.g. `model.layers.0.mlp.gate`). Each
# entry carries:
#   num_experts_orig, num_experts_kept — the before/after counts
#   pruned_expert_ids : list[int]      — original eids to drop
#   kept_expert_ids   : list[int]      — original eids that survive
#   orig_to_new_eid   : {str(orig): new_dense_idx}  — reindex map
# The exporter uses this to (a) skip the pruned experts' tensors, (b)
# reindex kept experts to a contiguous 0..K-1 range in the output keys
# (vLLM's FusedMoE / ModuleList indexing requires dense), (c) shrink
# the router weight's out-dim to K rows in kept-order, and (d) update
# HF config num_experts fields.
_EXPERT_IDX_IN_QNAME_RE = re.compile(
    r"^(?P<parent>.+)\.experts\.(?P<eid>\d+)(?:\.(?P<rest>.+))?$"
)


def _load_prune_manifest(path: Path | str | None) -> dict[str, dict]:
    """Load a prune-sidecar JSON. Returns an empty dict when the file
    doesn't exist — non-prune exports are the default case."""
    if path is None:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    with open(p) as f:
        data = json.load(f)
    validate_prune_manifest_payload(data, str(p))
    if data:
        raise_expert_prune_disabled("export prune manifest")
    return data


def _index_prune_by_parent(manifest: dict[str, dict]) -> dict[str, dict]:
    """Re-index the router-keyed manifest by the parent qname common to
    both the router and the experts module (e.g. `model.layers.0.mlp`
    for router `.mlp.gate` and experts container `.mlp.experts`).

    Return dicts carry the router_qname alongside the entry so callers
    can distinguish the router from its experts when they share a
    parent.
    """
    by_parent: dict[str, dict] = {}
    for router_qname, entry in manifest.items():
        parent = router_qname.rsplit(".", 1)[0]
        by_parent[parent] = {"router_qname": router_qname, **entry}
    return by_parent


def _resolve_linear_prune_action(
    full_qname: str,
    prune_by_parent: dict[str, dict],
) -> tuple[str, dict] | None:
    """Map a live nn.Linear's qname to a prune action.

    Returns one of:
      ("router", entry)  — this IS the gated router; shrink out-dim to
                           kept_expert_ids (in order).
      ("drop",   entry)  — this is a PRUNED per-expert Linear; skip it.
      ("reindex", entry) — this is a KEPT per-expert Linear; emit under
                           a reindexed qname. `entry["new_full"]` has
                           the rewritten qname.
      None               — not MoE-prune-relevant; fall through to the
                           default code path.
    """
    if not prune_by_parent:
        return None
    # Router check: exact qname match.
    parent = full_qname.rsplit(".", 1)[0]
    entry = prune_by_parent.get(parent)
    if entry is not None and entry["router_qname"] == full_qname:
        return "router", entry
    # Per-expert Linear: qname shape `<parent>.experts.<eid>.<rest>`.
    m = _EXPERT_IDX_IN_QNAME_RE.match(full_qname)
    if m is None:
        return None
    parent = m.group("parent")
    entry = prune_by_parent.get(parent)
    if entry is None:
        return None
    try:
        eid = int(m.group("eid"))
    except (TypeError, ValueError):
        return None
    if eid in set(entry["pruned_expert_ids"]):
        return "drop", entry
    new_eid = entry["orig_to_new_eid"].get(str(eid))
    if new_eid is None:
        return None
    rest = m.group("rest")
    new_full = (
        f"{parent}.experts.{new_eid}.{rest}" if rest
        else f"{parent}.experts.{new_eid}"
    )
    out_entry = dict(entry)
    out_entry["new_full"] = new_full
    out_entry["orig_eid"] = eid
    out_entry["new_eid"] = int(new_eid)
    return "reindex", out_entry


def _resolve_packed_experts_prune(
    experts_qname: str,
    prune_by_parent: dict[str, dict],
) -> dict | None:
    """For a packed-experts module at `experts_qname` (e.g.
    `model.layers.0.mlp.experts`), return the prune entry keyed by its
    parent (`model.layers.0.mlp`) if this layer is pruned. Otherwise
    None.
    """
    if not prune_by_parent:
        return None
    parent = experts_qname.rsplit(".", 1)[0]
    return prune_by_parent.get(parent)


def _shrink_router_weight(
    mod: nn.Linear,
    entry: dict,
) -> torch.Tensor:
    """Drop rows of the router's output dim, keeping `kept_expert_ids`
    in order. Validates against `num_experts_orig` up-front — a size
    mismatch means the manifest and the live router disagree and we
    would emit a silently-broken artifact otherwise.
    """
    w = mod.weight.detach()
    kept = entry["kept_expert_ids"]
    n_orig = int(entry["num_experts_orig"])
    if w.shape[0] != n_orig:
        raise RuntimeError(
            f"[export-stream] prune: router weight rows "
            f"({w.shape[0]}) != manifest num_experts_orig "
            f"({n_orig}). Manifest was built against a different "
            f"model — refusing to shrink."
        )
    idx = torch.as_tensor(kept, dtype=torch.long, device=w.device)
    return w.index_select(0, idx).contiguous()


# HF config field names that hold the MoE expert count. Different
# archs use different ones; we update whichever exist.
_MOE_EXPERT_COUNT_FIELDS = (
    "num_experts",
    "num_local_experts",
    "num_routed_experts",
    "n_routed_experts",
)


# ---------------------------------------------------------------------------
# Fused-sibling joint global_scale (for dense Linears)
# ---------------------------------------------------------------------------
# vLLM's compressed_tensors_w4a4_nvfp4.process_weights_after_loading warns
# (and reduces accuracy) when q/k/v or gate/up have different
# weight_global_scale. We compute the max over each fused group's natural
# global_scale and force every sibling to use it.
#
# Patterns mirror vLLM's `packed_modules_mapping` for qwen3_5; if a new
# model family is added, mirror its packed_modules_mapping here.
_FUSED_DENSE_PATTERNS = [
    (re.compile(r"^(?P<pre>.+)\.self_attn\.(?P<sib>q_proj|k_proj|v_proj)$"),
     ("q_proj", "k_proj", "v_proj")),
    (re.compile(r"^(?P<pre>.+)\.mlp\.(?P<sib>gate_proj|up_proj)$"),
     ("gate_proj", "up_proj")),
    (re.compile(r"^(?P<pre>.+)\.mlp\.shared_expert\.(?P<sib>gate_proj|up_proj)$"),
     ("gate_proj", "up_proj")),
    (re.compile(r"^(?P<pre>.+)\.linear_attn\.(?P<sib>in_proj_qkv|in_proj_z)$"),
     ("in_proj_qkv", "in_proj_z")),
    (re.compile(r"^(?P<pre>.+)\.linear_attn\.(?P<sib>in_proj_a|in_proj_b)$"),
     ("in_proj_a", "in_proj_b")),
]


def _fused_dense_group(name: str) -> tuple[str, tuple[str, ...]] | None:
    """Return (group_key, sibling_member_names) if `name` is part of a
    known fused dense Linear group; else None. group_key is the parent
    prefix used to bucket siblings together."""
    for pat, members in _FUSED_DENSE_PATTERNS:
        m = pat.match(name)
        if m:
            return (m.group("pre"), members)
    return None


def _unify_input_global_scales_across_fused_siblings(
    scales: dict[str, float],
) -> dict[str, float]:
    """Post-process per-Linear input_global_scale values so fused-
    sibling groups share one scale.

    vLLM concatenates q/k/v (and gate/up) into a single fused Linear
    at load time and applies ONE input_global_scale to the forward
    pass. If the siblings' scales don't match, vLLM warns and reduces
    accuracy.

    Siblings receive the same upstream activation, so their
    `compute_nvfp4_input_global_scale` outputs are theoretically
    identical — but capture + subsampling order introduces float-
    precision drift in practice.  The stored values are reciprocals
    (s = 6 / max_abs); the conservative join is therefore ``min(vals)``
    (smallest reciprocal == largest max_abs == loosest clipping), so
    the fused Linear never truncates any sibling's activations.
    Siblings that weren't NVFP4-assigned pass through unchanged.
    """
    # Bucket siblings by fused group.
    groups: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for name in scales:
        g = _fused_dense_group(name)
        if g is None:
            continue
        groups.setdefault(g, []).append(name)

    out = dict(scales)
    n_unified = 0
    max_drift = 0.0
    for key, members in groups.items():
        members = [m for m in members if m in scales]
        if len(members) < 2:
            continue
        vals = [scales[m] for m in members]
        # input_global_scale stores 6 / max_abs (reciprocal convention,
        # see compute_nvfp4_input_global_scale).  To pick a JOINT scale
        # that doesn't over-clip ANY sibling's activations we want the
        # smallest reciprocal == largest max_abs == loosest clipping.
        # Previously this used max(vals), which under the reciprocal
        # convention yields the TIGHTEST clipping — over-clipping the
        # sibling with the largest activation range.  In practice fused
        # siblings have similar activation distributions, so the drift
        # is small, but min() is the correct conservative join.
        joint = min(vals)
        drift = max(abs(joint - v) for v in vals)
        max_drift = max(max_drift, drift)
        for m in members:
            out[m] = joint
        n_unified += 1
    if n_unified:
        print(f"[export-stream] unified input_global_scale across "
              f"{n_unified} fused-sibling groups "
              f"(max pre-unify drift: {max_drift:.3e})", flush=True)
    return out


def _compute_nvfp4_joint_global(
    model: nn.Module, assignment: dict[str, str],
) -> dict[str, torch.Tensor]:
    """Pre-pass over the model: for each fused-sibling group whose
    members are all assigned to NVFP4, compute the joint global_real
    (max across siblings). Return a dict mapping each sibling's qname
    to the shared global_real tensor."""
    # Bucket siblings by (parent_prefix, kind). Missing siblings are
    # OK — vLLM's loader handles partial fusion fine.
    groups: dict[tuple[str, tuple[str, ...]], list[tuple[str, nn.Linear]]] = {}
    for qname, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if _canonical_export_format(assignment.get(qname, "BF16")) != "NVFP4":
            continue
        g = _fused_dense_group(qname)
        if g is None:
            continue
        groups.setdefault(g, []).append((qname, mod))

    out: dict[str, torch.Tensor] = {}
    for (_pre, _members), siblings in groups.items():
        # Need every sibling to also be NVFP4 — otherwise vLLM allocates
        # the fused tensor under a different scheme and our joint scale
        # wouldn't apply consistently. The allocator's promote_fused
        # already enforces this; here we just verify and skip on partial
        # consistency (defensive — a mixed-format fused group is a bug
        # upstream of the export and would fail the load anyway).
        candidates = [
            compute_nvfp4_global_real(mod.weight.detach().float())
            for _, mod in siblings
        ]
        joint = torch.stack(candidates).max()
        for qname, _ in siblings:
            out[qname] = joint
    return out


# ---------------------------------------------------------------------------
# Quantization pipeline
# ---------------------------------------------------------------------------
def _quantize_2d(
    weight: torch.Tensor, fmt: str,
    nvfp4_global_real_override: torch.Tensor | None = None,
    input_global_scale_override: float | None = None,
    act_clip_threshold: float | None = None,
    act_clip_rescale: str | None = None,
    fisher_row_weights: torch.Tensor | None = None,
    linear_name: str | None = None,
    awq_enabled: bool = False,
    gptq_enabled: bool = False,
    awq_round_enabled: bool = False,
    scale_sweep_enabled: bool = False,
    cached_activations: torch.Tensor | None = None,
    compute_only: bool = False,
) -> dict[str, torch.Tensor]:
    """Compress a 2D Linear weight under format `fmt`.

    Returns the dict of on-disk tensors keyed by the suffix
    (`weight_packed`, `weight_scale`, `weight_global_scale`, ...).

    `nvfp4_global_real_override`: when this Linear is one shard of a
    fused parameter (q/k/v/o, gate/up), pass the joint per-tensor
    scale shared across all siblings. vLLM warns when sibling scales
    differ and reports degraded accuracy; sharing avoids both.

    `input_global_scale_override`: per-Linear activation scale computed
    from calibration — `max_abs(cached_activations) / 6.0` so scaled
    activations fit in FP4 E2M1's ±6 range before per-group quant. If
    None, falls back to `DEFAULT_INPUT_GLOBAL_SCALE` (1.0). Calibrated
    values typically improve PPL noticeably on NVFP4 weights because
    otherwise vLLM's runtime activation quant uses an undersized
    dynamic range.

    `awq_enabled`, `gptq_enabled`, `awq_round_enabled`: activation-aware
    passes composed on the NVFP4 path, order = AWQ rescale → per-group
    RTN → GPTQ error prop → activation-weighted rounding polish. Each
    requires `cached_activations` (looked up from _CACHED_ACTIVATIONS
    by `linear_name` when not supplied explicitly). MXFP8 ignores
    gptq_enabled (8-bit quant noise is too small to justify the
    compute cost); AWQ + act-weighted rounding still run if enabled.

    `cached_activations`: optional `[N, in_features]` float tensor of
    probe-captured inputs for this Linear. If None and `linear_name`
    is set, `_CACHED_ACTIVATIONS[linear_name]` is used.

    `act_clip_threshold`: optional scalar clamp for the render-time
    activation-aware NVFP4/MXFP8 passes.  When None, legacy behavior is
    preserved: GPTQ/do-no-harm honor PRISMAQUANT_ACT_CLIP_QUANTILE,
    while scale_sweep and act-round use raw cached activations.
    `act_clip_rescale` controls PrismaClip-RBC's row-wise rescaling after
    an explicit clamp; supported values are none, row_rms, and row_mean_abs.

    `fisher_row_weights`: optional per-token gradient² weights aligned to
    cached activation rows. When provided, GPTQ/scale-sweep local objectives
    become output/Fisher-weighted by scaling activation rows by sqrt(weight).

    `fmt = MXFP8` emits real MXFP8 tensors: fp8_e4m3fn weights plus
    E8M0 uint8 per-group scales (group_size=32).
    """
    fmt = _canonical_export_format(fmt)

    # Resolve activations from the module-level cache when not passed.
    acts = cached_activations
    if (acts is None and linear_name is not None
            and _CACHED_ACTIVATIONS is not None):
        acts = _CACHED_ACTIVATIONS.get(linear_name)

    # Device fix: cached activations are stored on CPU (float32) to
    # amortize load cost across many quant calls; weights land on the
    # export device (typically CUDA). Move activations to the weight's
    # device here so every downstream op (_awq_*, GPTQ H matrix,
    # act-weighted rounding) runs on a consistent device. Repairs
    # `Expected all tensors to be on the same device, but found at
    # least two devices, cuda:0 and cpu!` in live Qwen3.6-35B export.
    if acts is not None and acts.device != weight.device:
        acts = acts.to(weight.device, non_blocking=True)

    # Resolve act-aware flags from the module-level config when none
    # were explicitly enabled via kwargs — lets main() turn them on
    # once without threading through every call site. Kwargs still
    # win when any is set True (unit tests pass them explicitly).
    if not (awq_enabled or gptq_enabled or awq_round_enabled or scale_sweep_enabled):
        awq_enabled = bool(_ACT_AWARE_FLAGS.get("awq"))
        gptq_enabled = bool(_ACT_AWARE_FLAGS.get("gptq"))
        awq_round_enabled = bool(_ACT_AWARE_FLAGS.get("awq_round"))
        scale_sweep_enabled = bool(_ACT_AWARE_FLAGS.get("scale_sweep"))

    if fmt == "NVFP4":
        w_work = weight.to(torch.float32)
        # Proper AWQ contract: when the per-layer fold pass
        # `_awq_fold_layer_predecessors` has run, it has ALREADY
        # multiplied `W *= s` in-place on the caller's weight storage
        # (and divided the predecessor γ by the same `s`). The
        # `weight` argument we received here already carries that
        # scaling, so we do NOT re-scale inside `_quantize_2d`. The
        # `_AWQ_PROPER_SCALES[linear_name]` entry (if present) exists
        # solely to tell us "runtime activations for this module will
        # be `a/s` after γ-fold, so divide cached activations by `s`
        # when computing GPTQ covariance and activation-weighted
        # rounding importance."
        #
        # Test-path / inline callers that don't run the fold pass
        # simply leave `_AWQ_PROPER_SCALES` empty, in which case the
        # cached activations are used verbatim. AWQ by itself then
        # contributes nothing here — the rescaling IS the fold. GPTQ
        # and activation-weighted rounding still run unchanged.
        leaf_name = (linear_name or "").rsplit(".", 1)[-1]
        awq_unavailable = leaf_name in _AWQ_SKIP_LEAF_NAMES
        awq_s: torch.Tensor | None = None
        if (awq_enabled and not awq_unavailable and linear_name is not None
                and linear_name in _AWQ_PROPER_SCALES):
            s_cand = _AWQ_PROPER_SCALES[linear_name]
            if s_cand.numel() == w_work.shape[1]:
                awq_s = s_cand.to(device=w_work.device, dtype=torch.float32)

        def _acts_for_error_passes() -> torch.Tensor | None:
            """Return cached activations adjusted for the runtime
            distribution seen by this Linear. Under proper AWQ the
            predecessor now emits `a/s`, so GPTQ's H matrix and act-
            rounding's column importance must be computed from `a/s`.
            Without AWQ, use the raw cached activations directly."""
            if acts is None or acts.shape[-1] != w_work.shape[1]:
                return None
            if awq_s is None:
                return acts
            a2 = acts.to(torch.float32).reshape(-1, acts.shape[-1])
            return a2 / awq_s.clamp_min(1e-12).unsqueeze(0)

        # Step 2: GPTQ one-shot OBS rounding (block-wise error prop).
        # Produces an already-dequantized tensor living on the NVFP4
        # grid; subsequent packing is lossless wrt this tensor.
        if gptq_enabled:
            acts_work = _acts_for_error_passes()
            if acts_work is not None:
                # Env-gated per-Linear damping sweep (#46). When set,
                # try multiple λ values for the Hessian regularizer and
                # pick the one with smallest output-space error. ~5×
                # GPTQ wallclock; ~0.02–0.05 PPL gain on Llama-class.
                # Default ON (validated on Qwen3-0.6B audit: −0.19 PPL
                # vs single-damp). PRISMAQUANT_GPTQ_DAMP_SWEEP=0 disables.
                if os.environ.get("PRISMAQUANT_GPTQ_DAMP_SWEEP", "1") != "0":
                    w_work = _gptq_obs_rounding_nvfp4_swept(
                        w_work, acts_work, group_size=16,
                        global_real_override=nvfp4_global_real_override,
                        clip_threshold=act_clip_threshold,
                        clip_rescale=act_clip_rescale,
                        fisher_row_weights=fisher_row_weights,
                    )
                else:
                    w_work = _gptq_obs_rounding_nvfp4(
                        w_work, acts_work, group_size=16,
                        global_real_override=nvfp4_global_real_override,
                        clip_threshold=act_clip_threshold,
                        clip_rescale=act_clip_rescale,
                        fisher_row_weights=fisher_row_weights,
                    )

        # Step 3: activation-weighted rounding polish. Measured to be
        # a no-op-at-best / GPTQ-undo-at-worst in the permutation
        # bake-off (see PrismaQuant repo notes). Off by default; leave
        # the code path here for A/B testing.
        if awq_round_enabled:
            acts_work = _acts_for_error_passes()
            if acts_work is not None:
                w_work = _activation_weighted_round_nvfp4(
                    w_work, acts_work, group_size=16,
                    global_real_override=nvfp4_global_real_override,
                    clip_threshold=act_clip_threshold,
                    clip_rescale=act_clip_rescale,
                    fisher_row_weights=fisher_row_weights,
                )

        # Step 3b: closed-form per-group scale sweep. Joint (scale,
        # rounding-set) search on the NVFP4 codebook, activation-
        # weighted MSE against the ORIGINAL pre-pass weight, with an
        # improve-or-keep gate against the current w_work. Recovers
        # most of AutoRound's benefit without its 200-iter SGD.
        if scale_sweep_enabled:
            acts_work = _acts_for_error_passes()
            if acts_work is not None:
                w_work = _scale_sweep_nvfp4(
                    w_work, acts_work, group_size=16,
                    global_real_override=nvfp4_global_real_override,
                    reference_weight=weight.to(torch.float32),
                    clip_threshold=act_clip_threshold,
                    clip_rescale=act_clip_rescale,
                    fisher_row_weights=fisher_row_weights,
                )

        # Do-no-harm gate (codex review #3): if GPTQ ran and we have
        # cached activations, compute the activation-weighted
        # reconstruction MSE for both the post-pass weight (`w_work`)
        # and a pure-RTN baseline against the original. If RTN is
        # better, revert. Catches per-Linear cases where GPTQ + sweep
        # locally degraded reconstruction. Env-gated; default on
        # because the cost is one RTN dequant + two MSE sums (cheap).
        if (gptq_enabled and acts is not None
                and os.environ.get("PRISMAQUANT_DO_NO_HARM", "1") != "0"):
            try:
                w_orig_f = weight.to(torch.float32)
                w_rtn = _rtn_dequant_nvfp4(
                    w_orig_f, group_size=16,
                    global_real_override=nvfp4_global_real_override,
                )
                a2 = _activation_col_importance_for_gptq(
                    acts,
                    w_orig_f.shape[1],
                    device=w_orig_f.device,
                    clip_threshold=act_clip_threshold,
                    clip_rescale=act_clip_rescale,
                    row_weights=fisher_row_weights,
                )
                mse_rtn = float((a2 * (w_orig_f - w_rtn).pow(2)
                                 .sum(dim=0)).sum())
                mse_work = float((a2 * (w_orig_f - w_work).pow(2)
                                  .sum(dim=0)).sum())
                if mse_rtn < mse_work:
                    if os.environ.get(
                        "PRISMAQUANT_DO_NO_HARM_VERBOSE") == "1":
                        print(f"[do-no-harm] {linear_name}: "
                              f"reverted to RTN "
                              f"(mse {mse_work:.3e} → {mse_rtn:.3e})",
                              flush=True)
                    w_work = w_rtn
            except Exception as _e:
                pass  # never fail the export over the gate

        # Step 4: final NVFP4 pack. `w_work` is the post-AWQ,
        # post-GPTQ, post-act-round, post-scale-sweep weight. Store it
        # as-is — the fold pass preserved the matmul identity
        # externally.
        input_scale = input_global_scale_override
        if input_scale is None and linear_name is not None and _INPUT_GLOBAL_SCALES:
            input_scale = _INPUT_GLOBAL_SCALES.get(linear_name)
        if input_scale is None:
            input_scale = DEFAULT_INPUT_GLOBAL_SCALE

        # compute_only path (#12): defer final pack so block-output
        # match can refine the dequantized weight before it's frozen
        # into FP4 codes. Caller invokes _finalize_compute_only() to
        # produce the final packed dict.
        if compute_only:
            return {
                "_compute_only": True,
                "_fmt": "NVFP4",
                "_w_dq": w_work,
                "_nvfp4_global_real": nvfp4_global_real_override,
                "_input_scale": float(input_scale),
            }

        wp, ws, wg = quantize_dequantize_nvfp4(
            w_work, group_size=16,
            global_real_override=nvfp4_global_real_override,
        )
        return {
            "weight_packed": wp,
            "weight_scale": ws,
            "weight_global_scale": wg,
            # Required by vLLM's CompressedTensorsW4A4Nvfp4 process; see
            # compressed_tensors_w4a4_nvfp4.py:115. Without it vLLM
            # initializes input_global_scale to zeros and computes
            # 1/zero on activation quant → degenerate output.
            "input_global_scale": torch.tensor(
                [float(input_scale)], dtype=torch.float32,
            ),
        }
    if fmt in {"MXFP8", "MXFP8_E4M3"}:
        # MXFP8 does not use GPTQ-style error propagation by default; at 8-bit
        # the useful local knob is the E8M0 group scale. When scale_sweep is
        # enabled and cached activations are available, search nearby scale
        # exponents under the same activation/Fisher-weighted objective used
        # by the NVFP4 scale pass. This is still an exact vLLM MXFP8 artifact:
        # only the stored fp8 weights and uint8 E8M0 scales change.
        w_work = weight.to(torch.float32)
        acts_work = acts
        if (
            awq_enabled
            and linear_name is not None
            and linear_name in _AWQ_PROPER_SCALES
            and acts is not None
        ):
            s_cand = _AWQ_PROPER_SCALES[linear_name]
            if s_cand.numel() == w_work.shape[1]:
                awq_s = s_cand.to(device=w_work.device, dtype=torch.float32)
                acts_work = (
                    acts.to(torch.float32).reshape(-1, acts.shape[-1])
                    / awq_s.clamp_min(1e-12).unsqueeze(0)
                )
        if (scale_sweep_enabled and acts_work is not None
                and acts_work.shape[-1] == w_work.shape[1]):
            w, ws, _ = _mxfp8_scale_sweep_quantize(
                w_work,
                acts_work,
                group_size=32,
                clip_threshold=act_clip_threshold,
                clip_rescale=act_clip_rescale,
                fisher_row_weights=fisher_row_weights,
            )
        else:
            w, ws = quantize_dequantize_mxfp8(w_work, group_size=32)
        return {"weight": w, "weight_scale": ws}
    if fmt == "FP8_E4M3":
        w_work = weight.to(torch.float32)
        w, ws = quantize_dequantize_fp8_dynamic(w_work)
        return {"weight": w, "weight_scale": ws}
    if fmt == "MXFP4":
        w_work = weight.to(torch.float32)
        wp, ws = quantize_dequantize_mxfp4(w_work, group_size=32)
        return {"weight_packed": wp, "weight_scale": ws}
    if fmt == "BF16":
        return {"weight": weight.to(torch.bfloat16)}
    raise ValueError(f"unsupported format: {fmt}")


def _quantize_3d_packed(packed: torch.Tensor, fmt: str) -> dict[str, torch.Tensor]:
    """Compress a 3D packed-expert tensor `[E, M, N]` as a single
    batched op (per-expert independent scales).

    Returns tensors with leading expert dim preserved, matching what
    vLLM's `compressed_tensors_moe_w4a4_nvfp4` allocates internally
    (uint8 packed weights, fp8/uint8 per-group scales, per-expert
    global scales for NVFP4).
    """
    fmt = _canonical_export_format(fmt)
    if fmt == "BF16":
        return {"weight": packed.to(torch.bfloat16)}
    if fmt == "NVFP4":
        wp, ws, wg = quantize_dequantize_nvfp4_packed(packed, group_size=16)
        return {
            "weight_packed": wp,
            "weight_scale": ws,
            "weight_global_scale": wg,
        }
    if fmt == "MXFP8":
        w, ws = quantize_dequantize_mxfp8_packed(packed, group_size=32)
        return {"weight": w, "weight_scale": ws}
    if fmt == "MXFP4":
        wp, ws = quantize_dequantize_mxfp4_packed(packed, group_size=32)
        return {"weight_packed": wp, "weight_scale": ws}
    raise ValueError(f"unsupported format for packed-MoE: {fmt}")


def _finalize_compute_only(compute_dict: dict, *,
                           weight_override: torch.Tensor | None = None
                           ) -> dict[str, torch.Tensor]:
    """Pack a compute_only result from `_quantize_2d` into the final
    on-disk tensor dict. When `weight_override` is supplied (e.g. after
    block-output match modified the dequantized weight), pack that
    instead of the original `_w_dq`.

    Currently only NVFP4 is supported in compute_only mode. Other
    formats fall through to a clear error so a misuse fails loudly
    rather than silently silently corrupting the artifact.
    """
    fmt = compute_dict.get("_fmt")
    if fmt != "NVFP4":
        raise ValueError(
            f"_finalize_compute_only: only NVFP4 is supported "
            f"(got fmt={fmt}). Other formats should not be in "
            f"compute_only mode.")
    w = compute_dict["_w_dq"] if weight_override is None else weight_override
    nvfp4_global_real = compute_dict["_nvfp4_global_real"]
    input_scale = compute_dict["_input_scale"]

    wp, ws, wg = quantize_dequantize_nvfp4(
        w, group_size=16,
        global_real_override=nvfp4_global_real,
    )
    return {
        "weight_packed": wp,
        "weight_scale": ws,
        "weight_global_scale": wg,
        "input_global_scale": torch.tensor(
            [float(input_scale)], dtype=torch.float32,
        ),
    }


def _quantize_2d_group_same_shape(
    stacked_weights: torch.Tensor,
    fmt: str,
) -> dict[str, torch.Tensor]:
    """Compress a batch of same-shape 2D weights in one vectorized op.

    `stacked_weights` is `[B, out, in]`. Returned tensors keep the leading
    batch dimension so the caller can split them back to per-Linear keys.
    This is deliberately limited to RTN-only formats: activation-aware NVFP4
    remains scalar until its GPTQ/scale-sweep passes are vectorized too.
    """
    fmt = _canonical_export_format(fmt)
    if stacked_weights.dim() != 3:
        raise ValueError(
            "same-shape export grouping expects [B, out, in] weights; "
            f"got shape={tuple(stacked_weights.shape)}"
        )
    if fmt == "MXFP8":
        w, ws = quantize_dequantize_mxfp8_packed(
            stacked_weights.to(torch.float32), group_size=32,
        )
        return {"weight": w, "weight_scale": ws}
    raise ValueError(f"unsupported grouped 2D export format: {fmt}")


def _quantize_2d_nvfp4_group_batched(
    items: list,
    joint_globals: dict,
    device: torch.device,
    expert_chunk: int = 32,
) -> list[dict]:
    """Batched NVFP4 quantization for a same-shape group of Linears
    when activation-aware passes (GPTQ / scale_sweep) are enabled.

    Replaces the per-Linear `_quantize_2d` flow's slow steps (GPTQ +
    scale_sweep) with the batched analogs in
    `prismaquant.export_batched_gptq`. The fast steps (final NVFP4
    pack, input-global-scale lookup) stay per-Linear since they are
    already cheap.

    Items: list of `(full, emit_full, recipe_key, mod)` tuples. All
    `mod.weight` must share `(out, in)` shape. The function returns a
    list of compressed dicts in the same order, ready to be merged
    into the export's `out` dict by the caller.

    AWQ rescale is assumed to have been applied IN PLACE on
    `mod.weight` by `_awq_fold_layer_predecessors` before this is
    called; we therefore use `mod.weight` directly as the post-AWQ
    starting point for GPTQ. The reference weight passed to scale_sweep
    is the same post-AWQ weight (matching the per-Linear path's
    `weight.to(float32)` argument).
    """
    from .export_batched_gptq import (
        gptq_obs_rounding_nvfp4_batched,
        scale_sweep_nvfp4_batched,
    )

    n = len(items)
    if n == 0:
        return []

    # Stack post-AWQ weights into [E, out, in]. All shapes must match.
    weights = torch.stack(
        [it[3].weight.detach().to(torch.float32) for it in items], dim=0,
    ).to(device)
    reference_weights = weights.clone()  # pre-pass reference for scale_sweep

    # Per-Linear activation tensors (None where missing). When AWQ
    # has produced a per-Linear scale `awq_s`, divide the cached
    # activations by it — same semantics as `_acts_for_error_passes`
    # in the per-Linear path.
    acts_list: list = []
    for full, emit_full, recipe_key, mod in items:
        a = None
        if _CACHED_ACTIVATIONS is not None:
            raw = _CACHED_ACTIVATIONS.get(recipe_key)
            if raw is not None and raw.shape[-1] == mod.weight.shape[1]:
                a = raw.to(torch.float32).reshape(-1, raw.shape[-1])
                awq_s = _AWQ_PROPER_SCALES.get(recipe_key)
                if awq_s is not None:
                    a = a / awq_s.to(a.device).clamp_min(1e-12).unsqueeze(0)
        acts_list.append(a if a is not None else torch.zeros(
            0, weights.shape[2], dtype=torch.float32, device=device))

    # Per-Linear NVFP4 global_real overrides (from joint fused-sibling).
    # When recipe_key isn't in joint_globals, the batched path computes
    # per-Linear from the weights — pass `None` for that Linear. We
    # represent the override array as a [E] tensor with NaN for "no
    # override"; the batched function expects a single tensor of shape
    # [E], so we must split into "all overridden" or "none overridden"
    # groups within this function or fall back to per-Linear when mixed.
    overrides_list = [joint_globals.get(it[2]) for it in items]
    if all(v is not None for v in overrides_list):
        global_real_overrides = torch.stack(
            [v.to(device, dtype=torch.float32) for v in overrides_list]
        ).reshape(n)
    elif all(v is None for v in overrides_list):
        global_real_overrides = None
    else:
        # Mixed — split into homogeneous sub-groups and recurse.
        with_idx = [i for i, v in enumerate(overrides_list) if v is not None]
        without_idx = [i for i, v in enumerate(overrides_list) if v is None]
        results: list[dict] = [None] * n  # type: ignore[list-item]
        if with_idx:
            sub = [items[i] for i in with_idx]
            sub_results = _quantize_2d_nvfp4_group_batched(
                sub, joint_globals, device, expert_chunk=expert_chunk,
            )
            for i, r in zip(with_idx, sub_results):
                results[i] = r
        if without_idx:
            sub = [items[i] for i in without_idx]
            sub_results = _quantize_2d_nvfp4_group_batched(
                sub, joint_globals, device, expert_chunk=expert_chunk,
            )
            for i, r in zip(without_idx, sub_results):
                results[i] = r
        return results

    # Run the batched activation-aware passes. Match the per-Linear
    # `_quantize_2d` ordering: GPTQ → scale_sweep.
    # Codex review #46 batched extension: per-Linear damping sweep.
    # Run GPTQ at each candidate damp, measure activation-weighted
    # output MSE per Linear, keep the best per Linear. Cost is
    # n_candidates × the unswept GPTQ pass; gated by env so prod
    # default keeps the existing single-damp speed.
    if _ACT_AWARE_FLAGS["gptq"]:
        # Default ON (validated on Qwen3-0.6B audit). =0 to disable.
        damp_sweep_on = (
            os.environ.get("PRISMAQUANT_GPTQ_DAMP_SWEEP", "1") != "0")
        if damp_sweep_on:
            damp_candidates = (0.001, 0.005, 0.01, 0.05, 0.1)
            best_w = None
            best_err = None  # [E] of activation-weighted MSE
            # Pre-compute per-Linear column importance for the gate.
            col_imp = torch.empty(
                (n, weights.shape[2]), device=device, dtype=torch.float32)
            for j, a in enumerate(acts_list):
                if a is None or a.numel() == 0:
                    col_imp[j] = 1.0
                else:
                    col_imp[j] = _activation_col_importance_for_gptq(
                        a, weights.shape[2], device=device)
            for damp in damp_candidates:
                cand_w = gptq_obs_rounding_nvfp4_batched(
                    weights, acts_list,
                    damp=damp,
                    global_real_overrides=global_real_overrides,
                    expert_chunk=expert_chunk,
                )
                # Per-Linear activation-weighted MSE vs reference.
                diff = reference_weights - cand_w
                err = (col_imp.unsqueeze(1) * diff.pow(2)).sum(dim=(1, 2))
                if best_w is None:
                    best_w = cand_w
                    best_err = err
                else:
                    take = err < best_err
                    if take.any():
                        idx = take.nonzero(as_tuple=True)[0]
                        best_w[idx] = cand_w[idx]
                        best_err[idx] = err[idx]
            weights = best_w
        else:
            weights = gptq_obs_rounding_nvfp4_batched(
                weights, acts_list,
                global_real_overrides=global_real_overrides,
                expert_chunk=expert_chunk,
            )
    if _ACT_AWARE_FLAGS["scale_sweep"]:
        weights = scale_sweep_nvfp4_batched(
            weights, acts_list,
            reference_weights=reference_weights,
            global_real_overrides=global_real_overrides,
            expert_chunk=expert_chunk,
        )

    # Codex review #47 batched extension: per-Linear do-no-harm gate.
    # If the post-pass weight is worse on activation-weighted MSE than
    # a pure RTN of the original, swap that single Linear back to RTN.
    # Same default-on as the per-Linear path; PRISMAQUANT_DO_NO_HARM=0
    # disables. Cost: one RTN dequant + two MSE sums per Linear.
    if (_ACT_AWARE_FLAGS["gptq"]
            and os.environ.get("PRISMAQUANT_DO_NO_HARM", "1") != "0"):
        try:
            # Per-Linear activation column importance.
            col_imp = torch.empty(
                (n, weights.shape[2]), device=device, dtype=torch.float32)
            n_acts_avail = 0
            for j, a in enumerate(acts_list):
                if a is None or a.numel() == 0:
                    col_imp[j] = 1.0
                else:
                    col_imp[j] = _activation_col_importance_for_gptq(
                        a, weights.shape[2], device=device)
                    n_acts_avail += 1
            n_reverted = 0
            for i in range(n):
                if acts_list[i] is None or acts_list[i].numel() == 0:
                    continue  # no activations → can't gate; trust the pass
                override = overrides_list[i]
                w_rtn = _rtn_dequant_nvfp4(
                    reference_weights[i], group_size=16,
                    global_real_override=override,
                )
                ref_i = reference_weights[i]
                imp = col_imp[i]
                mse_pass = float(
                    (imp * (ref_i - weights[i]).pow(2).sum(dim=0)).sum())
                mse_rtn = float(
                    (imp * (ref_i - w_rtn).pow(2).sum(dim=0)).sum())
                if mse_rtn < mse_pass:
                    weights[i] = w_rtn
                    n_reverted += 1
            if n_reverted and os.environ.get(
                    "PRISMAQUANT_DO_NO_HARM_VERBOSE") == "1":
                print(f"[do-no-harm batched] reverted {n_reverted}/{n} "
                      f"Linears to RTN", flush=True)
        except Exception as _e:
            print(f"[do-no-harm batched] WARN failed: {_e}", flush=True)

    # Per-Linear final NVFP4 pack (cheap; reuses the existing function).
    out: list[dict] = []
    for i, (full, emit_full, recipe_key, mod) in enumerate(items):
        override = overrides_list[i]
        wp, ws, wg = quantize_dequantize_nvfp4(
            weights[i], group_size=16,
            global_real_override=override,
        )
        input_scale = (
            _INPUT_GLOBAL_SCALES.get(recipe_key) if _INPUT_GLOBAL_SCALES
            else None
        )
        if input_scale is None:
            input_scale = DEFAULT_INPUT_GLOBAL_SCALE
        out.append({
            "weight_packed": wp,
            "weight_scale": ws,
            "weight_global_scale": wg.reshape(1)
            if wg.dim() == 0 else wg,
            "input_global_scale": torch.tensor(
                [float(input_scale)], dtype=torch.float32),
        })
    return out


def _host_mem_available_bytes() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 1 << 30


def _export_vector_chunk_len(
    shape: tuple[int, int],
    max_items: int,
    device: torch.device,
) -> int:
    """Choose a conservative grouped-export chunk size.

    `PQ_EXPORT_VECTOR_CHUNK=<int>` pins the upper bound. The default `auto`
    keeps one path for all model sizes while scaling down when available
    memory is tight.
    """
    env = os.getenv("PQ_EXPORT_VECTOR_CHUNK", "auto").strip().lower()
    if env and env != "auto":
        try:
            cap = max(1, int(env))
        except ValueError:
            cap = 128
    else:
        cap = 128

    if device.type == "cuda":
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
        except RuntimeError:
            free_bytes = _host_mem_available_bytes()
    else:
        free_bytes = _host_mem_available_bytes()

    # Quantization creates grouped float32 views, integer code tensors, scale
    # tensors, and packed outputs. Budget for several live copies per item.
    per_item = max(1, int(math.prod(shape)) * 4)
    budget = max(16 << 20, min(int(free_bytes * 0.08), 2 << 30))
    by_mem = max(1, budget // max(per_item * 6, 1))
    return max(1, min(max_items, cap, by_mem))


# ---------------------------------------------------------------------------
# Fused-sibling joint NVFP4 scale (per-layer scope, used by the streaming
# materializer below). The whole-model variant `_compute_nvfp4_joint_global`
# lives above and is kept for the MTP path + unit tests.
# ---------------------------------------------------------------------------
_FUSED_SIBLINGS = {
    "q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv",
    "gate_proj": "gate_up", "up_proj": "gate_up",
    # MiniMax M2 MoE expert MLP uses `w1` (gate-equivalent) +
    # `w3` (up-equivalent) + `w2` (down-equivalent). vLLM's
    # NVFP4 MoE kernel fuses w1+w3 into a single packed weight at
    # load time and expects ONE shared `weight_global_scale`. The
    # original Qwen-style `gate_proj`/`up_proj` entries above don't
    # match MiniMax's naming; without these `w1`/`w3` entries every
    # expert ends up with mismatched per-Linear globals and vLLM
    # warns about reduced accuracy. `w2` has no sibling (it's the
    # down-projection, not part of a gate/up pair) and is excluded.
    "w1": "gate_up", "w3": "gate_up",
    # Qwen3.5/3.6 DeltaNet linear-attention pairs. vLLM fuses
    # `in_proj_qkv + in_proj_z → in_proj_qkvz` and
    # `in_proj_b + in_proj_a → in_proj_ba` at load time; the fused
    # packed Linear needs ONE shared NVFP4 `weight_global_scale`.
    # Omitting these triggers vLLM's
    # `compressed_tensors_w4a4_nvfp4.py:97` warning about reduced
    # accuracy from mismatched parallel-layer scales.
    "in_proj_qkv": "qkvz", "in_proj_z": "qkvz",
    "in_proj_b": "ba", "in_proj_a": "ba",
}


def _compute_layer_joint_nvfp4(layer_mod: nn.Module,
                               layer_qname: str,
                               assignment: dict[str, str],
                               profile,
                               ) -> dict[str, torch.Tensor]:
    """Return {recipe_key -> joint global scale} for NVFP4 fused-sibling
    groups inside this decoder layer. Only keys assigned NVFP4 get an
    override entry; the rest compute per-Linear scales at quantize time.

    Under proper AWQ, fused siblings' weights have already been
    pre-scaled in-place by `_awq_fold_layer_predecessors` (q/k/v or
    gate/up share a γ, so they all receive the same `s`). Reading
    `mod.weight` here returns the already-scaled weight, so
    `compute_nvfp4_global_real` naturally produces the correct joint
    global for the post-AWQ stored weight.

    Semantically equivalent to a scoped `_compute_nvfp4_joint_global`
    across just this layer's modules."""
    groups: dict[tuple[str, str], list[tuple[str, nn.Linear]]] = defaultdict(list)
    for sub_name, mod in layer_mod.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        last = sub_name.rsplit(".", 1)[-1]
        fam = _FUSED_SIBLINGS.get(last)
        if fam is None:
            continue
        parent = sub_name.rsplit(".", 1)[0] if "." in sub_name else ""
        groups[(parent, fam)].append((sub_name, mod))

    out: dict[str, torch.Tensor] = {}
    for (_, _), members in groups.items():
        fqn_fmt = []
        for sub_name, mod in members:
            full = f"{layer_qname}.{sub_name}" if sub_name else layer_qname
            recipe_key = profile.live_to_recipe_name(full)
            fmt = assignment.get(recipe_key)
            fqn_fmt.append((full, recipe_key, fmt, mod))
        fmts = {_canonical_export_format(f) for _, _, f, _ in fqn_fmt}
        if fmts != {"NVFP4"}:
            continue
        candidates = [
            compute_nvfp4_global_real(mod.weight.detach().float(),
                                      group_size=16)
            for _, _, _, mod in fqn_fmt
        ]
        joint = torch.stack(candidates).max()
        for full, recipe_key, _, _ in fqn_fmt:
            out[recipe_key] = joint
    return out


_SAFETENSORS_DTYPE_TO_TORCH = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}


def _build_source_dtype_map(
    model_to_shard: dict[str, str],
    model_to_ckpt: dict[str, str],
) -> dict[str, torch.dtype]:
    """Return live tensor qname -> dtype from source safetensors metadata."""
    from safetensors import safe_open

    by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for model_name, shard in model_to_shard.items():
        by_shard[shard].append((model_name, model_to_ckpt[model_name]))

    out: dict[str, torch.dtype] = {}
    for shard, pairs in by_shard.items():
        with safe_open(shard, framework="pt") as f:
            keys = set(f.keys())
            for model_name, ckpt_name in pairs:
                if ckpt_name not in keys:
                    continue
                label = f.get_slice(ckpt_name).get_dtype()
                dtype = _SAFETENSORS_DTYPE_TO_TORCH.get(label)
                if dtype is not None:
                    out[model_name] = dtype
    return out


def _dtype_hist_label(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "BF16"
    if dtype == torch.float16:
        return "FP16"
    if dtype == torch.float32:
        return "FP32"
    if dtype == torch.float64:
        return "FP64"
    if dtype == torch.float8_e4m3fn:
        return "FP8_E4M3"
    if dtype == torch.float8_e5m2:
        return "FP8_E5M2"
    return str(dtype).replace("torch.", "").upper()


def _passthrough_dtype(
    qname: str,
    source_dtype: torch.dtype | None = None,
    *,
    fallback_dtype: torch.dtype | None = None,
) -> torch.dtype:
    """Pick the storage dtype for a passthrough (non-quantized) param.

    Passthrough means source-preserving. Do not silently upcast norms or
    other parameters here; if a future recipe wants FP32 norms, it should
    request that as an explicit transform and record it in the manifest.
    """
    if source_dtype is not None:
        return source_dtype
    if fallback_dtype is not None:
        return fallback_dtype
    raise ValueError(f"missing source dtype for passthrough tensor {qname}")


def _passthrough_tensor(
    qname: str,
    tensor: torch.Tensor,
    source_dtype_by_name: dict[str, torch.dtype] | None = None,
) -> tuple[torch.Tensor, str]:
    dtype = _passthrough_dtype(
        qname,
        None if source_dtype_by_name is None else source_dtype_by_name.get(qname),
        fallback_dtype=tensor.dtype,
    )
    return tensor.detach().to(dtype).cpu(), _dtype_hist_label(dtype)


def _init_rotary_inplace(base_model: nn.Module, device: torch.device,
                         dtype: torch.dtype) -> None:
    """After init_empty_weights, rotary modules exist but their
    `inv_freq` buffers are on meta. Re-run the module's own rope init
    (which is deterministic from config) so `inv_freq` lives on the
    exec device with correct values — matching what `from_pretrained`
    would have produced."""
    from .layer_streaming import _get_rotary
    rotary = _get_rotary(base_model)
    if rotary is None:
        return
    cfg = getattr(rotary, "config", None)
    if cfg is None:
        return
    try:
        rope_init_fn = rotary.compute_default_rope_parameters
    except AttributeError:
        return
    if hasattr(rotary, "reset_rope_cache"):
        rotary.reset_rope_cache(device)
        return
    inv_freq, attention_scaling = rope_init_fn(cfg, device)
    rotary.register_buffer("inv_freq", inv_freq.to(dtype=torch.float32,
                                                   device=device),
                           persistent=False)
    if hasattr(rotary, "original_inv_freq"):
        rotary.register_buffer(
            "original_inv_freq",
            inv_freq.to(dtype=torch.float32, device=device).clone(),
            persistent=False)
    rotary.attention_scaling = attention_scaling


def _build_fp8_source_map(
    model_path: str, *, multimodal: bool = False,
) -> dict[str, tuple[str, str]]:
    """Scan the source safetensors index for native-FP8 block-scaled
    Linears and return `{live_base_name: (shard_path, ckpt_scale_inv_key)}`.

    A tensor qualifies as FP8-sourced when `<base>.weight` has a sibling
    `<base>.weight_scale_inv` in the index (the 128×128 block-scale
    convention MiniMax-M2, DeepSeek-V3, and NVIDIA FP8 checkpoints use).
    The returned keys are the LIVE-MODEL attribute paths (i.e., the same
    form as `full` in the per-layer loop), obtained by applying the same
    source → live name rewrite that `layer_streaming._build_weight_map`
    performs for the `.weight` tensors — so the exporter can look up
    directly by `live_base` without re-running the rewrite.

    `multimodal` must match what was passed to `_build_weight_map`:
    text-only path strips `model.language_model.` prefix; multimodal
    preserves it. (MiniMax-M2 is text-only; set False.)

    Returns `{}` when the source has no `.weight_scale_inv` sibling for
    any `.weight` — i.e., the source is not FP8-block quantized. In that
    case the FP8_SOURCE format is inert (allocator's passthrough-
    integrity filter drops it from every Linear's candidate set).
    """
    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    if not os.path.exists(idx_path):
        single = os.path.join(model_path, "model.safetensors")
        if not os.path.exists(single):
            return {}
        from safetensors import safe_open
        with safe_open(single, framework="pt") as f:
            raw = {k: single for k in f.keys()}
    else:
        with open(idx_path) as f:
            raw = json.load(f)["weight_map"]

    def _rename(k: str) -> str | None:
        # Mirror `layer_streaming._rename_text_only`, but WITHOUT the
        # `.weight_scale_inv` drop — we need those keys preserved.
        if not multimodal:
            if (k.startswith("model.visual.")
                    or k.startswith("model.audio_tower.")
                    or k.startswith("model.vision_tower.")
                    or k.startswith("model.embed_vision.")
                    or k.startswith("model.embed_audio.")
                    or k.startswith("mtp.")):
                return None
            if k.startswith("model.language_model."):
                return "model." + k[len("model.language_model."):]
            return k
        # multimodal umbrella
        if k.startswith("mtp."):
            return None
        return k

    # Group by `<live_base>`: the live-model qname without `.weight` /
    # `.weight_scale_inv` suffix.
    bases: dict[str, dict[str, tuple[str, str]]] = {}
    for ck_key, shard in raw.items():
        for suffix in (".weight_scale_inv", ".weight"):
            if ck_key.endswith(suffix):
                ck_base = ck_key[: -len(suffix)]
                live_base = _rename(ck_base)
                if live_base is None:
                    break
                bases.setdefault(live_base, {})[suffix[1:]] = (
                    os.path.join(model_path, shard), ck_key,
                )
                break

    out: dict[str, tuple[str, str]] = {}
    for live_base, kinds in bases.items():
        if "weight" in kinds and "weight_scale_inv" in kinds:
            # Only the scale_inv half is new information — the `.weight`
            # shard+ckpt_key is already in `weight_ckpt` from the main
            # loader. Callers combine the two.
            shard, ckpt_scale_inv_key = kinds["weight_scale_inv"]
            out[live_base] = (shard, ckpt_scale_inv_key)
    return out


def materialize_tensors_streaming(
    model_path: str,
    assignment: dict[str, str],
    *,
    profile,
    bf16_passthrough: set[str],
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cuda"),
    offload_folder: str | None = None,
    prune_manifest: dict[str, dict] | None = None,
    tensor_sink: Callable[[dict[str, torch.Tensor]], None] | None = None,
    export_cache_dir: str | None = None,
    halo_R: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Stream decoder layers through quantize → emit → unload. Never
    holds the full model in memory. Small models still exercise this
    path — the LayerCache just keeps everything resident, so load/
    unload degenerates to a no-op.

    Output: `(out_tensors, hist)` matching the shape the monolithic
    materialize used to return, ready for `write_sharded_safetensors`.
    When `tensor_sink` is supplied, each emitted head/layer batch is
    passed to the sink and cleared immediately; the returned tensor dict
    is then intentionally empty."""
    if prune_manifest:
        raise_expert_prune_disabled("streaming export prune manifest")
    from transformers import AutoConfig, AutoModelForCausalLM

    from .layer_streaming import (
        _build_fp8_scale_inv_map,
        _build_install_resolver,
        _build_weight_map,
        _fast_install,
        _get_layer_list,
        _head_prefixes,
        _materialize,
        _read_layer_to_device,
        _resolve_base_prefix,
        _unload,
    )
    from .sensitivity_probe import stage_text_only

    # ----- 1. Meta skeleton + manual head materialization -----
    # Pure `init_empty_weights` path — avoids accelerate's
    # `from_pretrained` which would write ~244 GB of offload files to
    # disk on Qwen3.5-122B before we ever read them. Instead we:
    #   (a) build the full skeleton on meta (0 bytes),
    #   (b) read head/embed/norm/lm_head tensors directly from the
    #       source safetensors and install on the exec device,
    #   (c) re-run rotary's init_fn to populate `inv_freq` (not in
    #       state_dict — computed from config),
    #   (d) leave decoder layers on meta until the per-layer loop
    #       streams them in.
    staged = stage_text_only(model_path)
    config = AutoConfig.from_pretrained(staged, trust_remote_code=True)
    # _init_weights is globally no-op'd by prismaquant.__init__'s
    # _polyfill_transformers (wasted work + transformers-5.x compat
    # landmine on remote modeling files).
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_model, layers = _get_layer_list(model)
    base_prefix = _resolve_base_prefix(model, base_model)
    num_layers = len(layers)
    layers_prefix = f"{base_prefix}.layers." if base_prefix else "layers."

    weight_shard, weight_ckpt = _build_weight_map(model_path)
    source_dtype_by_name = _build_source_dtype_map(weight_shard, weight_ckpt)
    # Native-FP8 dequant map, keyed by live weight-qname. Passed to
    # every `_read_layer_to_device` / `_materialize` call so fp8 source
    # weights land on the module as TRUE dequanted bf16 — not raw fp8
    # codes (range ±448) cast to bf16. Every downstream pass
    # (_quantize_2d for non-passthrough formats, probe Fisher, cost
    # RTN) then operates on the real weight values instead of scaled-
    # by-hidden-factor codes. Empty dict for BF16-native checkpoints.
    fp8_scale_inv_map = _build_fp8_scale_inv_map(model_path)
    if fp8_scale_inv_map:
        print(f"[export-stream] fp8 scale_inv map: "
              f"{len(fp8_scale_inv_map)} weights will be dequanted "
              f"inline at layer-load", flush=True)

    # FP8_SOURCE passthrough-emit map: keyed by live base name (no
    # `.weight` suffix), used by the `fmt == 'FP8_SOURCE'` emit branch
    # to copy source fp8 + scale_inv bytes verbatim into the output.
    # Distinct key format from the loader-side dequant map above.
    fp8_source_map = _build_fp8_source_map(model_path)
    prune_by_parent = _index_prune_by_parent(prune_manifest or {})
    if prune_by_parent:
        n_pruned_total = sum(
            e["num_experts_orig"] - e["num_experts_kept"]
            for e in prune_by_parent.values()
        )
        print(
            f"[export-stream] prune manifest: {len(prune_by_parent)} "
            f"MoE layers, {n_pruned_total} experts dropped total",
            flush=True,
        )
    if fp8_source_map:
        print(f"[export-stream] fp8 source-emit map: {len(fp8_source_map)} "
              f"Linears available for FP8_SOURCE passthrough", flush=True)

    # Materialize head (embed + norm + lm_head). These are in the
    # safetensors and get populated via `set_module_tensor_to_device`.
    print(f"[export-stream] base_prefix={base_prefix!r}  layers={num_layers}",
          flush=True)
    t0 = time.time()
    head_pfxs = _head_prefixes(None, base_prefix)
    loaded_n = _materialize(model, head_pfxs, weight_shard, weight_ckpt,
                            device, dtype,
                            fp8_scale_inv_map=fp8_scale_inv_map)

    # Rotary's `inv_freq` isn't in the state_dict — compute from config.
    _init_rotary_inplace(base_model, device, dtype)
    print(f"[export-stream] head materialized ({loaded_n} tensors, rotary "
          f"re-init) in {time.time()-t0:.1f}s", flush=True)

    out: dict[str, torch.Tensor] = {}
    hist: Counter = Counter()
    unmapped_keys: list[str] = []

    # ----- 2. Head / embed / norm / lm_head / rotary passthrough -----
    # These are resident on `device` already. Emit as source-dtype
    # passthrough UNLESS `lm_head` (or similar) is explicitly in the
    # assignment.
    t_head = time.time()

    # HALO rotation on the head section (#4). Folds final_norm gamma into
    # lm_head and right-rotates embedding + lm_head so the residual
    # stream starts in the rotated frame. Per-layer rotation continues
    # in the streaming loop below. See prismaquant/halo.py.
    if halo_R is not None:
        from .halo import apply_halo_to_head
        # Resolve embed/norm qnames from the resolved base_prefix —
        # multimodal Qwen has body at model.language_model.*, dense
        # transformer-style models have body at model.*.
        _embed_qname = (f"{base_prefix}.embed_tokens"
                        if base_prefix else "model.embed_tokens")
        _final_norm_qname = (f"{base_prefix}.norm"
                             if base_prefix else "model.norm")
        n_head = apply_halo_to_head(
            model, halo_R,
            embed_qname=_embed_qname,
            lm_head_qname=profile.lm_head_name(),
            final_norm_qname=_final_norm_qname,
            strict=True,
        )
        print(f"[halo] head rotation: {n_head} tensors "
              f"(embed={_embed_qname}, norm={_final_norm_qname})",
              flush=True)

    def _emit_head_param(full_qname: str, param: nn.Parameter):
        recipe_key = profile.live_to_recipe_name(full_qname)
        # Recipe keys are module qnames (e.g. "lm_head"), not parameter
        # qnames ("lm_head.weight"). Strip the trailing `.weight` so the
        # assignment lookup hits — otherwise head params always fall
        # through to source-dtype passthrough regardless of what the
        # allocator chose for them.
        if recipe_key.endswith(".weight"):
            recipe_key = recipe_key[:-len(".weight")]
        recipe_fmt = assignment.get(recipe_key)
        fmt = recipe_fmt
        # Respect the passthrough set (e.g. `--ignore lm_head`) even if
        # the allocator assigned NVFP4/MXFP8 to this head module. See
        # the --ignore docstring for why lm_head is passthrough by
        # default despite vLLM rejecting quantized ParallelLMHead.
        if recipe_key in bf16_passthrough:
            fmt = "BF16"
        if fmt is not None:
            fmt = _canonical_export_format(fmt)
        if fmt == "FP8_SOURCE":
            raise NotImplementedError(
                f"[export-stream] FP8_SOURCE not wired for head params "
                f"(at {full_qname}). Native-FP8 checkpoints (MiniMax, "
                f"DeepSeek) keep lm_head/embed/norm in BF16 — the "
                f"allocator's passthrough-integrity filter should reject "
                f"FP8_SOURCE for these. If a future model ships FP8 "
                f"head weights, add the passthrough path here.")
        if fmt is not None and fmt != "BF16":
            joint = None
            compressed = _pack_production_cached_2d(
                recipe_key,
                recipe_fmt if recipe_fmt is not None else fmt,
                nvfp4_global_real_override=joint,
                device=device,
            )
            if compressed is None:
                compressed = _quantize_2d(
                    param.detach().float(), fmt,
                    nvfp4_global_real_override=joint,
                    linear_name=recipe_key,
                )
            for suffix, t in compressed.items():
                base_name = (full_qname[:-len(".weight")]
                             if full_qname.endswith(".weight")
                             else full_qname)
                out_key = (base_name
                           if suffix == "weight"
                           else f"{base_name}.{suffix}")
                out[out_key] = t.cpu()
            hist[("head", fmt)] += 1
        else:
            out[full_qname], label = _passthrough_tensor(
                full_qname, param, source_dtype_by_name)
            hist[("head_passthrough", label)] += 1

    for name, p in model.named_parameters():
        if p.is_meta:
            continue  # only head/embed/norm/lm_head resident here
        if name.startswith(layers_prefix):
            continue
        _emit_head_param(name, p)

    for mod_name, mod in model.named_modules():
        non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
        for buf_name, buf in mod.named_buffers(recurse=False):
            if buf_name in non_persistent:
                continue
            if buf.is_meta:
                continue
            full = f"{mod_name}.{buf_name}" if mod_name else buf_name
            if full.startswith(layers_prefix):
                continue
            if full in out:
                continue
            out[full], label = _passthrough_tensor(
                full, buf, source_dtype_by_name)
            hist[("head_buffer", label)] += 1
    print(f"[export-stream] head+embed+norm+lm_head passthrough: "
          f"{time.time()-t_head:.1f}s  keys={len(out)}", flush=True)
    if tensor_sink is not None:
        tensor_sink(out)
        out = {}

    # ----- 3. Per-layer streaming quantize loop -----
    # v25: per-layer cache. When --export-cache-dir is set, each
    # layer's emitted tensor dict is torch.save'd to a per-layer file
    # AFTER quantization succeeds. On a restart the loop checks each
    # layer's cache file and SKIPS the quantization work for any layer
    # already cached — instead loads the saved dict and replays it
    # into tensor_sink. Recovers full progress from a mid-flight kill.
    cache_path = Path(export_cache_dir) if export_cache_dir else None
    if cache_path is not None:
        cache_path.mkdir(parents=True, exist_ok=True)

        # Cache fingerprint (codex review #2): bind the cache to the
        # quality-affecting state. If any of these change between runs,
        # the cache is silently wrong because the saved layer tensors
        # were quantized under a different recipe. Write/check a
        # manifest.json; mismatch invalidates the cache wholesale.
        import hashlib
        import json as _json
        fp_state = {
            "halo_R_present": halo_R is not None,
            "halo_R_shape": (
                list(halo_R.shape) if halo_R is not None else None),
            "halo_R_hash": (
                hashlib.sha256(
                    halo_R.detach().cpu().contiguous().numpy().tobytes()
                ).hexdigest()[:16] if halo_R is not None else None),
            "PRISMAQUANT_DO_NO_HARM": os.environ.get(
                "PRISMAQUANT_DO_NO_HARM", "1"),
            "PRISMAQUANT_GPTQ_DAMP_SWEEP": os.environ.get(
                "PRISMAQUANT_GPTQ_DAMP_SWEEP", "1"),
            "PRISMAQUANT_ACT_CLIP_QUANTILE": os.environ.get(
                "PRISMAQUANT_ACT_CLIP_QUANTILE", "0.999"),
            "PRISMAQUANT_BLOCK_OUTPUT_MATCH": os.environ.get(
                "PRISMAQUANT_BLOCK_OUTPUT_MATCH", "1"),
            "PRISMAQUANT_BATCHED_NVFP4_EXPORT": os.environ.get(
                "PRISMAQUANT_BATCHED_NVFP4_EXPORT", "1"),
            NVFP4_SCALE_RULE_ENV: _nvfp4_scale_rule_from_env(),
            "ACT_AWARE_FLAGS": dict(sorted(_ACT_AWARE_FLAGS.items())),
            "activation_cache_fingerprint": _ACTIVATION_CACHE_FINGERPRINT,
            "production_cache_fingerprint": _PRODUCTION_CACHE_FINGERPRINT,
        }
        # Hash the assignment dict (layer_config recipe) too — recipe
        # changes invalidate per-Linear quantization output.
        try:
            fp_state["assignment_hash"] = hashlib.sha256(
                _json.dumps(assignment, sort_keys=True).encode()
            ).hexdigest()[:16]
        except Exception:
            fp_state["assignment_hash"] = None

        manifest_path = cache_path / "manifest.json"
        if manifest_path.exists():
            try:
                with manifest_path.open() as _f:
                    prev = _json.load(_f)
                if prev != fp_state:
                    diff_keys = sorted(
                        set(prev.keys()) | set(fp_state.keys())
                    )
                    diffs = [
                        k for k in diff_keys
                        if prev.get(k) != fp_state.get(k)
                    ]
                    print(f"[export-stream] cache fingerprint MISMATCH "
                          f"(differs in: {diffs}); invalidating cache",
                          flush=True)
                    for _f in cache_path.glob("layer_*.pt"):
                        _f.unlink()
                    with manifest_path.open("w") as _f:
                        _json.dump(fp_state, _f, indent=2)
                else:
                    print(f"[export-stream] cache fingerprint match — "
                          f"resumable from {len(list(cache_path.glob('layer_*.pt')))} "
                          f"layers", flush=True)
            except Exception as _e:
                print(f"[export-stream] cache manifest unreadable "
                      f"({_e}); invalidating cache", flush=True)
                for _f in cache_path.glob("layer_*.pt"):
                    _f.unlink()
                with manifest_path.open("w") as _f:
                    _json.dump(fp_state, _f, indent=2)
        else:
            with manifest_path.open("w") as _f:
                _json.dump(fp_state, _f, indent=2)
            print(f"[export-stream] wrote cache fingerprint to {manifest_path}",
                  flush=True)

    def _layer_cache_file(L: int) -> Path | None:
        return None if cache_path is None else cache_path / f"layer_{L:03d}.pt"

    t_layers = time.time()
    cache_hits = 0
    for L in range(num_layers):
        if tensor_sink is not None:
            out = {}
        layer_t0 = time.time()
        layer_qname = f"{layers_prefix}{L}".rstrip(".")
        if layer_qname.endswith("."):
            layer_qname = layer_qname[:-1]
        if _PRODUCTION_WEIGHT_CACHE is not None:
            layer_recipe_prefix = profile.live_to_recipe_name(layer_qname)
            prefetched = _production_cache_prefetch_assignment(
                assignment,
                prefix=layer_recipe_prefix,
            )
            if prefetched and (L % 4 == 0 or L == num_layers - 1):
                print(
                    f"[export-stream] layer {L:02d} production-cache "
                    f"prefetch={prefetched}",
                    flush=True,
                )

        # v25: cache hit — skip quantization, replay cached tensor dict.
        cf = _layer_cache_file(L)
        if cf is not None and cf.exists():
            cached = torch.load(str(cf), weights_only=False, map_location="cpu")
            if tensor_sink is not None:
                tensor_sink(cached)
            else:
                out.update(cached)
            cache_hits += 1
            if L % 4 == 0 or L == num_layers - 1:
                print(f"[export-stream] layer {L:02d}  CACHED "
                      f"keys={len(cached)}", flush=True)
            del cached
            continue

        # 3a. Load layer from safetensors (direct to device). When
        # `fp8_scale_inv_map` is non-empty, the loader applies the
        # 128x128 block dequant inline, so `mod.weight` receives the
        # true dequanted weight rather than raw fp8 codes cast to bf16.
        load_t0 = time.time()
        tensors = _read_layer_to_device(
            f"{layers_prefix}{L}.", weight_shard, weight_ckpt, dtype, device,
            fp8_scale_inv_map=fp8_scale_inv_map)
        resolver = _build_install_resolver(model, layer_qname)
        _fast_install(resolver, tensors, device, model=model)
        load_s = time.time() - load_t0

        layer_mod = model.get_submodule(layer_qname)

        # HALO per-layer rotation (#4). Applied AFTER weights are
        # on-device but BEFORE quantization passes so the rotated
        # weights are what GPTQ/scale_sweep target. Folds the layer's
        # input_layernorm + post_attention_layernorm gammas into
        # downstream Linears, then right-rotates q/k/v/gate/up and
        # left-rotates o_proj/down_proj. No effect when halo_R is None.
        if halo_R is not None:
            from .halo import apply_halo_to_layer
            n_rotated = apply_halo_to_layer(model, layer_mod, layer_qname,
                                            halo_R, strict=True)
            if n_rotated:
                print(f"[halo] layer {L:02d}: rotated {n_rotated} linears",
                      flush=True)

        # 3b. Proper-AWQ fold pass — modifies predecessor RMSNorm γ
        # AND every reader's weight (nn.Linear + packed experts)
        # IN-PLACE so the matmul identity `(W*s) @ (γ/s · x) = W·γ·x`
        # holds at runtime regardless of each reader's assigned format.
        # Must run BEFORE the fused-sibling joint NVFP4 pass and BEFORE
        # any `_quantize_2d` call so downstream passes see post-AWQ
        # weights. Returned dict maps NVFP4 Linear recipe_keys → `s`,
        # used only for dividing cached activations in GPTQ / act-
        # weighted rounding (runtime sees `a/s` after γ-fold, so the
        # error-minimization passes must too).
        global _AWQ_PROPER_SCALES
        if (_ACT_AWARE_FLAGS.get("awq")
                and _CACHED_ACTIVATIONS is not None):
            layer_scales = _awq_fold_layer_predecessors(
                layer_mod, layer_qname, assignment, profile,
                _CACHED_ACTIVATIONS, device,
            )
            _AWQ_PROPER_SCALES.update(layer_scales)
        elif (
            _ACT_AWARE_FLAGS.get("awq")
            and _PRODUCTION_WEIGHT_CACHE is not None
            and getattr(_PRODUCTION_WEIGHT_CACHE, "awq_scales", None)
        ):
            layer_scales = _awq_fold_layer_precomputed_scales(
                layer_mod,
                layer_qname,
                assignment,
                profile,
                getattr(_PRODUCTION_WEIGHT_CACHE, "awq_scales", {}) or {},
                device,
            )
            _AWQ_PROPER_SCALES.update(layer_scales)
        else:
            layer_scales = {}

        # 3b'. Joint NVFP4 scales across fused siblings in this layer.
        # Proper-AWQ pre-scaling has already been applied in-place by
        # `_awq_fold_layer_predecessors`, so `mod.weight` is the post-
        # AWQ weight. `_compute_layer_joint_nvfp4` reads those
        # weights directly — no separate awq_scales kwarg needed.
        joint_globals = _compute_layer_joint_nvfp4(
            layer_mod, layer_qname, assignment, profile,
        )

        # 3c. Emit Linears.
        covered: set[str] = set()
        linear_count = 0
        grouped_linears: dict[
            tuple[str, tuple[int, int]],
            list[tuple[str, str, str, nn.Linear]]  # (full, emit_full, recipe_key, mod)
        ] = defaultdict(list)
        # v23 (opt-in): batch NVFP4 same-shape Linears when act-aware
        # passes (GPTQ / scale_sweep) are on. Activated by env var
        # PRISMAQUANT_BATCHED_NVFP4_EXPORT=1 — disabled by default while
        # the path is being validated against the per-Linear baseline.
        # When inactive, NVFP4 Linears go through the per-Linear
        # `_quantize_2d` exactly as before.
        grouped_nvfp4_batched: dict[
            tuple[int, int],
            list[tuple[str, str, str, nn.Linear]]
        ] = defaultdict(list)
        # v26: default ON. Set PRISMAQUANT_BATCHED_NVFP4_EXPORT=0 to revert
        # to per-Linear NVFP4 quantization (slower but provably correct).
        _raw_batched = os.environ.get("PRISMAQUANT_BATCHED_NVFP4_EXPORT")
        _batched_env_on = (
            True if _raw_batched is None
            else _raw_batched not in ("0", "", "false", "False", "FALSE", "no", "NO")
        )
        _batched_nvfp4_enabled = (
            _batched_env_on
            and (_ACT_AWARE_FLAGS["gptq"] or _ACT_AWARE_FLAGS["scale_sweep"])
            and _CACHED_ACTIVATIONS is not None
        )

        # #12 Block-output match deferred-pack list. Per-layer scope.
        _BLOCK_COMPUTE_PENDING: list[dict] = []
        # Capture FP16 snapshots of the layer's standard block Linears
        # so we can run a reference (pre-quantization) forward pass for
        # block-output match. Cheap: a layer's q/k/v/o + gate/up/down at
        # FP32 ≈ 64-128 MB.
        _FP16_BLOCK_SNAPSHOTS: dict[str, torch.Tensor] = {}
        if os.environ.get("PRISMAQUANT_BLOCK_OUTPUT_MATCH", "1") != "0":
            for _sn, _m in layer_mod.named_modules():
                if not isinstance(_m, nn.Linear):
                    continue
                _leaf = _sn.rsplit(".", 1)[-1] if _sn else ""
                if _leaf in (
                    "q_proj", "k_proj", "v_proj", "o_proj", "out_proj",
                    "gate_proj", "up_proj", "down_proj",
                ):
                    _FP16_BLOCK_SNAPSHOTS[_sn] = _m.weight.detach().clone()

        for sub_name, mod in layer_mod.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            linear_count += 1
            full = f"{layer_qname}.{sub_name}"

            # Prune-aware routing: resolve once per Linear. Actions:
            #   "router"  → shrink output dim to kept experts + BF16-emit
            #   "drop"    → pruned expert; do not emit this Linear at all
            #   "reindex" → kept expert; rewrite qname eid and continue
            #               through the normal emit path
            prune_action = _resolve_linear_prune_action(full, prune_by_parent)
            if prune_action is not None:
                kind, p_entry = prune_action
                if kind == "router":
                    if not mod.weight.is_meta:
                        w_shrunk = _shrink_router_weight(mod, p_entry)
                        out[f"{full}.weight"], label = _passthrough_tensor(
                            f"{full}.weight", w_shrunk, source_dtype_by_name)
                        if mod.bias is not None and not mod.bias.is_meta:
                            b_idx = torch.as_tensor(
                                p_entry["kept_expert_ids"], dtype=torch.long,
                                device=mod.bias.device,
                            )
                            out[f"{full}.bias"], _ = _passthrough_tensor(
                                f"{full}.bias",
                                mod.bias.detach().index_select(0, b_idx),
                                source_dtype_by_name,
                            )
                        hist[("linear", f"{label}_router_shrunk")] += 1
                        covered.add(full)
                    continue
                if kind == "drop":
                    # Skip pruned expert entirely. Mark covered so the
                    # residual-params loop doesn't re-emit its bias as
                    # a leftover buffer.
                    hist[("linear", "PRUNED")] += 1
                    covered.add(full)
                    continue
                # kind == "reindex": emit under the reindexed qname.
                emit_full = p_entry["new_full"]
            else:
                emit_full = full

            recipe_key = profile.live_to_recipe_name(full)
            recipe_fmt = assignment.get(recipe_key)
            fmt = _canonical_export_format(recipe_fmt) if recipe_fmt is not None else None
            source_weight_key = f"{full}.weight"
            source_weight_dtype = source_dtype_by_name.get(source_weight_key)
            source_is_fp8_scaled = (
                source_weight_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
                and source_weight_key in fp8_scale_inv_map
            )
            if (source_is_fp8_scaled
                    and (fmt is None
                         or fmt == "BF16"
                         or recipe_key in bf16_passthrough)):
                fmt = "FP8_SOURCE"
            if fmt is None:
                # No assignment -> source-dtype passthrough.
                if not mod.weight.is_meta:
                    out[f"{emit_full}.weight"], label = _passthrough_tensor(
                        source_weight_key, mod.weight, source_dtype_by_name)
                    if mod.bias is not None and not mod.bias.is_meta:
                        out[f"{emit_full}.bias"], _ = _passthrough_tensor(
                            f"{full}.bias", mod.bias, source_dtype_by_name)
                    hist[("linear", label)] += 1
                    covered.add(full)
                continue

            if fmt == "BF16" or recipe_key in bf16_passthrough:
                out[f"{emit_full}.weight"], label = _passthrough_tensor(
                    source_weight_key, mod.weight, source_dtype_by_name)
                if mod.bias is not None:
                    out[f"{emit_full}.bias"], _ = _passthrough_tensor(
                        f"{full}.bias", mod.bias, source_dtype_by_name)
                hist[("linear", label)] += 1
                covered.add(full)
                continue

            if fmt == "FP8_SOURCE":
                # Passthrough: copy source `.weight` (fp8_e4m3fn) and
                # `.weight_scale_inv` (fp32, 128×128 block) verbatim.
                # The live model holds a BF16 dequant of the source
                # tensor — skip it and go back to the safetensors.
                scale_entry = fp8_source_map.get(full)
                weight_ckpt_key = weight_ckpt.get(f"{full}.weight")
                weight_shard_path = weight_shard.get(f"{full}.weight")
                if (scale_entry is None or weight_ckpt_key is None
                        or weight_shard_path is None):
                    raise RuntimeError(
                        f"[export-stream] FP8_SOURCE assigned to {full} "
                        f"but source is missing `.weight_scale_inv` "
                        f"(scale={scale_entry}, weight_shard="
                        f"{weight_shard_path}). The allocator's "
                        f"passthrough-integrity filter should have "
                        f"prevented this — source manifest is out of "
                        f"sync with the actual checkpoint.")
                scale_shard, scale_ckpt_key = scale_entry
                from safetensors import safe_open
                with safe_open(weight_shard_path, framework="pt") as sf:
                    w_fp8 = sf.get_tensor(weight_ckpt_key)
                    # Common case: scale lives in the same shard. Avoid
                    # a second `safe_open` when we can satisfy both
                    # reads from one file handle.
                    if scale_shard == weight_shard_path:
                        w_scale = sf.get_tensor(scale_ckpt_key)
                    else:
                        w_scale = None
                if w_scale is None:
                    with safe_open(scale_shard, framework="pt") as sf:
                        w_scale = sf.get_tensor(scale_ckpt_key)
                # Sanity check: source dtype must be fp8_e4m3fn; scale
                # must be fp32. Any deviation means the FP8_SOURCE
                # format is being misapplied.
                if w_fp8.dtype != torch.float8_e4m3fn:
                    raise RuntimeError(
                        f"[export-stream] FP8_SOURCE: expected "
                        f"fp8_e4m3fn at {weight_ckpt_key}, got "
                        f"{w_fp8.dtype}")
                out[f"{emit_full}.weight"] = w_fp8.cpu().contiguous()
                out[f"{emit_full}.weight_scale"] = w_scale.to(
                    torch.float32).cpu().contiguous()
                if mod.bias is not None and not mod.bias.is_meta:
                    out[f"{emit_full}.bias"], _ = _passthrough_tensor(
                        f"{full}.bias", mod.bias, source_dtype_by_name)
                hist[("linear", "FP8_SOURCE")] += 1
                covered.add(full)
                continue

            override = joint_globals.get(recipe_key) if fmt == "NVFP4" else None
            cached_compressed = _pack_production_cached_2d(
                recipe_key,
                recipe_fmt if recipe_fmt is not None else fmt,
                nvfp4_global_real_override=override,
                device=device,
            )
            if cached_compressed is not None:
                for suffix, t in cached_compressed.items():
                    out[f"{emit_full}.{suffix}"] = t.cpu()
                if mod.bias is not None:
                    out[f"{emit_full}.bias"], _ = _passthrough_tensor(
                        f"{full}.bias", mod.bias, source_dtype_by_name)
                hist[("linear", f"{fmt}_PRODUCTION_CACHE")] += 1
                covered.add(full)
                continue

            if fmt == "MXFP8" and mod.weight.dim() == 2:
                shape = (int(mod.weight.shape[0]), int(mod.weight.shape[1]))
                grouped_linears[(fmt, shape)].append((full, emit_full, recipe_key, mod))
                continue

            # v23: route NVFP4 same-shape Linears through the batched
            # GPTQ + scale_sweep path when env-gated and act-aware.
            if (_batched_nvfp4_enabled
                    and fmt == "NVFP4"
                    and mod.weight.dim() == 2):
                shape = (int(mod.weight.shape[0]), int(mod.weight.shape[1]))
                grouped_nvfp4_batched[shape].append(
                    (full, emit_full, recipe_key, mod))
                continue

            # #12 Block-output match: when enabled AND this is a
            # standard "block" Linear (q/k/v/o or gate/up/down) on
            # NVFP4, defer the final pack so we can refine its
            # dequantized weight using block-level output MSE before
            # freezing it into FP4 codes. The compute_dict + post-pack
            # state is saved into _BLOCK_COMPUTE_PENDING; the post-loop
            # phase invokes refine_block_scales then _finalize_compute_only.
            sub_leaf = sub_name.rsplit(".", 1)[-1] if sub_name else ""
            is_block_linear = (
                fmt == "NVFP4"
                and os.environ.get("PRISMAQUANT_BLOCK_OUTPUT_MATCH", "1") != "0"
                and sub_leaf in (
                    "q_proj", "k_proj", "v_proj", "o_proj", "out_proj",
                    "gate_proj", "up_proj", "down_proj",
                )
            )
            if is_block_linear:
                compute_dict = _quantize_2d(
                    mod.weight.detach().float(), fmt,
                    nvfp4_global_real_override=override,
                    linear_name=recipe_key,
                    compute_only=True,
                )
                _BLOCK_COMPUTE_PENDING.append({
                    "full": full, "emit_full": emit_full,
                    "sub_name": sub_name, "sub_leaf": sub_leaf, "mod": mod,
                    "compute_dict": compute_dict, "fmt": fmt,
                })
                continue  # skip immediate emit; finalized post-loop

            compressed = _quantize_2d(
                mod.weight.detach().float(), fmt,
                nvfp4_global_real_override=override,
                linear_name=recipe_key,
            )
            for suffix, t in compressed.items():
                out[f"{emit_full}.{suffix}"] = t.cpu()
            if mod.bias is not None:
                out[f"{emit_full}.bias"], _ = _passthrough_tensor(
                    f"{full}.bias", mod.bias, source_dtype_by_name)
            hist[("linear", fmt)] += 1
            covered.add(full)

        # RTN-only formats can be emitted in same-shape batches. MiniMax has
        # hundreds of expert Linears per layer with identical shapes; doing
        # those one at a time keeps the export CPU/Python-bound even though the
        # math itself is vectorized.
        export_dev = torch.device(device)
        for (fmt, shape), items in grouped_linears.items():
            chunk_len = _export_vector_chunk_len(shape, len(items), export_dev)
            for start in range(0, len(items), chunk_len):
                chunk = items[start:start + chunk_len]
                stacked = torch.stack(
                    [mod.weight.detach().to(torch.float32) for _, _, _, mod in chunk],
                    dim=0,
                )
                compressed_batch = _quantize_2d_group_same_shape(stacked, fmt)
                del stacked
                for i, (full, emit_full, _recipe_key, mod) in enumerate(chunk):
                    for suffix, tensor in compressed_batch.items():
                        piece = tensor[i]
                        if suffix == "weight_global_scale":
                            piece = piece.reshape(1)
                        out[f"{emit_full}.{suffix}"] = piece.cpu()
                    if mod.bias is not None:
                        out[f"{emit_full}.bias"], _ = _passthrough_tensor(
                            f"{full}.bias", mod.bias, source_dtype_by_name)
                    hist[("linear", fmt)] += 1
                    covered.add(full)
                del compressed_batch

        # v23: batched NVFP4 emission for same-shape groups when
        # _batched_nvfp4_enabled. Mirrors the INT/MXFP8 grouped path
        # above but routes through the activation-aware batched path.
        if grouped_nvfp4_batched:
            export_dev = torch.device(device)
            for shape, items in grouped_nvfp4_batched.items():
                # Re-use the same E-chunk sizing as the INT/MXFP8 path
                # so memory peaks stay bounded.
                chunk_len = _export_vector_chunk_len(
                    shape, len(items), export_dev)
                for start in range(0, len(items), chunk_len):
                    chunk = items[start:start + chunk_len]
                    compressed_per_linear = _quantize_2d_nvfp4_group_batched(
                        chunk, joint_globals, export_dev,
                        expert_chunk=chunk_len,
                    )
                    for (full, emit_full, _recipe_key, mod), compressed in zip(
                        chunk, compressed_per_linear,
                    ):
                        for suffix, t in compressed.items():
                            out[f"{emit_full}.{suffix}"] = t.cpu()
                        if mod.bias is not None:
                            out[f"{emit_full}.bias"], _ = _passthrough_tensor(
                                f"{full}.bias", mod.bias, source_dtype_by_name)
                        hist[("linear", "NVFP4")] += 1
                        covered.add(full)

        # 3c'. Block-output match (#12). When PRISMAQUANT_BLOCK_OUTPUT_MATCH=1
        # the per-Linear loop above deferred packing for standard block
        # Linears (q/k/v/o, gate/up/down). Now run greedy refinement of
        # per-Linear scale perturbations against an FP16 reference forward,
        # then finalize the pack. Skipped if no compute-only entries
        # accumulated (env flag off, or no eligible Linears in this layer).
        if _BLOCK_COMPUTE_PENDING:
            try:
                from .block_output_match import (
                    block_output_mse,
                    make_attention_block_spec, make_mlp_block_spec,
                    refine_block_scales,
                )
                # Group pending entries by sub_leaf so we can index
                # them when applying refined scales. Also recover
                # the FP16 reference weights from _FP16_BLOCK_SNAPSHOTS.
                pending_by_sub = {p["sub_leaf"]: p
                                  for p in _BLOCK_COMPUTE_PENDING}

                # Use a small calibration input drawn from the cached
                # activation of q_proj (its input == post-norm of the
                # residual stream, which is the natural attn-block
                # input). For MLP block, gate_proj input is the same
                # post-norm residual after attention. If activations
                # aren't cached for this layer, skip refinement —
                # there's no reference signal.
                cal_input_attn = None
                cal_input_mlp = None
                if _CACHED_ACTIVATIONS is not None:
                    # cached keys are recipe_keys; pull from any
                    # block-Linear that's pending so naming variation
                    # across profiles still works.
                    for p in _BLOCK_COMPUTE_PENDING:
                        if p["sub_leaf"] in ("q_proj",) and cal_input_attn is None:
                            cal_input_attn = _CACHED_ACTIVATIONS.get(
                                profile.live_to_recipe_name(p["full"]))
                        if p["sub_leaf"] in ("gate_proj",) and cal_input_mlp is None:
                            cal_input_mlp = _CACHED_ACTIVATIONS.get(
                                profile.live_to_recipe_name(p["full"]))

                # Run refinement for each block we have a cal input for.
                # Candidates are simple multiplicative perturbations of
                # the current dequantized weight; refine_block_scales
                # picks the per-Linear scale that minimizes block MSE.
                cands = [torch.tensor(s) for s in (0.95, 1.0, 1.05)]

                block_logs: list[str] = []

                def _apply_refined_scales(label: str, spec_factory, cal_input):
                    if cal_input is None:
                        block_logs.append(f"{label}=no_cal")
                        return
                    ref_spec = spec_factory(layer_mod, layer_qname)
                    if ref_spec is None:
                        block_logs.append(f"{label}=no_spec")
                        return
                    # Cap the cal_input to a small batch to keep refinement fast.
                    ci = cal_input.to(layer_mod.input_layernorm.weight.device
                                      if hasattr(layer_mod, "input_layernorm")
                                      else next(iter(layer_mod.parameters())).device)
                    if ci.dim() == 2:
                        ci = ci[:32]
                    elif ci.dim() == 3:
                        ci = ci[:8]
                    run_dtype = next(
                        (p["mod"].weight.dtype for p in _BLOCK_COMPUTE_PENDING
                         if p["mod"].weight.dtype.is_floating_point),
                        torch.float32,
                    )
                    ci_run = ci.to(dtype=run_dtype)
                    # Full-precision reference first, while the live layer
                    # still holds original weights. Earlier code built the
                    # reference and candidates from the same live weights,
                    # making scale=1.0 perfect and the pass a silent no-op.
                    with torch.no_grad():
                        ref = ref_spec.forward_fn(ci_run).float().clone()

                    touched: list[dict] = []
                    for ln in ref_spec.linears:
                        p = pending_by_sub.get(ln)
                        if p is None:
                            continue
                        mod = p["mod"]
                        touched.append(p)
                        q_weight = p["compute_dict"]["_w_dq"].to(
                            device=mod.weight.device, dtype=mod.weight.dtype)
                        mod.weight.data.copy_(q_weight)

                    if not touched:
                        block_logs.append(f"{label}=no_pending")
                        return

                    try:
                        spec = spec_factory(layer_mod, layer_qname)
                        if spec is None:
                            block_logs.append(f"{label}=lost_spec")
                            return
                        candidates = {
                            ln: cands for ln in spec.linears
                            if ln in pending_by_sub
                        }
                        before = block_output_mse(spec, ci_run, ref)
                        final = refine_block_scales(
                            spec, ci_run, ref, candidates, max_passes=2)
                        n_changed = 0
                        n_eval = 0
                        for ln in spec.linears:
                            p = pending_by_sub.get(ln)
                            if p is None:
                                continue
                            n_eval += len(cands) * 2
                            s = float(spec.scale_getter(ln))
                            if abs(s - 1.0) < 1e-8:
                                continue
                            p["compute_dict"]["_w_dq"] = (
                                p["compute_dict"]["_w_dq"] * s)
                            n_changed += 1
                        block_logs.append(
                            f"{label}=spec evals={n_eval} "
                            f"changed={n_changed} "
                            f"mse={before:.3e}->{final:.3e}")
                    finally:
                        for p in touched:
                            snap = _FP16_BLOCK_SNAPSHOTS.get(p["sub_name"])
                            if snap is not None:
                                p["mod"].weight.data.copy_(
                                    snap.to(device=p["mod"].weight.device,
                                            dtype=p["mod"].weight.dtype))

                _apply_refined_scales(
                    "attn", make_attention_block_spec, cal_input_attn)
                _apply_refined_scales(
                    "mlp", make_mlp_block_spec, cal_input_mlp)
                print(
                    f"[block-output-match] {layer_qname}: "
                    f"pending={len(_BLOCK_COMPUTE_PENDING)} "
                    + " ".join(block_logs),
                    flush=True,
                )

            except Exception as e:
                print(f"[block-output-match] WARN refinement failed for "
                      f"{layer_qname}: {e}", flush=True)

            # Finalize the pack for every pending Linear (refined or not).
            for p in _BLOCK_COMPUTE_PENDING:
                compressed = _finalize_compute_only(p["compute_dict"])
                emit_full = p["emit_full"]
                for suffix, t in compressed.items():
                    out[f"{emit_full}.{suffix}"] = t.cpu()
                if p["mod"].bias is not None:
                    out[f"{emit_full}.bias"], _ = _passthrough_tensor(
                        f"{p['full']}.bias", p["mod"].bias,
                        source_dtype_by_name)
                hist[("linear", "NVFP4_block_match")] += 1
                covered.add(p["full"])

            del _BLOCK_COMPUTE_PENDING, _FP16_BLOCK_SNAPSHOTS

        # 3d. Emit packed MoE experts, scoped to this layer.
        packed_count = 0
        for sub_name, mod in layer_mod.named_modules():
            if not _is_packed_experts_module(mod):
                continue
            packed_count += 1
            for pn in _packed_experts_param_names(mod):
                experts_qname = (f"{layer_qname}.{sub_name}"
                                 if sub_name else layer_qname)
                full = f"{experts_qname}.{pn}"
                recipe_key = profile.live_to_recipe_name(full)
                fmt = assignment.get(recipe_key)
                if fmt is not None:
                    fmt = _canonical_export_format(fmt)
                if fmt is None:
                    unmapped_keys.append(full)
                    continue
                if fmt == "FP8_SOURCE":
                    raise NotImplementedError(
                        f"[export-stream] FP8_SOURCE not wired for "
                        f"packed-MoE tensors (at {full}). MiniMax-M2/M2.7 "
                        f"— the only natively-FP8 MoE today — uses "
                        f"per-expert `nn.Linear`s, so its experts go "
                        f"through the Linear emit path above, not here. "
                        f"If a new FP8-native MoE arch ships with a "
                        f"packed-expert live module, extend this branch "
                        f"to read per-expert `.weight` + "
                        f"`.weight_scale_inv` from source and emit the "
                        f"per-expert compressed-tensors pairs.")
                packed_param_src = getattr(mod, pn).detach()
                packed_param = packed_param_src.float()
                E, M, N = packed_param.shape
                if pn == "gate_up_proj":
                    half = M // 2
                    proj_split = [
                        ("gate_proj", packed_param[:, :half, :]),
                        ("up_proj",   packed_param[:, half:, :]),
                    ]
                else:
                    proj_split = [(pn, packed_param)]

                is_bf16 = fmt == "BF16" or full in bf16_passthrough
                disk_qname = profile.on_disk_expert_qname(experts_qname)
                should_split = profile.split_packed_experts_for_format(fmt)

                # Prune handling for this experts module. If the layer
                # is pruned, `iter_experts` enumerates (orig_eid, new_eid)
                # pairs — only kept experts appear. On the non-pruned
                # path it's `((e, e) for e in range(E))`, preserving
                # exact legacy behavior.
                prune_entry = _resolve_packed_experts_prune(
                    experts_qname, prune_by_parent,
                )
                if prune_entry is not None:
                    if E != int(prune_entry["num_experts_orig"]):
                        raise RuntimeError(
                            f"[export-stream] prune: packed experts at "
                            f"{experts_qname} have E={E} but manifest "
                            f"has num_experts_orig="
                            f"{prune_entry['num_experts_orig']}. "
                            f"Manifest was built against a different "
                            f"model — refusing to emit."
                        )
                    iter_experts = [
                        (int(orig_s), int(new)) for orig_s, new in
                        prune_entry["orig_to_new_eid"].items()
                    ]
                    # Sort by new_eid so the output tensor ordering is
                    # dense 0..K-1 in a predictable order.
                    iter_experts.sort(key=lambda x: x[1])
                else:
                    iter_experts = [(e, e) for e in range(E)]

                if not should_split:
                    if prune_entry is not None:
                        # Keep-packed path after prune: slice the 3D
                        # tensor on dim 0 to kept experts in new-id
                        # order, emit under the same unsliced name.
                        kept_idx = torch.as_tensor(
                            [o for o, _ in iter_experts],
                            dtype=torch.long, device=packed_param.device,
                        )
                        shrunk = packed_param_src.index_select(0, kept_idx)
                        out[f"{disk_qname}.{pn}"], label = _passthrough_tensor(
                            full, shrunk, source_dtype_by_name)
                    else:
                        out[f"{disk_qname}.{pn}"], label = _passthrough_tensor(
                            full, packed_param_src, source_dtype_by_name)
                    covered.add(full)
                    hist[("packed_moe", label if is_bf16 else fmt)] += 1
                    del packed_param, packed_param_src
                    continue

                # Per-expert joint global scale when NVFP4 splits gate+up.
                per_expert_joint: list[torch.Tensor | None] = [None] * E
                if fmt == "NVFP4" and len(proj_split) > 1:
                    for orig_e, _ in iter_experts:
                        cands = [
                            compute_nvfp4_global_real(sp[orig_e].float(),
                                                      group_size=16)
                            for _, sp in proj_split
                        ]
                        per_expert_joint[orig_e] = torch.stack(cands).max()

                for proj_name, sub_packed in proj_split:
                    for orig_e, new_e in iter_experts:
                        expert_2d = sub_packed[orig_e]
                        base = f"{disk_qname}.{new_e}.{proj_name}"
                        if is_bf16:
                            out[f"{base}.weight"], label = _passthrough_tensor(
                                full, expert_2d, source_dtype_by_name)
                        else:
                            compressed = _quantize_2d(
                                expert_2d, fmt,
                                nvfp4_global_real_override=per_expert_joint[orig_e],
                            )
                            for suffix, t in compressed.items():
                                key = (base
                                       if suffix == "weight"
                                       else f"{base}.{suffix}")
                                out[key] = t.cpu()
                covered.add(full)
                hist[("packed_moe_per_expert", label if is_bf16 else fmt)] += 1
                if prune_entry is not None:
                    hist[("packed_moe_pruned", "experts")] += (
                        E - prune_entry["num_experts_kept"]
                    )
                del packed_param, packed_param_src, proj_split

        # 3e. Remaining layer-scoped params (norms, conv1d, biases on
        # passthrough-only modules) and persistent buffers.
        for sub_name, param in layer_mod.named_parameters():
            full = f"{layer_qname}.{sub_name}"
            if full in out:
                continue
            if any(full.startswith(c + ".") or full == c for c in covered):
                continue
            if param.is_meta:
                continue
            # Prune skip/reindex: pruned expert sub-params (e.g. a norm
            # inside a dropped expert) must not leak through; kept
            # experts' leftover params must be emitted under their new
            # eid. The Linear path already marked pruned Linears as
            # covered, but non-Linear params inside expert modules need
            # a separate resolve.
            leftover_action = _resolve_linear_prune_action(full, prune_by_parent)
            if leftover_action is not None:
                kind, p_entry = leftover_action
                if kind == "drop":
                    continue
                if kind == "reindex":
                    out[p_entry["new_full"]], label = _passthrough_tensor(
                        full, param, source_dtype_by_name)
                    hist[("layer_passthrough", label)] += 1
                    continue
            # Router-weight shrink for non-Linear routers. Qwen3.5's
            # `Qwen3_5MoeTopKRouter` is a bare nn.Module with a `.weight`
            # Parameter — NOT an nn.Linear — so the Linear-loop's router
            # path never sees it. Detect by stripping `.weight` and
            # testing against prune_by_parent's router_qname.
            if prune_by_parent and full.endswith(".weight"):
                trimmed = full[: -len(".weight")]
                parent_r = trimmed.rsplit(".", 1)[0]
                entry_r = prune_by_parent.get(parent_r)
                if (entry_r is not None
                        and entry_r["router_qname"] == trimmed
                        and param.dim() >= 1
                        and int(param.shape[0]) == int(entry_r["num_experts_orig"])):
                    idx = torch.as_tensor(
                        entry_r["kept_expert_ids"], dtype=torch.long,
                        device=param.device,
                    )
                    shrunk = param.detach().index_select(0, idx).contiguous()
                    out[full], label = _passthrough_tensor(
                        full, shrunk, source_dtype_by_name)
                    hist[("router_weight_shrunk", label)] += 1
                    continue
            out[full], label = _passthrough_tensor(
                full, param, source_dtype_by_name)
            hist[("layer_passthrough", label)] += 1
        for mod_name, mod in layer_mod.named_modules():
            non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
            for buf_name, buf in mod.named_buffers(recurse=False):
                if buf_name in non_persistent:
                    continue
                full_modpath = (f"{layer_qname}.{mod_name}"
                                if mod_name else layer_qname)
                full = f"{full_modpath}.{buf_name}"
                if full in out or buf.is_meta:
                    continue
                # Buffer-shrink for pruned MoE: per-expert bias-like buffers
                # (e.g. MiniMax's `e_score_correction_bias` on the MoE block,
                # or any other shape-num_experts_orig persistent buffer that
                # lives on the same parent as the router) must be index-
                # selected down to kept_expert_ids so their first dim matches
                # what the native vLLM module allocates (num_local_experts =
                # kept count). Without this, vLLM's bias loader asserts on
                # the size mismatch (256 vs 176) and engine init dies.
                if prune_by_parent:
                    entry_b = prune_by_parent.get(full_modpath)
                    if (entry_b is not None
                            and buf.dim() >= 1
                            and int(buf.shape[0]) == int(entry_b["num_experts_orig"])):
                        b_idx = torch.as_tensor(
                            entry_b["kept_expert_ids"], dtype=torch.long,
                            device=buf.device,
                        )
                        shrunk = buf.detach().index_select(0, b_idx).contiguous()
                        out[full], label = _passthrough_tensor(
                            full, shrunk, source_dtype_by_name)
                        hist[("layer_buffer_shrunk", label)] += 1
                        continue
                out[full], label = _passthrough_tensor(
                    full, buf, source_dtype_by_name)
                hist[("layer_buffer", label)] += 1

        # 3f. Unload.
        _unload(model, [f"{layers_prefix}{L}."])
        del tensors, resolver, joint_globals
        # Aggressive GPU cleanup — we've already `.cpu()`'d every
        # quantized output into `out`, so the per-layer GPU working
        # set (fp32 weight copies, grouped/packed intermediates) can
        # be released immediately. Keeps per-layer peak bounded.
        if device.type == "cuda":
            torch.cuda.synchronize()  # ensure outputs are CPU-resident
            torch.cuda.empty_cache()
        if L % 4 == 0:
            gc.collect()
        if L % 4 == 0 or L == num_layers - 1:
            elapsed = time.time() - layer_t0
            print(f"[export-stream] layer {L:02d}  linears={linear_count} "
                  f"packed={packed_count}  load={load_s:.2f}s  "
                  f"total={elapsed:.2f}s  out_keys={len(out)}", flush=True)
        # v25: save layer cache BEFORE tensor_sink consumes the dict.
        # Use a tmp + rename to keep the cache file atomic — a kill in
        # the middle of torch.save leaves a .tmp behind which we'll
        # ignore on the next run (skip and recompute the layer).
        cf = _layer_cache_file(L)
        if cf is not None and out:
            tmp = cf.with_suffix(".pt.tmp")
            torch.save(out, str(tmp))
            tmp.rename(cf)
        if tensor_sink is not None:
            tensor_sink(out)
            out = {}

    print(f"[export-stream] layer sweep: {time.time()-t_layers:.1f}s "
          f"(cache_hits={cache_hits}/{num_layers})",
          flush=True)

    if unmapped_keys:
        print(f"[export-stream] WARN {len(unmapped_keys)} unmapped assignment "
              f"keys — first 5: {unmapped_keys[:5]}", flush=True)

    return out, dict(hist)


def _materialize_tensors_inmemory(
    model: nn.Module,
    assignment: dict[str, str],
    *,
    bf16_passthrough: set[str],
    profile: "ModelProfile | None" = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Whole-model quantizer used for small auxiliary modules (notably the
    MTP wrapper) that fit in RAM. The main decoder export path uses the
    streaming materializer above; this helper exists because MTP is
    built standalone from safetensors and its root module is orders of
    magnitude smaller than the decoder body."""
    from .model_profiles import DefaultProfile
    profile = profile or DefaultProfile()
    remap = profile.live_to_recipe_name

    out: dict[str, torch.Tensor] = {}
    hist = Counter()
    covered: set[str] = set()

    # Pre-pass: joint NVFP4 global_scale per fused-sibling group so
    # q/k/v (or gate/up, etc.) share one weight_global_scale slot.
    nvfp4_joint_global = _compute_nvfp4_joint_global(model, assignment)

    for qname, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        fmt_key = remap(qname)
        fmt = assignment.get(fmt_key)
        if fmt is not None:
            fmt = _canonical_export_format(fmt)
        if fmt is None:
            continue
        if fmt == "BF16" or fmt_key in bf16_passthrough:
            out[f"{qname}.weight"], label = _passthrough_tensor(
                f"{qname}.weight", mod.weight)
            if mod.bias is not None:
                out[f"{qname}.bias"], _ = _passthrough_tensor(
                    f"{qname}.bias", mod.bias)
            covered.add(qname)
            hist[("linear", label)] += 1
            continue
        joint = nvfp4_joint_global.get(fmt_key) if fmt == "NVFP4" else None
        compressed = _quantize_2d(
            mod.weight.detach().float(), fmt,
            nvfp4_global_real_override=joint,
            linear_name=fmt_key,
        )
        for suffix, tensor in compressed.items():
            out[f"{qname}.{suffix}"] = tensor.cpu()
        if mod.bias is not None:
            out[f"{qname}.bias"], _ = _passthrough_tensor(
                f"{qname}.bias", mod.bias)
        covered.add(qname)
        hist[("linear", fmt)] += 1

    for qname, mod in model.named_modules():
        if not _is_packed_experts_module(mod):
            continue
        for pn in _packed_experts_param_names(mod):
            full_name = f"{qname}.{pn}" if qname else pn
            recipe_key = remap(full_name)
            fmt = assignment.get(recipe_key)
            if fmt is not None:
                fmt = _canonical_export_format(fmt)
            if fmt is None:
                continue
            packed_param_src = getattr(mod, pn).detach()
            packed_param = packed_param_src.float()
            E, M, N = packed_param.shape
            if pn == "gate_up_proj":
                half = M // 2
                proj_split = [
                    ("gate_proj", packed_param[:, :half, :]),
                    ("up_proj",   packed_param[:, half:, :]),
                ]
            elif pn in ("down_proj", "w1", "w2", "w3", "gate_proj", "up_proj"):
                proj_split = [(pn, packed_param)]
            else:
                proj_split = [(pn, packed_param)]

            is_bf16 = fmt == "BF16" or full_name in bf16_passthrough
            disk_qname = profile.on_disk_expert_qname(qname)
            should_split = profile.split_packed_experts_for_format(fmt)

            if not should_split:
                out[f"{disk_qname}.{pn}"], label = _passthrough_tensor(
                    full_name, packed_param_src)
                covered.add(full_name)
                hist[("packed_moe", label if is_bf16 else fmt)] += 1
                continue

            per_expert_joint: list[torch.Tensor | None] = [None] * E
            if fmt == "NVFP4" and len(proj_split) > 1:
                for e in range(E):
                    candidates = [
                        compute_nvfp4_global_real(sub_packed[e].float(),
                                                  group_size=16)
                        for _, sub_packed in proj_split
                    ]
                    per_expert_joint[e] = torch.stack(candidates).max()

            for proj_name, sub_packed in proj_split:
                E_p, Mp, Np = sub_packed.shape
                for e in range(E_p):
                    expert_2d = sub_packed[e]
                    base = f"{disk_qname}.{e}.{proj_name}"
                    if is_bf16:
                        out[f"{base}.weight"], label = _passthrough_tensor(
                            full_name, expert_2d)
                    else:
                        compressed = _quantize_2d(
                            expert_2d, fmt,
                            nvfp4_global_real_override=per_expert_joint[e],
                        )
                        for suffix, tensor in compressed.items():
                            key = base if suffix == "weight" else f"{base}.{suffix}"
                            out[key] = tensor.cpu()
            covered.add(full_name)
            hist[("packed_moe_per_expert", label if is_bf16 else fmt)] += 1

    for name, p in model.named_parameters():
        if any(name.startswith(c + ".") or name == c for c in covered):
            continue
        if name in out:
            continue
        out[name], label = _passthrough_tensor(name, p)
        hist[("passthrough", label)] += 1

    for mod_name, mod in model.named_modules():
        non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
        for buf_name, buf in mod.named_buffers(recurse=False):
            if buf_name in non_persistent:
                continue
            full = f"{mod_name}.{buf_name}" if mod_name else buf_name
            if any(full.startswith(c + ".") or full == c for c in covered):
                continue
            if full in out:
                continue
            out[full], label = _passthrough_tensor(full, buf)
            hist[("passthrough_buffer", label)] += 1

    return out, dict(hist)


# ---------------------------------------------------------------------------
# Compressed-tensors quantization_config
# ---------------------------------------------------------------------------
NVFP4_SCHEME = {
    "format": "nvfp4-pack-quantized",
    "weights": {
        "num_bits": 4, "type": "float", "strategy": "tensor_group",
        "group_size": 16, "symmetric": True, "dynamic": False,
        "scale_dtype": "torch.float8_e4m3fn",
        "zp_dtype": "torch.float8_e4m3fn",
        "observer": "memoryless_minmax",
    },
    "input_activations": {
        "num_bits": 4, "type": "float", "strategy": "tensor_group",
        "group_size": 16, "symmetric": True,
        "dynamic": "local", "observer": "static_minmax",
        "scale_dtype": "torch.float8_e4m3fn",
        "zp_dtype": "torch.float8_e4m3fn",
    },
}
MXFP8_SCHEME = {
    "format": "mxfp8-quantized",
    "weights": {
        "num_bits": 8, "type": "float", "strategy": "group",
        "group_size": 32,
        "symmetric": True, "dynamic": False,
        "scale_dtype": "torch.uint8",
        "zp_dtype": "torch.uint8",
        "observer": "memoryless_minmax",
    },
    "input_activations": {
        "num_bits": 8, "type": "float", "strategy": "group",
        "group_size": 32,
        "symmetric": True, "dynamic": True,
        "scale_dtype": "torch.uint8",
        "zp_dtype": "torch.uint8",
    },
}
MXFP4_SCHEME = {
    "format": "mxfp4-pack-quantized",
    "weights": {
        "num_bits": 4, "type": "float", "strategy": "group",
        "group_size": 32,
        "symmetric": True, "dynamic": False,
        "scale_dtype": "torch.uint8",
        "zp_dtype": "torch.uint8",
        "observer": "memoryless_minmax",
    },
}
# Source-FP8 passthrough. Emitted for Linears whose source checkpoint
# already stores `.weight` as fp8_e4m3fn + `.weight_scale_inv` fp32 at
# 128×128 block granularity (MiniMax-M2/M2.7, DeepSeek V3, several
# NVIDIA FP8 releases). vLLM's compressed-tensors dispatcher routes
# this scheme to `_is_fp8_w8a8` which accepts BLOCK-strategy symmetric
# static FP8 weights with dynamic FP8 activations — matching the
# native MiniMax inference configuration.
#
# Compressed-tensors' `weight_scale` (forward-direction dequant scale:
# `w_bf16 = w_fp8 * weight_scale`) is semantically identical to
# MiniMax's `weight_scale_inv`; the tensor bytes are copied verbatim
# and only the suffix is renamed on export. No _quantize_2d pass runs.
FP8_SOURCE_SCHEME = {
    "format": "float-quantized",
    "weights": {
        "num_bits": 8, "type": "float", "strategy": "block",
        "block_structure": [128, 128],
        "symmetric": True, "dynamic": False,
        "observer": "memoryless_minmax",
    },
    # Per-tensor dynamic activation scaling (NOT per-token). vLLM's
    # FP8 MoE path `fp8_w8a8_moe_quant_config` asserts
    # `not per_act_token_quant` whenever weight `block_structure` is
    # set — block-scaled weight + per-token act isn't wired. This
    # matches MiniMax's native-serving `activation_scheme: dynamic`,
    # which is per-tensor dynamic in DeepSeek / MiniMax conventions.
    "input_activations": {
        "num_bits": 8, "type": "float", "strategy": "tensor",
        "symmetric": True, "dynamic": True,
        "observer": "memoryless_minmax",
    },
}
FP8_E4M3_SCHEME = {
    "format": "float-quantized",
    "weights": {
        "num_bits": 8, "type": "float", "strategy": "channel",
        "symmetric": True, "dynamic": False,
        "observer": "memoryless_minmax",
    },
    "input_activations": {
        "num_bits": 8, "type": "float", "strategy": "token",
        "symmetric": True, "dynamic": True,
    },
}
def _bf16_packed_expert_ignore_regex(
        recipe_key: str,
        profile,
) -> list[str]:
    """If `recipe_key` names a BF16 packed-MoE tensor
    (`...experts.gate_up_proj` or `...experts.down_proj`), return one or
    more regex strings that match the corresponding per-expert Linear
    qnames at scheme-dispatch time, so vLLM's `find_matched_target`
    routes them to `ignore` instead of a config_groups target.

    For `gate_up_proj` we emit two patterns (one for `gate_proj`, one
    for `up_proj`) because the packed tensor splits into both at
    materialize time. Returns `[]` if the recipe_key doesn't look
    like a packed-expert entry or the profile has no vLLM class to
    derive naming from."""
    import re as _re

    # Does this recipe key name a packed-expert tensor?
    m = _re.match(r"^(.*\.)(experts)\.(gate_up_proj|down_proj|w\d|gate_proj|up_proj)$",
                  recipe_key)
    if not m:
        return []
    parent = m.group(1)          # `model.layers.X.`  or `model.layers.X.moe.`
    pn = m.group(3)

    # Convert the recipe parent prefix to a live-model prefix by
    # asking the profile. `profile.live_to_recipe_name` is the
    # opposite direction, so we'd need its inverse — instead emit a
    # regex loose enough to match both live forms on both sides of
    # the remap (text-only-style `...layers.X.experts.Y.*` and
    # multimodal `language_model.model.layers.X.moe.experts.Y.*`).
    # The profile's `per_expert_moe_regex` already encodes the live
    # form; we narrow it to this specific layer by pinning the layer
    # index.
    # Distinguish MTP (`mtp.layers.N.*`) from body (`model.layers.N.*`)
    # — both can have layer index N but they're DIFFERENT layers, and
    # emitting a body-prefixed regex for a BF16 MTP assignment
    # accidentally ignores the body's NVFP4 experts at that layer idx.
    is_mtp = recipe_key.startswith("mtp.")
    layer_idx = None
    lm = _re.search(r"\.layers\.(\d+)\.", recipe_key)
    if lm:
        layer_idx = lm.group(1)
    # Build per-proj regex. `gate_up_proj` splits into `gate_proj`
    # and `up_proj` on disk; `down_proj` stays as `down_proj`.
    if pn == "gate_up_proj":
        proj_options = "gate_proj|up_proj"
    elif pn == "down_proj":
        proj_options = "down_proj"
    else:
        proj_options = _re.escape(pn)

    # Use the profile's own regex as the base; swap its `(gate|up|down)_proj`
    # group with the exact projections we emit, and constrain to this
    # layer.
    # MTP layers live under a `mtp.layers.N.*` prefix — separate
    # layer-index namespace from the body. Use the profile's dedicated
    # per_expert_mtp_regex (if any) instead of the body one.
    if is_mtp:
        mtp_base = profile.per_expert_mtp_regex() if profile else None
        if mtp_base and mtp_base.startswith("re:"):
            body = mtp_base[len("re:"):]
            pinned = _re.sub(
                r"layers\[\.\]\[0-9\]\+", f"layers[.]{layer_idx}",
                body, count=1,
            )
            pinned = pinned.replace(
                "(gate|up|down)_proj", f"({proj_options})",
            )
            return [f"re:{pinned}"]
        # Fallback: emit an `mtp.layers.N.*` regex directly.
        if layer_idx is None:
            return []
        return [
            rf"re:^mtp[.]layers[.]{layer_idx}[.]"
            rf"(?:moe[.])?experts[.][0-9]+[.]({proj_options})$"
        ]

    base = profile.per_expert_moe_regex() if profile else None
    if not base or not base.startswith("re:"):
        # No profile regex — emit a conservative default spanning
        # both common live-module conventions.
        patterns = []
        if layer_idx is None:
            return patterns
        # Try the multimodal (Gemma / Qwen3.6) layout first.
        patterns.append(
            rf"re:^language_model[.]model[.]layers[.]{layer_idx}[.]"
            rf"(?:moe[.])?experts[.][0-9]+[.]({proj_options})$"
        )
        # And the text-only / dense layout.
        patterns.append(
            rf"re:^model[.]layers[.]{layer_idx}[.]"
            rf"(?:moe[.])?experts[.][0-9]+[.]({proj_options})$"
        )
        return patterns

    # Profile-provided regex. Strip the `re:` prefix, pin to this
    # layer index, constrain to the emitted projections.
    body = base[len("re:"):]
    # Replace [0-9]+ between layers.X. and .experts. with the specific
    # layer index. Fall back to leaving as-is if the pattern doesn't
    # match our expectations.
    pinned = _re.sub(r"layers\[\.\]\[0-9\]\+", f"layers[.]{layer_idx}", body, count=1)
    # Replace `(gate|up|down)_proj` with only the split projections we
    # actually emitted (so we don't over-ignore).
    pinned = pinned.replace("(gate|up|down)_proj", f"({proj_options})")
    return [f"re:{pinned}"]


FORMAT_SCHEME = {
    "NVFP4": NVFP4_SCHEME,
    "MXFP4": MXFP4_SCHEME,
    "MXFP8": MXFP8_SCHEME,
    "MXFP8_E4M3": MXFP8_SCHEME,
    "FP8_E4M3": FP8_E4M3_SCHEME,
    "FP8_SOURCE": FP8_SOURCE_SCHEME,
}


def build_quantization_config(
    assignment: dict[str, str],
    bf16_passthrough: set[str],
    extra_ignore: Iterable[str] = (),
    *,
    profile: "ModelProfile | None" = None,
) -> dict:
    """Emit a `quantization_config` dict with explicit per-name targets
    grouped by format. Targets and ignore are remapped to vLLM's
    internal naming via the supplied `profile` so `find_matched_target`
    matches.

    `extra_ignore` is for module qnames that aren't in the recipe at
    all but should be excluded from any catch-all group (e.g. routers).
    The catch-all default group is the format with the most non-BF16
    members (typically NVFP4).

    `profile` controls the architecture-specific bits: name remap,
    per-expert MoE / MTP regexes. Defaults to `DefaultProfile()` (plain
    names, no catch-all regexes) when omitted.
    """
    from .model_profiles import DefaultProfile
    from .model_profiles.vllm_registry import (
        vllm_class_for_architecture, packed_modules_mapping_from_class,
    )
    profile = profile or DefaultProfile()

    by_fmt: dict[str, list[str]] = {}
    ignore: list[str] = []
    for n in bf16_passthrough:
        ignore.append(profile.to_vllm_internal_name(n))
    for n in extra_ignore:
        ignore.append(profile.to_vllm_internal_name(n))
    for name, fmt in sorted(assignment.items()):
        fmt = _canonical_export_format(fmt)
        vllm_name = profile.to_vllm_internal_name(name)
        if fmt == "BF16":
            ignore.append(vllm_name)
            # Packed MoE tensors in BF16 are emitted as per-expert
            # per-projection splits (not as the 3D packed tensor). vLLM
            # scheme-dispatches against the per-expert Linear qnames
            # (e.g. `...experts.0.gate_proj`), not the packed parent —
            # so the `ignore` for a BF16 packed-expert recipe entry
            # must cover every per-expert per-projection for that layer.
            # We emit a narrow regex per layer rather than enumerating
            # hundreds of explicit names.
            regex_list = _bf16_packed_expert_ignore_regex(name, profile)
            for r in regex_list:
                ignore.append(r)
            continue
        by_fmt.setdefault(fmt, []).append(vllm_name)

    # Fill in fused-sibling members that exist in the live vLLM
    # model but weren't in the probe assignment — e.g. Gemma 4's
    # full_attention layers have no v_proj on disk, so the probe
    # never saw it, but vLLM's QKVParallelLinear still instantiates
    # a v_proj sub-module that gets k_proj's weights at load. Scheme
    # dispatch requires all fused siblings to have consistent
    # scheme. We infer missing siblings by walking the assignment for
    # fused groups that landed in `ignore` and filling in every
    # sibling from vLLM's `packed_modules_mapping` — including ones
    # we never saw weights for.
    vllm_cls = vllm_class_for_architecture(profile.vllm_architecture_class() or "")
    packed_mapping = packed_modules_mapping_from_class(vllm_cls)
    if packed_mapping:
        # Reverse map: sibling-leaf-name -> fused-name (e.g.
        # q_proj -> qkv_proj).
        leaf_to_fused: dict[str, str] = {}
        for fused_name, siblings in packed_mapping.items():
            for s in siblings:
                leaf_to_fused[s] = fused_name
        # Set of leaf suffixes we should have. We'll only fill in
        # siblings under names that match known fused patterns.
        bf16_name_set = set(ignore)
        for name, fmt in list(assignment.items()):
            fmt = _canonical_export_format(fmt)
            if fmt != "BF16":
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in leaf_to_fused:
                continue
            fused = leaf_to_fused[leaf]
            expected_siblings = packed_mapping[fused]
            parent = name[: -(len(leaf))]
            for sib in expected_siblings:
                full = parent + sib
                vllm_name = profile.to_vllm_internal_name(full)
                if vllm_name not in bf16_name_set:
                    ignore.append(vllm_name)
                    bf16_name_set.add(vllm_name)

    # Packed-3D MoE target emission. vLLM's Qwen3_5/3_6 MoE loads as a
    # single FusedMoE module at qname `<block>.experts` that owns the
    # 3D packed expert tensors internally. Scheme dispatch
    # (`get_moe_method`) probes targets via THREE synthetic layer
    # names built off the FusedMoE prefix:
    #   `<block>.experts.0.gate_proj`
    #   `<block>.experts.0.up_proj`
    #   `<block>.experts.0.down_proj`
    # — this is the "Linear-before-fusion" naming convention, not the
    # packed-tensor qnames (`experts.gate_up_proj`, `experts.down_proj`)
    # we emit in the safetensors. Without matching targets on that
    # per-expert form, no scheme binds to FusedMoE, `w2_input_global_scale`
    # etc. are never registered, and load_weights KeyErrors on our
    # per-expert input scale keys.
    #
    # Fix: for each packed recipe entry under `by_fmt` or `ignore`,
    # replace it with a per-expert regex pinned to that layer index so
    # vLLM's scheme dispatch gets a match on expert 0's projection
    # names. One regex per layer covers all (expert, projection)
    # combinations. `promote_moe_pair` ensures gate_up_proj and
    # down_proj of a single layer share a scheme — we crash loud on
    # mismatch.
    _packed_moe_re = re.compile(r"^(.+\.experts)\.(gate_up_proj|down_proj)$")
    packed_fused_states: dict[str, set[str]] = {}
    for fmt, names in list(by_fmt.items()):
        kept = []
        for vname in names:
            m = _packed_moe_re.match(vname)
            if m:
                packed_fused_states.setdefault(m.group(1), set()).add(fmt)
            else:
                kept.append(vname)
        by_fmt[fmt] = kept
    ignore_kept = []
    for vname in ignore:
        # Preserve regex-prefixed ignores (our
        # _bf16_packed_expert_ignore_regex emits those); they already
        # cover the per-expert forms vLLM dispatches on.
        if vname.startswith("re:"):
            ignore_kept.append(vname)
            continue
        m = _packed_moe_re.match(vname)
        if m:
            packed_fused_states.setdefault(m.group(1), set()).add("IGNORE")
        else:
            ignore_kept.append(vname)
    ignore = ignore_kept

    def _per_expert_regex_for(fused_qname: str) -> str:
        """Regex matching any `<fused_qname>.<eid>.<proj>` where
        proj ∈ {gate_proj, up_proj, down_proj}. Uses `[.]` (not `\\.`)
        for literal-dot escapes, matching the rest of this file's
        regex-target style."""
        escaped = fused_qname.replace(".", "[.]")
        return (
            f"re:^{escaped}[.][0-9]+[.](gate_proj|up_proj|down_proj)$"
        )

    for fused_qname, states in packed_fused_states.items():
        if len(states) > 1:
            raise RuntimeError(
                f"[export-stream] FusedMoE at {fused_qname!r} has mixed "
                f"states across projections {states}; promote_moe_pair "
                f"should have forced gate_up_proj and down_proj to share "
                f"a scheme before this point."
            )
        state = next(iter(states))
        regex = _per_expert_regex_for(fused_qname)
        if state == "IGNORE":
            ignore.append(regex)
        else:
            by_fmt.setdefault(state, []).append(regex)

    # Fused-linear target emission. vLLM's model-loading time fuses
    # siblings from `packed_modules_mapping` into a single packed Linear
    # (e.g. Qwen3.5 DeltaNet's `in_proj_qkv + in_proj_z → in_proj_qkvz`,
    # standard `q_proj + k_proj + v_proj → qkv_proj`). Scheme dispatch
    # keys off the FUSED module's prefix, so our config must list that
    # fused name alongside the siblings. When all expected siblings
    # share one format, emit the fused name into that format's target
    # list; when all land in ignore, emit the fused name into ignore.
    # Mixed-format fused groups are blocked upstream by the allocator's
    # `fused_sibling_group` pre-pass — but we defensively skip emitting
    # a fused target in that case rather than guess.
    if packed_mapping:
        # Map leaf sibling → fused-name, using packed_mapping that vLLM
        # reads at load time.
        leaf_to_fused = {s: fused for fused, sibs in packed_mapping.items()
                         for s in sibs}

        # Build parent-path → {leaf: (fmt|IGNORE, vllm_name)} for every
        # live entry (assignment + extra_ignore + bf16_passthrough).
        def _parent_leaf(vname: str):
            parts = vname.rsplit(".", 1)
            if len(parts) != 2:
                return None, vname
            return parts[0], parts[1]

        # (parent, leaf) → (fmt or "IGNORE")
        leaf_state: dict[tuple[str, str], str] = {}
        for fmt, names in by_fmt.items():
            for vname in names:
                parent, leaf = _parent_leaf(vname)
                if parent is None:
                    continue
                leaf_state[(parent, leaf)] = fmt
        ignore_set = set(ignore)
        for vname in ignore_set:
            parent, leaf = _parent_leaf(vname)
            if parent is None:
                continue
            leaf_state.setdefault((parent, leaf), "IGNORE")

        # For each (parent, fused) pair where all siblings are present
        # and share a state, emit the fused-name target.
        fused_emitted: set[str] = set()
        parents = {p for (p, _) in leaf_state}
        for parent in parents:
            for fused_name, sibs in packed_mapping.items():
                # Skip degenerate fused definitions (single-sibling).
                if len(sibs) < 2:
                    continue
                states = [leaf_state.get((parent, s)) for s in sibs]
                if any(s is None for s in states):
                    continue  # not all siblings present → skip
                if len(set(states)) != 1:
                    continue  # mixed formats → caller's bug; don't emit
                state = states[0]
                fused_vllm_name = f"{parent}.{fused_name}"
                if fused_vllm_name in fused_emitted:
                    continue
                fused_emitted.add(fused_vllm_name)
                if state == "IGNORE":
                    ignore.append(fused_vllm_name)
                else:
                    by_fmt.setdefault(state, []).append(fused_vllm_name)

    if not by_fmt:
        return {}

    sizes = {k: len(v) for k, v in by_fmt.items()}
    catchall = max(sizes, key=sizes.get) if sizes else None
    config_groups = {}
    idx = 0
    for fmt, names in by_fmt.items():
        if fmt == catchall:
            continue
        scheme = deepcopy(FORMAT_SCHEME[fmt])
        scheme["targets"] = _build_target_list(names)
        config_groups[f"group_{idx}"] = scheme
        idx += 1
    if catchall is not None:
        scheme = deepcopy(FORMAT_SCHEME[catchall])
        # Explicit per-name targets, NOT a class-name catch-all
        # ("Linear"). The class-name catch-all matches via a substring
        # check against module class (e.g. MergedColumnParallelLinear)
        # and short-circuits vLLM's fused-layer regex resolution, which
        # is needed to route the explicit per-component MXFP8 targets
        # to vLLM's fused parameter (in_proj_qkvz, qkv_proj, etc.).
        # `_build_target_list` collapses per-expert enumerations into
        # compact regexes so a 256-expert / 62-layer MoE emits
        # a few hundred targets instead of ~47k. The profile's
        # per-expert regexes remain as a safety-net for any
        # per-expert Linear not captured by the collapse (e.g.
        # stray experts the recipe didn't enumerate).
        expert_regexes = []
        if (r := profile.per_expert_moe_regex()) is not None:
            expert_regexes.append(r)
        if (r := profile.per_expert_mtp_regex()) is not None:
            expert_regexes.append(r)
        scheme["targets"] = _build_target_list(by_fmt[catchall]) + expert_regexes
        config_groups[f"group_{idx}"] = scheme

    return {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": config_groups,
        "ignore": sorted(set(ignore)),
        "quantization_status": "compressed",
    }


# ---------------------------------------------------------------------------
# Recipe canonicalization + Main
# ---------------------------------------------------------------------------
# Per-expert siblings map to a fused packed parent at recipe level.
# If the parent IS quantized, the per-expert source keys are already
# covered and must NOT be added to `extra_ignore` — otherwise vLLM's
# compressed-tensors loader marks the FusedMoE layer as un-quantized
# and the NVFP4 scale params (w2_input_global_scale, ...) never get
# registered, crashing at weight-load.
_PER_EXPERT_RE = re.compile(
    r"^(?P<prefix>.+\.experts)\.\d+\.(?P<proj>gate|up|down)_proj$")


def _per_expert_parent(base: str) -> str | None:
    """Map a per-expert source tensor base like
    `model.layers.0.mlp.experts.3.gate_proj` to its packed parent
    `model.layers.0.mlp.experts.gate_up_proj` / `.down_proj`, or None
    if `base` is not a per-expert tensor."""
    m = _PER_EXPERT_RE.match(base)
    if not m:
        return None
    proj = m.group("proj")
    parent = "gate_up_proj" if proj in ("gate", "up") else "down_proj"
    return f"{m.group('prefix')}.{parent}"


def compute_extra_ignore(source_shape_iter, assignment: dict[str, str],
                         prune_manifest: dict | None = None) -> list[str]:
    """Return the list of 2D `.weight` basenames that must be added to
    the compressed-tensors `ignore` set because the recipe doesn't cover
    them.

    `source_shape_iter` yields `(ckpt_key, shape)` for every tensor in
    the source checkpoint (or None for shape when unknown — treated as
    non-2D and skipped). `assignment` maps recipe names to formats.

    Per-expert source keys (e.g. `...experts.3.gate_proj.weight`) are
    NOT added to `extra_ignore` when their packed parent is in the
    assignment — the parent's emitted compressed-tensors scheme already
    covers them at vLLM load time, and adding the per-expert name to
    `ignore` would mark the FusedMoE layer as un-quantized.

    `prune_manifest` (when supplied) is the allocator's expert-prune
    sidecar keyed by router qname. Pruned experts are dropped from the
    output checkpoint and their slots renumbered to dense 0..K-1, so
    referring to them in `ignore` by their *original* eid produces
    stale entries that don't match any module vLLM ever constructs.
    Filter them out — the kept experts are already covered by the
    parent FusedMoE scheme, and pruned ones simply don't exist anymore.
    """
    extra_ignore: list[str] = []
    seen_recipe = set(assignment)
    # Build set of pruned (full source eid path prefixes) we should drop.
    # Each manifest entry's router_qname is the parent of `.experts.N.X_proj`,
    # so pruned eids live at f"{parent}.experts.{eid}" where parent is the
    # router_qname's parent. e.g. router=model.layers.0.mlp.gate ->
    # parent=model.layers.0.mlp, pruned base=model.layers.0.mlp.experts.102
    pruned_bases: set[str] = set()
    if prune_manifest:
        for _router_qname, entry in prune_manifest.items():
            parent_path = _router_qname.rsplit(".", 1)[0]
            for orig_eid in entry.get("pruned_expert_ids", []):
                pruned_bases.add(f"{parent_path}.experts.{orig_eid}")
    for ckpt_key, shape in source_shape_iter:
        if not ckpt_key.endswith(".weight"):
            continue
        base = ckpt_key[:-7]
        recipe_name = ("model." + base[len("model.language_model."):]
                       if base.startswith("model.language_model.")
                       else base)
        if recipe_name in seen_recipe:
            continue
        # Skip pruned experts — they're absent from the renumbered output
        # checkpoint, so emitting an ignore for their original-eid path
        # produces stale config entries that match nothing in the served
        # model.
        if pruned_bases and any(
                recipe_name.startswith(p + ".") or recipe_name == p
                for p in pruned_bases):
            continue
        parent = _per_expert_parent(recipe_name)
        if parent is not None and parent in seen_recipe:
            continue
        if shape is None or len(shape) != 2:
            continue
        extra_ignore.append(base)
    return extra_ignore


def _halo_hidden_from_config(cfg) -> tuple[int | None, str | None]:
    from .halo import halo_hidden_from_config

    return halo_hidden_from_config(cfg)


def _halo_config_bool(cfg, key: str) -> bool:
    from .halo import halo_config_bool

    return halo_config_bool(cfg, key)


def _validate_halo_export_support(profile, cfg, hidden: int) -> None:
    """Fail fast for HALO topologies this exporter cannot rotate safely."""
    from .halo import validate_halo_export_support

    validate_halo_export_support(profile, cfg, hidden)


def _validate_halo_cache_inputs(
    args,
    production_cache=None,
    *,
    expected_halo: dict[str, object] | None = None,
) -> None:
    """Reject HALO/cache combinations that cannot preserve semantics."""
    if not args.production_weight_cache or production_cache is None:
        return
    meta = dict(getattr(production_cache, "metadata", {}) or {})
    cache_halo = dict(meta.get("halo", {}) or {})
    cache_mode = str(cache_halo.get("mode", "off"))
    requested_mode = str(args.halo_mode)

    if requested_mode == "off":
        if cache_mode != "off":
            raise RuntimeError(
                "[halo] production-weight-cache was rendered with "
                f"HALO mode={cache_mode!r}, but export requested "
                "--halo-mode off. Export with matching --halo-mode/seed "
                "or use a no-HALO production cache."
            )
        return

    if cache_mode == "off":
        raise RuntimeError(
            "[halo] --production-weight-cache is incompatible with "
            "--halo-mode random unless the cache metadata confirms it "
            "was rendered from the same HALO-rotated source. Re-render a "
            "HALO-specific production cache from activations, or export "
            "without --production-weight-cache for a research-only path."
        )
    if cache_mode != requested_mode:
        raise RuntimeError(
            "[halo] production-weight-cache HALO mode mismatch: "
            f"cache={cache_mode!r} requested={requested_mode!r}")
    cache_seed = cache_halo.get("seed")
    if cache_seed is None or int(cache_seed) != int(args.halo_seed):
        raise RuntimeError(
            "[halo] production-weight-cache HALO seed mismatch: "
            f"cache={cache_seed!r} requested={args.halo_seed!r}")
    if expected_halo is not None:
        for key in ("dim", "rotation_hash", "profile"):
            expected = expected_halo.get(key)
            actual = cache_halo.get(key)
            if expected is not None and actual != expected:
                raise RuntimeError(
                    "[halo] production-weight-cache HALO metadata mismatch "
                    f"for {key}: cache={actual!r} expected={expected!r}")


def main():
    global _INPUT_GLOBAL_SCALES, _CACHED_ACTIVATIONS, _ACTIVATION_CACHE_FINGERPRINT
    global _PRODUCTION_WEIGHT_CACHE, _PRODUCTION_CACHE_FINGERPRINT
    global _PRODUCTION_CACHE_PREFETCH_WORKERS, _NVFP4_SCALE_RULE
    global _AWQ_PROPER_SCALES
    _INPUT_GLOBAL_SCALES = None
    _CACHED_ACTIVATIONS = None
    _ACTIVATION_CACHE_FINGERPRINT = None
    _PRODUCTION_WEIGHT_CACHE = None
    _PRODUCTION_CACHE_FINGERPRINT = None
    _NVFP4_SCALE_RULE = resolve_nvfp4_scale_rule()
    _AWQ_PROPER_SCALES = {}

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True,
                    help="HF model dir (source safetensors + config.json)")
    ap.add_argument("--layer-config", default=None,
                    help="layer_config.json from allocator.py. Optional when "
                         "--perturbed-x-dir is supplied.")
    ap.add_argument("--prune-manifest", default=None,
                    help="Optional path to an expert-prune sidecar JSON "
                         "emitted by the allocator at "
                         "`<layer_config>.prune.json`. When omitted, the "
                         "exporter auto-detects that path and uses it if "
                         "it exists; pass an empty string to force a "
                         "non-prune export even when a sidecar is "
                         "present. A non-empty manifest drops pruned "
                         "experts' weights, reindexes kept experts to "
                         "dense 0..K-1, shrinks the router weight's "
                         "out-dim, and updates config.json's expert "
                         "count fields.")
    ap.add_argument("--output", required=True,
                    help="Output directory for the compressed checkpoint")
    ap.add_argument("--shard-bytes", type=int, default=5 * 1024**3,
                    help="Approx per-shard size in bytes (default 5 GiB)")
    ap.add_argument("--device", default="cuda",
                    help="CUDA device for quantization arithmetic. Layer "
                         "weights are read into this device; "
                         "_quantize_2d / _quantize_3d_packed run here; "
                         "outputs are moved to CPU before storage. CPU is "
                         "rejected for production quantization.")
    ap.add_argument("--offload-folder", default=None,
                    help="Accelerate disk-offload folder (defaults to "
                         "sibling of output).")
    ap.add_argument("--ignore", nargs="*", default=["lm_head"],
                    help="Module qnames to keep at bf16 even if the "
                         "allocator assigned another format. "
                         "lm_head is ignored by default because vLLM's "
                         "ParallelLMHead module only accepts a single "
                         "`weight` parameter — it does not support the "
                         "compressed-tensors NVFP4/MXFP8 layout "
                         "(weight_packed + weight_scale + global_scales). "
                         "Quantizing lm_head here produces a valid recipe "
                         "but vLLM rejects it at load time with "
                         "'There is no module or parameter named "
                         "lm_head.input_global_scale in "
                         "<ForCausalLM>'. This is a RUNTIME limitation, "
                         "not an allocator choice — the probe + cost "
                         "stages measure lm_head's sensitivity correctly "
                         "and the allocator will happily place NVFP4 for "
                         "it (saving ~0.7 GB on 35B / ~1.1 GB on 122B). "
                         "Remove this default only if you're exporting "
                         "for a runtime that supports quantized "
                         "ParallelLMHead or patches vLLM's registration.")
    ap.add_argument("--activation-cache-dir", default=None,
                    help="Probe's activation cache directory. When "
                         "supplied, per-Linear input_global_scale is "
                         "computed from cached activations "
                         "(max_abs/6.0) instead of the 1.0 default. "
                         "Typically ~1-3%% PPL improvement on NVFP4.")
    ap.add_argument("--production-weight-cache", default=None,
                    help="Pickled ProductionWeightCache containing "
                         "already-rendered production weights. When "
                         "supplied, export packs those weights directly "
                         "instead of recomputing GPTQ/scale-sweep from "
                         "raw activations. This is the faithful path for "
                         "candidates measured with production_weight_cache.")
    ap.add_argument("--production-cache-variant-map", default=None,
                    help="JSON qname->internal cache-format map, or a "
                         "kl_sensitivity_probe payload containing "
                         "chosen_cache_variants. Runtime formats remain "
                         "those in --layer-config; this only selects "
                         "alternate rendered cache entries such as "
                         "PrismaClip's NVFP4 variant.")
    ap.add_argument("--production-cache-dir-override", default=None,
                    help="Override the backing shard directory stored "
                         "inside --production-weight-cache, for caches "
                         "moved between containers or host paths.")
    ap.add_argument("--production-cache-lru-gb", type=float, default=24.0,
                    help="Resident tensor budget for disk-backed production "
                         "cache loads. Layer export always prefetches the "
                         "current layer into this LRU.")
    ap.add_argument("--production-cache-prefetch-workers", type=int, default=4,
                    help="Thread count for production-cache prefetch.")
    ap.add_argument("--perturbed-x-dir", default=None,
                    help="Directory containing final_layer_config.json and "
                         "activation cache files from a prior production "
                         "calibration/polish run. When supplied, defaults "
                         "--layer-config and --activation-cache-dir from it.")
    # Activation-aware passes.
    #
    # AWQ is a preconditioner, not a replacement for GPTQ/scale_sweep:
    # search a per-predecessor scale by rendered-weight output MSE, fold the
    # reciprocal into RMSNorm gamma, then run the existing objectives in the
    # transformed activation coordinates. It stays opt-in until measured.
    ap.add_argument("--awq", dest="awq", default=None,
                    action=argparse.BooleanOptionalAction,
                    help="AWQ-v2 per-input-channel scale search + gamma fold. "
                         "Opt-in unless the supplied production cache was "
                         "built with awq. Runs before GPTQ/scale_sweep and "
                         "is experimental until KL gates clear.")
    ap.add_argument("--gptq", dest="gptq", default=None,
                    action=argparse.BooleanOptionalAction,
                    help="GPTQ one-shot OBS rounding with block-wise "
                         "error propagation (NVFP4 only; skipped on "
                         "MXFP8). Auto-on when --activation-cache-dir "
                         "is supplied. Measured -2.7%% PPL on Qwen3.6-35B.")
    ap.add_argument("--act-weighted-round", dest="awq_round", default=None,
                    action=argparse.BooleanOptionalAction,
                    help="Activation-weighted rounding polish on NVFP4 "
                         "(per-weight Δw²·E[a²] minimization at fixed "
                         "group scale). OFF by default — permutation "
                         "bake-off showed it undoes most of GPTQ's "
                         "benefit (geomean out_mse ratio: GPTQ=0.41, "
                         "GPTQ+act_round=0.99 ≈ RTN). Pass "
                         "--act-weighted-round to opt in.")
    ap.add_argument("--scale-sweep", dest="scale_sweep", default=None,
                    action=argparse.BooleanOptionalAction,
                    help="Per-group 1-D scale sweep with RTN rounding on "
                         "NVFP4 — closed-form analog of AutoRound's SGD. "
                         "Auto-on when --activation-cache-dir is supplied. "
                         "Measured best-in-bake-off when composed after "
                         "GPTQ: geomean out_mse ratio = 0.33 vs GPTQ-only "
                         "0.41 vs RTN 1.0, on Qwen3.6-35B visual+MTP "
                         "Linears.")
    ap.add_argument("--export-cache-dir", default=None,
                    help="Per-layer cache dir for resumable export. When "
                         "set, each layer's emitted tensor dict is "
                         "torch.save'd to <cache_dir>/layer_NNN.pt right "
                         "after quantization. On a restart, layers whose "
                         "cache file exists are SKIPPED — their tensors "
                         "are loaded from cache and replayed into the "
                         "shard writer without redoing the AWQ + GPTQ + "
                         "scale_sweep work. Recovers full progress on a "
                         "mid-flight kill (which today restarts from "
                         "layer 0 every time). Cache is removed at end of "
                         "successful export. Disk overhead: ~2 GB per "
                         "MoE layer = ~120 GB transient on a 62-layer "
                         "MiniMax-class model, freed on completion.")
    ap.add_argument("--keep-export-cache", action="store_true",
                    default=False,
                    help="Don't remove --export-cache-dir on success. "
                         "Useful for debugging or comparing two exports "
                         "against the same cache.")
    ap.add_argument("--halo-mode", default="off",
                    choices=("off", "random"),
                    help="HALO rotation preprocessor (EXPERIMENTAL, opt-in; "
                         "default OFF). When 'random', applies a random "
                         "Hadamard rotation R to the residual stream and "
                         "absorbs R into adjacent Linear weights. Diffuses "
                         "outliers across channels — downstream NVFP4/MXFP8 "
                         "RTN reconstruction error is lower in theory. No "
                         "new vLLM kernel required (R is absorbed into "
                         "weights and norms). Literature gain on Llama-class "
                         "W4A4 is ~0.20-0.30 PPL against an RTN baseline; "
                         "the gain on top of PrismaQuant's full GPTQ + "
                         "scale_sweep + activation_clip + sibling-globals "
                         "stack is UNMEASURED on every architecture as of "
                         "2026-05-09 — the published Qwen3.6-27B artifact "
                         "does not use HALO. Use only for research / Pareto "
                         "exploration, not ship-grade artifacts, until "
                         "per-arch quality wins have been measured against "
                         "the no-HALO baseline. Correctness verified on "
                         "Qwen3.5/3.6 dense (untied-lm_head + offset-residual "
                         "RMSNorm fold). Critical: assumes standard "
                         "transformer block topology (input_layernorm + "
                         "q/k/v/o_proj, post_attention_layernorm + "
                         "gate/up/down_proj), untied embeddings, and a "
                         "standard dense residual stream. Non-power-of-2 "
                         "hidden sizes use a structured block-Hadamard "
                         "rotation. Profile-specific overrides are still "
                         "needed for packed MoE or non-standard residual "
                         "topologies. MTP spec-decode acceptance under HALO "
                         "is unvalidated — manifest flags "
                         "`mtp_policy: passthrough_requires_spec_decode_validation`.")
    ap.add_argument("--halo-seed", type=int, default=0,
                    help="RNG seed for HALO sign-diagonal in random "
                         "Hadamard. Saved alongside the artifact at "
                         "halo_rotation.pt for forensic reproducibility.")
    args = ap.parse_args()
    _validate_halo_cache_inputs(args)

    from .model_profiles import detect_profile
    profile = detect_profile(args.model)
    print(f"[export-stream] model profile: {profile.name}", flush=True)

    if args.perturbed_x_dir:
        px_layer_config, px_cache_dir = _resolve_perturbed_x_export_inputs(
            args.perturbed_x_dir
        )
        if args.layer_config is None:
            args.layer_config = str(px_layer_config)
        if args.activation_cache_dir is None:
            args.activation_cache_dir = str(px_cache_dir)
        print("[export-stream] perturbed-X inputs: "
              f"layer_config={args.layer_config} "
              f"activation_cache_dir={args.activation_cache_dir}",
              flush=True)
    if args.layer_config is None:
        ap.error("--layer-config is required unless --perturbed-x-dir is supplied")

    with open(args.layer_config) as _lc_for_cache:
        _layer_config_payload_for_cache = json.load(_lc_for_cache)
    validate_layer_config_payload(_layer_config_payload_for_cache, args.layer_config)
    _assignment_for_cache = _canonicalize_assignment(_layer_config_payload_for_cache)
    _assignment_for_cache, _ = _coerce_runtime_legal_assignment(
        args.model,
        _assignment_for_cache,
    )

    if args.production_weight_cache:
        import pickle

        with open(args.production_weight_cache, "rb") as fh:
            production_cache = pickle.load(fh)
        if args.production_cache_dir_override:
            production_cache.relocate(args.production_cache_dir_override)
        if args.production_cache_lru_gb and args.production_cache_lru_gb > 0:
            production_cache.enable_lru(
                int(float(args.production_cache_lru_gb) * 1024**3)
            )
        variant_map = _load_production_cache_variant_map(
            args.production_cache_variant_map
        )
        if variant_map:
            from prismaquant.production_weight_cache import (
                ProductionWeightCacheVariantView,
            )

            production_cache = ProductionWeightCacheVariantView(
                production_cache,
                variant_map,
            )
            print(
                "[export-stream] production-cache variants: "
                f"{len(variant_map)} qnames",
                flush=True,
            )
        _validate_halo_cache_inputs(args, production_cache)
        _PRODUCTION_WEIGHT_CACHE = production_cache
        _PRODUCTION_CACHE_PREFETCH_WORKERS = max(
            1, int(args.production_cache_prefetch_workers)
        )
        expected_keys, missing_keys = _production_cache_expected_keys(
            _assignment_for_cache
        )
        if missing_keys:
            raise RuntimeError(
                "[export-stream] production-weight-cache missing recipe "
                f"entries: {len(missing_keys)} sample={missing_keys[:8]}"
            )
        files = production_cache.verify_files(expected_keys)
        if files["missing"]:
            raise RuntimeError(
                "[export-stream] production-weight-cache backing files "
                f"missing: {len(files['missing'])} sample={files['missing'][:8]}"
            )
        _PRODUCTION_CACHE_FINGERPRINT = _production_cache_fingerprint(
            production_cache,
            expected_keys,
        )
        _INPUT_GLOBAL_SCALES = _production_cache_scales(production_cache)
        print(
            "[export-stream] production-weight-cache direct path: "
            f"{len(expected_keys)} entries, "
            f"lru={args.production_cache_lru_gb:.1f} GiB, "
            f"prefetch_workers={_PRODUCTION_CACHE_PREFETCH_WORKERS}",
            flush=True,
        )

    # Resolve flag defaults.
    cache_supplied = bool(args.activation_cache_dir)
    cache_fold_scale_enabled = _production_cache_fold_scale_enabled(
        _PRODUCTION_WEIGHT_CACHE,
    )
    # Fold-scale transforms: explicit AWQ flag wins for legacy activation-cache
    # export; otherwise inherit from an AWQ/SmoothQuant-rendered production
    # cache so export folds the precomputed scales.
    awq_enabled = bool(args.awq) if args.awq is not None else cache_fold_scale_enabled
    # GPTQ + scale-sweep: ON iff activation cache supplied.
    gptq_enabled = args.gptq if args.gptq is not None else cache_supplied
    # act_round: OFF by default (bake-off showed it reverts GPTQ to RTN).
    awq_round_enabled = bool(args.awq_round) if args.awq_round is not None else False
    # scale_sweep: ON iff activation cache supplied.
    scale_sweep_enabled = (args.scale_sweep if args.scale_sweep is not None
                           else cache_supplied)
    act_passes_any = (awq_enabled or gptq_enabled or awq_round_enabled
                      or scale_sweep_enabled)
    # The activation-aware passes need the actual activations, not just
    # the scale summary. We only load raw activations when at least one
    # pass is enabled.
    if act_passes_any and not cache_supplied and not cache_fold_scale_enabled:
        print("[export-stream] WARN activation-aware passes requested "
              "but no --activation-cache-dir; disabling.", flush=True)
        awq_enabled = gptq_enabled = awq_round_enabled = False
        scale_sweep_enabled = False
        act_passes_any = False
    print(f"[export-stream] act-aware passes: awq={awq_enabled} "
          f"gptq={gptq_enabled} awq_round={awq_round_enabled} "
          f"scale_sweep={scale_sweep_enabled}", flush=True)
    print(f"[export-stream] NVFP4 scale rule: {_nvfp4_scale_rule_from_env()}",
          flush=True)
    # Publish to the module-level config so `_quantize_2d` picks them
    # up from every call site without needing the flags threaded
    # through `materialize_tensors_streaming` + MTP helpers.
    _ACT_AWARE_FLAGS["awq"] = awq_enabled
    _ACT_AWARE_FLAGS["gptq"] = gptq_enabled
    _ACT_AWARE_FLAGS["awq_round"] = awq_round_enabled
    _ACT_AWARE_FLAGS["scale_sweep"] = scale_sweep_enabled

    # Populate the module-level input-global-scale cache (used by
    # `_quantize_2d` for NVFP4 linears) from cached activations.
    # Same cache is reused to populate _CACHED_ACTIVATIONS when any
    # act-aware pass is enabled.
    if args.activation_cache_dir and _PRODUCTION_WEIGHT_CACHE is not None:
        print("[export-stream] production-weight-cache supplied; using its "
              "activation scales and pre-rendered weights for assigned "
              "Linears. Raw activation cache will not drive body export.",
              flush=True)
    elif args.activation_cache_dir:
        from .measure_quant_cost import ActivationIndex
        cache_dir = Path(args.activation_cache_dir)
        if not cache_dir.exists():
            print(f"[export-stream] WARN activation cache dir {cache_dir} "
                  f"missing; input_global_scale falls back to "
                  f"{DEFAULT_INPUT_GLOBAL_SCALE}", flush=True)
            _ACTIVATION_CACHE_FINGERPRINT = {
                "path": str(cache_dir.resolve()),
                "missing": True,
            }
        else:
            # Pull candidate names from the recipe — ActivationIndex
            # only loads for names that actually have a cached file.
            with open(args.layer_config) as _lc:
                _recipe_payload = json.load(_lc)
            validate_layer_config_payload(_recipe_payload, args.layer_config)
            _recipe_names = list(_recipe_payload.keys())
            idx = ActivationIndex(cache_dir, _recipe_names)
            _ACTIVATION_CACHE_FINGERPRINT = _activation_index_fingerprint(
                idx, cache_dir)
            scales: dict[str, float] = {}
            for name in idx.names():
                try:
                    acts = idx.load(name)
                    scales[name] = compute_nvfp4_input_global_scale(acts)
                except Exception as e:
                    print(f"[export-stream] WARN could not load "
                          f"activations for {name}: {e}", flush=True)
            # Unify input_global_scale across fused-sibling groups.
            # vLLM's fused Linear loader concatenates q/k/v (and gate/up)
            # into a single tensor and applies ONE input scale at
            # forward time. If q/k/v scales differ the warning
            #   "global scale for input or weight are different for
            #    parallel layers (e.g. q_proj, k_proj, v_proj). This
            #    will likely result in reduced accuracy."
            # fires at vLLM load. q/k/v siblings receive the same
            # upstream activation in principle, but captured per-
            # Linear from different shard subsamples, so the computed
            # max/6 values can drift by a float-precision tick. Take
            # the max over the group so vLLM runs on the conservative
            # (larger) scale for every sibling.
            scales = _unify_input_global_scales_across_fused_siblings(scales)
            _INPUT_GLOBAL_SCALES = scales
            if act_passes_any:
                _CACHED_ACTIVATIONS = _LazyActivationCache(idx)
                print(f"[export-stream] raw activations will be loaded "
                      f"lazily for AWQ/GPTQ/round passes "
                      f"({len(idx)}/{len(_recipe_names)} Linears indexed)",
                      flush=True)
            print(f"[export-stream] input_global_scale calibrated for "
                  f"{len(scales)}/{len(_recipe_names)} Linears from "
                  f"{cache_dir}", flush=True)

    with open(args.layer_config) as f:
        raw_recipe = json.load(f)
    validate_layer_config_payload(raw_recipe, args.layer_config)
    assignment = _canonicalize_assignment(raw_recipe)
    assignment, runtime_coerced = _coerce_runtime_legal_assignment(
        args.model,
        assignment,
    )
    if runtime_coerced:
        print(
            "[export-stream] runtime format coercions: "
            f"{len(runtime_coerced)} MXFP8 Linears -> BF16 "
            "(target runtime does not support those MXFP8 shapes). "
            f"sample={runtime_coerced[:6]}",
            flush=True,
        )
    validate_mtp_assignment_coverage(args.model, assignment, profile)
    fmts = Counter(assignment.values())
    print(f"[export-stream] recipe: {len(assignment)} entries  mix={dict(fmts)}",
          flush=True)

    # Prune manifest: explicit path (empty string = opt-out), else
    # auto-discover sidecar next to layer_config.json.
    if args.prune_manifest is None:
        default_sidecar = Path(args.layer_config + ".prune.json")
        prune_manifest = _load_prune_manifest(
            default_sidecar if default_sidecar.exists() else None
        )
    elif args.prune_manifest == "":
        prune_manifest = {}
    else:
        prune_manifest = _load_prune_manifest(args.prune_manifest)

    from prismaquant.gpu_guard import require_cuda_hot_path

    dtype = torch.bfloat16
    device = require_cuda_hot_path(
        "export_native_compressed",
        args.device,
    )
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    bf16_passthrough = set(args.ignore)
    if args.offload_folder is None:
        args.offload_folder = str(out_dir / "_streaming_offload")

    # Rename body keys → `model.language_model.` on disk for multimodal-
    # umbrella arches (Qwen3.5/3.6 ConditionalGeneration, Gemma 4
    # ConditionalGeneration). Our streaming loop produces the text-only
    # `model.layers.X.*` form.
    body_infix = getattr(profile, "body_ondisk_infix", None)
    if callable(body_infix):
        infix = body_infix()
    else:
        # Default: Qwen3.5/3.6 pattern. Profiles for non-multimodal
        # archs can return "" and we'll skip the rename.
        infix = "language_model." if profile.name.startswith("qwen3_5") else ""

    def _rename_body_batch(
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if not infix:
            return batch
        renamed: dict[str, torch.Tensor] = {}
        for k, v in batch.items():
            if (k.startswith("model.layers.")
                    or k.startswith("model.embed_tokens")
                    or k.startswith("model.norm")):
                renamed[f"model.{infix}{k[len('model.'):]}"] = v
            else:
                renamed[k] = v
        return renamed

    writer = IncrementalSafetensorsWriter(out_dir, args.shard_bytes)
    if infix:
        print(f"[export-stream] streaming body rename → model.{infix}...",
              flush=True)

    # HALO rotation matrix (#4). Generated once; applied in
    # materialize_tensors_streaming to head + each layer.
    halo_R = None
    halo_meta = {"mode": "off"}
    if args.halo_mode == "random":
        print("[halo] EXPERIMENTAL: HALO is enabled. Pareto win on top of "
              "PrismaQuant's GPTQ + scale_sweep + activation_clip stack is "
              "UNMEASURED as of 2026-05-09. Treat the resulting artifact as a "
              "research output, not ship-grade, until KL/PPL has been "
              "compared against the same recipe with --halo-mode off.",
              flush=True)
        from .halo import halo_metadata, random_hadamard
        from transformers import AutoConfig as _AC

        # Discover residual-stream dim from config. Multimodal configs
        # nest hidden_size under text_config/language_model_config. The
        # validator below rejects unsupported topologies before we spend
        # time materializing heads or accidentally reusing a stale cache.
        _cfg = _AC.from_pretrained(args.model, trust_remote_code=True)
        _hidden, _hidden_path = _halo_hidden_from_config(_cfg)
        if _hidden is None:
            raise RuntimeError(
                "[halo] cannot determine hidden_size from config — "
                "needed for HALO rotation dimension. Probed: "
                "hidden_size, text_config.hidden_size, "
                "language_model_config.hidden_size, "
                "llm_config.hidden_size.")
        _validate_halo_export_support(profile, _cfg, _hidden)
        halo_R = random_hadamard(_hidden, seed=args.halo_seed)
        mtp_policy = "not_present"
        if getattr(profile, "has_mtp", lambda: False)():
            mtp_policy = "passthrough_requires_spec_decode_validation"
            print(
                "[halo] profile has MTP weights; body/head HALO is enabled "
                "and MTP tensors remain on the normal export path. Target "
                "logits without speculative decoding are covered; MTP "
                "acceptance should be validated separately when serving with "
                "speculative decoding.",
                flush=True,
            )
        halo_meta = halo_metadata(
            halo_R,
            mode="random",
            seed=args.halo_seed,
            hidden_path=_hidden_path,
            profile=profile,
            mtp_policy=mtp_policy,
        )
        if _PRODUCTION_WEIGHT_CACHE is not None:
            _validate_halo_cache_inputs(
                args,
                _PRODUCTION_WEIGHT_CACHE,
                expected_halo=halo_meta,
            )
        print(f"[halo] mode=random seed={args.halo_seed} "
              f"dim={_hidden} hidden_path={_hidden_path} "
              f"blocks={halo_meta['block_sizes']} "
              f"hash={halo_meta['rotation_hash']}", flush=True)
        # Persist R alongside the artifact for forensic reproducibility.
        os.makedirs(out_dir, exist_ok=True)
        torch.save({"R": halo_R.cpu(), "seed": args.halo_seed,
                    "mode": "random", "dim": _hidden,
                    "block_sizes": halo_meta["block_sizes"],
                    "rotation_hash": halo_meta["rotation_hash"],
                    "mtp_policy": mtp_policy},
                   os.path.join(out_dir, "halo_rotation.pt"))

    tensors, hist = materialize_tensors_streaming(
        args.model, assignment,
        profile=profile, bf16_passthrough=bf16_passthrough,
        dtype=dtype, device=device,
        offload_folder=args.offload_folder,
        prune_manifest=prune_manifest,
        tensor_sink=lambda batch: writer.add_tensors(_rename_body_batch(batch)),
        export_cache_dir=args.export_cache_dir,
        halo_R=halo_R,
    )
    print(f"[export-stream] streamed materialization complete "
          f"resident_tensors={len(tensors)}  hist={hist}",
          flush=True)

    # MTP materialization if the profile has heads. Uses the in-memory
    # helper — MTP heads are small enough that full-model residency
    # isn't a concern.
    mtp_tensors: dict[str, torch.Tensor] = {}
    if profile.has_mtp():
        print("[export-stream] materializing MTP tensors ...", flush=True)
        mtp_tensors = _materialize_mtp_tensors(
            args.model, assignment,
            bf16_passthrough=bf16_passthrough, hist=hist,
            device=device)
        print(f"[export-stream] MTP: {len(mtp_tensors)} tensors", flush=True)
    else:
        print(f"[export-stream] profile '{profile.name}' has no MTP — "
              "skipping", flush=True)

    # Merge source passthrough (visual/audio towers etc.) that aren't
    # part of our streaming pass. Drop entries that MTP materialize
    # already covered.
    passthrough_prefixes = tuple(profile.source_passthrough_prefixes())
    if passthrough_prefixes:
        src_extra = _load_source_passthrough(
            args.model, prefix_filters=passthrough_prefixes)
        materialized_bases: set[str] = set()
        for k in mtp_tensors:
            base = k
            for suf in (".weight_packed", ".weight_scale",
                        ".weight_global_scale", ".input_global_scale",
                        ".weight"):
                if k.endswith(suf):
                    base = k[:-len(suf)] + ".weight"
                    break
            materialized_bases.add(base)
            m = re.match(r"^(mtp\.layers\.\d+\.mlp\.experts)\.\d+\.(gate|up|down)_proj\.", k)
            if m:
                if m.group(2) in ("gate", "up"):
                    materialized_bases.add(f"{m.group(1)}.gate_up_proj")
                else:
                    materialized_bases.add(f"{m.group(1)}.down_proj")
        src_extra = {k: v for k, v in src_extra.items()
                     if k not in materialized_bases}
        for k in list(src_extra.keys()):
            if k in writer.seen_keys or k in mtp_tensors:
                del src_extra[k]

        # Phase 1 visual-encoder quant: when the allocator's recipe
        # assigns a non-BF16 format to a visual Linear, run its 2D
        # weight through `_quantize_2d` before emit. BF16 entries and
        # non-Linear tensors (norms, conv1d, biases, buffers) pass
        # through unchanged. See allocator's `--visual-format` docstring
        # for why this is a uniform override rather than a per-Linear
        # decision — text-only probe never exercises the visual tower.
        src_extra = _apply_visual_recipe_quant(
            src_extra, assignment, device=device)

        writer.add_tensors(mtp_tensors)
        writer.add_tensors(src_extra)
        print(f"[export-stream] merged {len(src_extra)} source-passthrough + "
              f"{len(mtp_tensors)} MTP tensors", flush=True)
    else:
        writer.add_tensors(mtp_tensors)

    print("[export-stream] finalizing safetensors shards ...", flush=True)
    t_write = time.time()
    writer.finalize()
    print(f"[export-stream] sharded write: {time.time()-t_write:.1f}s",
          flush=True)

    # Scan source safetensors for 2D `.weight` keys not covered by the
    # recipe — these are visual encoder / unmapped Linears that vLLM
    # instantiates during model-construction time. Without an explicit
    # ignore entry, compressed-tensors' `find_matched_target` raises
    # `ValueError: Unable to find matching target for visual.merger.*`.
    src_dir = Path(args.model)

    def _source_shape_iter():
        if not src_dir.exists():
            return
        from safetensors import safe_open
        import os as _os
        for f in sorted(_os.listdir(src_dir)):
            if not f.endswith(".safetensors"):
                continue
            with safe_open(str(src_dir / f), framework="pt") as sf:
                for k in sf.keys():
                    try:
                        shape = list(sf.get_slice(k).get_shape())
                    except Exception:
                        shape = None
                    yield k, shape

    extra_ignore = compute_extra_ignore(_source_shape_iter(), assignment,
                                        prune_manifest=prune_manifest)
    print(f"[export-stream] extra ignore (unmapped Linears): "
          f"{len(extra_ignore)}", flush=True)

    write_config_with_quantization(
        args.model, out_dir, assignment, bf16_passthrough,
        extra_ignore=extra_ignore,
        prune_manifest=prune_manifest)
    _copy_tokenizer(args.model, out_dir)

    prune_summary: dict | None = None
    if prune_manifest:
        prune_summary = {
            "n_layers_pruned": len(prune_manifest),
            "n_experts_orig_total": sum(
                int(e["num_experts_orig"]) for e in prune_manifest.values()
            ),
            "n_experts_kept_total": sum(
                int(e["num_experts_kept"]) for e in prune_manifest.values()
            ),
            "manifest_file": "prune_manifest.json",
        }
        # Also persist the manifest into the output dir for traceability
        # (the validator + any downstream re-export tooling can read it).
        with open(out_dir / "prune_manifest.json", "w") as f:
            json.dump(prune_manifest, f, indent=2, sort_keys=True)

    with open(out_dir / "mixed_native_manifest.json", "w") as f:
        json.dump({
            "source_model": args.model,
            "source_recipe": args.layer_config,
            "format_histogram": {f"{k[0]}/{k[1]}": v for k, v in hist.items()},
            "n_assignment_entries": len(assignment),
            "halo": halo_meta,
            "runtime_coercions": [
                {"name": name, "shape": shape, "from": "MXFP8", "to": "BF16"}
                for name, shape in runtime_coerced
            ],
            "bf16_audit": _bf16_upgrade_audit(
                args.model,
                assignment,
                bf16_passthrough,
                runtime_coerced,
                profile,
            ),
            "ignore": sorted(bf16_passthrough),
            "prune": prune_summary,
        }, f, indent=2)

    # v25: clear the per-layer cache on successful export. --keep-export-cache
    # leaves it intact (debugging / comparison). On a failed run the cache
    # stays anyway since this code wouldn't be reached.
    if (args.export_cache_dir
            and not args.keep_export_cache
            and Path(args.export_cache_dir).exists()):
        import shutil
        try:
            shutil.rmtree(args.export_cache_dir)
            print(f"[export-stream] removed export cache "
                  f"{args.export_cache_dir}", flush=True)
        except Exception as e:
            print(f"[export-stream] WARN cache cleanup failed: {e!r}",
                  flush=True)

    print(f"[export-stream] done. Serve with:\n"
          f"  vllm serve {out_dir.resolve()} --quantization compressed-tensors",
          flush=True)


# ---------------------------------------------------------------------------
# Sharded safetensors writer (mirrors HF transformers' shard layout so
# the index file is the same one transformers + vLLM expect).
# ---------------------------------------------------------------------------
def _clone_shared_storage_for_safetensors(
    tensors: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Return a save-ready dict without same-file shared storage ties."""
    out = dict(tensors)
    seen_storage: dict[int, str] = {}
    for k, t in list(out.items()):
        try:
            sid = t.untyped_storage().data_ptr()
        except Exception:
            continue
        if sid in seen_storage:
            # This tensor shares storage with an earlier one. Deep-copy
            # so safetensors treats them independently.
            out[k] = t.detach().clone().contiguous()
        else:
            seen_storage[sid] = k
    return out


class IncrementalSafetensorsWriter:
    """Write HF-style safetensor shards while batches are produced.

    The legacy writer receives the entire tensor dict and therefore needs
    enough host RAM for the full compressed checkpoint. Large MoE exports
    can exceed that before the final write phase. This writer keeps only
    one output shard resident, writes temporary shard files as soon as
    they reach the byte budget, then renames them to the final
    `model-00001-of-000NN.safetensors` layout and writes the index once
    the final shard count is known.
    """

    def __init__(self, out_dir: Path, shard_bytes: int):
        self.out_dir = out_dir
        self.shard_bytes = int(shard_bytes)
        self.current: dict[str, torch.Tensor] = {}
        self.current_size = 0
        self.total_size = 0
        self.tmp_shards: list[tuple[Path, list[str]]] = []
        self.weight_map: dict[str, str] = {}
        self.seen_keys: set[str] = set()
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _tensor_size(t: torch.Tensor) -> int:
        return int(t.numel() * t.element_size())

    def add_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        if not tensors:
            return
        for key in sorted(tensors):
            if key in self.seen_keys:
                raise RuntimeError(
                    f"duplicate tensor key emitted during export: {key}"
                )
            tensor = tensors[key].detach().cpu()
            size = self._tensor_size(tensor)
            if (self.current
                    and self.current_size + size > self.shard_bytes):
                self._flush_current()
            self.current[key] = tensor
            self.current_size += size
            self.total_size += size
            self.seen_keys.add(key)
            # A single tensor can exceed the target shard size. Flush it
            # immediately so the next shard starts cleanly.
            if self.current_size >= self.shard_bytes:
                self._flush_current()

    def _flush_current(self) -> None:
        if not self.current:
            return
        idx = len(self.tmp_shards) + 1
        tmp_path = self.out_dir / f".model-{idx:05d}.safetensors.tmp"
        save_file(
            {k: v.contiguous() for k, v in
             _clone_shared_storage_for_safetensors(self.current).items()},
            str(tmp_path),
            metadata={"format": "pt"},
        )
        self.tmp_shards.append((tmp_path, list(self.current.keys())))
        print(
            f"[export-stream] wrote temp shard {idx:05d} "
            f"keys={len(self.current)} bytes={self.current_size}",
            flush=True,
        )
        self.current = {}
        self.current_size = 0
        gc.collect()

    def finalize(self) -> None:
        self._flush_current()
        if not self.tmp_shards:
            raise RuntimeError("no tensors were written")

        if len(self.tmp_shards) == 1:
            tmp_path, keys = self.tmp_shards[0]
            final_name = "model.safetensors"
            os.replace(tmp_path, self.out_dir / final_name)
            for key in keys:
                self.weight_map[key] = final_name
            print("[export-stream] finalized single safetensors shard",
                  flush=True)
            return

        n = len(self.tmp_shards)
        for i, (tmp_path, keys) in enumerate(self.tmp_shards, start=1):
            final_name = f"model-{i:05d}-of-{n:05d}.safetensors"
            os.replace(tmp_path, self.out_dir / final_name)
            for key in keys:
                self.weight_map[key] = final_name

        with open(self.out_dir / "model.safetensors.index.json", "w") as f:
            json.dump({
                "metadata": {"total_size": self.total_size},
                "weight_map": self.weight_map,
            }, f, indent=2)
        print(f"[export-stream] finalized {n} safetensors shards",
              flush=True)


def write_sharded_safetensors(
    tensors: dict[str, torch.Tensor],
    out_dir: Path,
    shard_bytes: int,
) -> None:
    # Detach + clone any tensors that share underlying storage so
    # safetensors' dedup check doesn't raise. This covers tied
    # embeddings (Gemma 4: `lm_head.weight` ≡ `embed_tokens.weight`)
    # and any other view-ties produced by HF's
    # `_tied_weights_keys`. Cost: one extra copy of the embed matrix;
    # correctness: identical bytes on disk, no runtime semantic change.
    tensors = _clone_shared_storage_for_safetensors(tensors)

    keys = sorted(tensors.keys())
    sizes = {k: tensors[k].numel() * tensors[k].element_size() for k in keys}
    total = sum(sizes.values())
    n_shards = max(1, math.ceil(total / shard_bytes))
    target = math.ceil(total / n_shards)

    shards: list[list[str]] = [[]]
    cur = 0
    for k in keys:
        if cur + sizes[k] > target and shards[-1]:
            shards.append([])
            cur = 0
        shards[-1].append(k)
        cur += sizes[k]

    if len(shards) == 1:
        path = out_dir / "model.safetensors"
        save_file(
            {k: tensors[k].contiguous() for k in shards[0]},
            str(path),
            metadata={"format": "pt"},
        )
        return

    weight_map: dict[str, str] = {}
    n = len(shards)
    for i, shard_keys in enumerate(shards):
        shard_name = f"model-{i+1:05d}-of-{n:05d}.safetensors"
        save_file(
            {k: tensors[k].contiguous() for k in shard_keys},
            str(out_dir / shard_name),
            metadata={"format": "pt"},
        )
        for k in shard_keys:
            weight_map[k] = shard_name

    with open(out_dir / "model.safetensors.index.json", "w") as f:
        json.dump({
            "metadata": {"total_size": total},
            "weight_map": weight_map,
        }, f, indent=2)


def write_config_with_quantization(
    src_model: str, out_dir: Path,
    assignment: dict[str, str],
    bf16_passthrough: set[str],
    extra_ignore: Iterable[str] = (),
    prune_manifest: dict[str, dict] | None = None,
) -> None:
    if prune_manifest:
        raise_expert_prune_disabled("write config prune manifest")
    from .model_profiles import detect_profile
    profile = detect_profile(src_model)
    src_cfg_path = Path(src_model) / "config.json"
    cfg = json.load(open(src_cfg_path))
    qc = build_quantization_config(assignment, bf16_passthrough,
                                   extra_ignore, profile=profile)
    if qc:
        cfg["quantization_config"] = qc

    # Prune: shrink MoE expert counts in the config so vLLM / HF
    # instantiate a ModuleList of the right size. We update every
    # common HF field name that exists in the source config, so the
    # loader finds the expected field regardless of arch convention.
    # All manifest entries must agree on num_experts_kept (same arch)
    # — mixing kept counts across layers isn't supported by the
    # shared-config convention.
    if prune_manifest:
        kept_counts = {int(e["num_experts_kept"]) for e in prune_manifest.values()}
        if len(kept_counts) != 1:
            raise RuntimeError(
                f"[export-stream] prune: manifest has inconsistent "
                f"num_experts_kept across layers ({sorted(kept_counts)}). "
                f"HF config carries a single scalar field — mixed "
                f"per-layer counts need a schema change."
            )
        new_k = next(iter(kept_counts))
        patched: list[tuple[str, int, int]] = []

        def _patch_scalar(d: dict) -> None:
            for field in _MOE_EXPERT_COUNT_FIELDS:
                if field in d and isinstance(d[field], int):
                    old = int(d[field])
                    if old != new_k:
                        d[field] = new_k
                        patched.append((field, old, new_k))

        _patch_scalar(cfg)
        # Some multimodal configs nest the text config (e.g. Qwen3.5/3.6
        # ConditionalGeneration). Patch there too if present.
        if isinstance(cfg.get("text_config"), dict):
            _patch_scalar(cfg["text_config"])
        for field, old, new in patched:
            print(f"[export-stream] config: {field} {old} → {new}", flush=True)

    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)


def _materialize_mtp_tensors(src_model: str,
                             assignment: dict[str, str],
                             *,
                             bf16_passthrough: set[str],
                             hist: dict,
                             device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    """Quantize MTP weights per the allocator recipe.

    Transformers v5 does not instantiate MTP modules when loading
    Qwen3.5/3.6 MoE checkpoints (see `_keys_to_ignore_on_load_unexpected`),
    so the streaming decoder-layer sweep never sees any `mtp.*` entry in
    `assignment`. We build a standalone MTP module, load the source
    `mtp.*` weights into it, wrap it in a parent module named `mtp` (so
    qualified names come out as `mtp.fc`, `mtp.layers.0.self_attn.q_proj`,
    ...), and run the in-memory materialize helper.

    Output tensor names match the checkpoint convention (`mtp.fc.*`,
    `mtp.layers.0.<rest>`). vLLM's `qwen3_5_mtp.load_weights` remaps
    `mtp.→model.` at load time.
    """
    from .mtp_module import MtpModule, _load_into_mtp, _load_mtp_state_dict
    from transformers import AutoConfig

    # Build an MTP wrapper with source weights.
    cfg = AutoConfig.from_pretrained(src_model, trust_remote_code=True)
    text_config = getattr(cfg, "text_config", cfg)
    inner = MtpModule(text_config)
    wrapper = nn.Module()
    wrapper.add_module("mtp", inner)
    wrapper.to(dtype=torch.bfloat16)
    raw = _load_mtp_state_dict(src_model)
    _load_into_mtp(inner, raw)
    # Move the whole MTP module to the export device so
    # _materialize_tensors_inmemory's per-linear quant runs on GPU when
    # EXPORT_DEVICE=cuda. Previously defaulted to CPU, costing ~10× on
    # MTP quant. The input weights (raw) are CPU, so we move after load.
    wrapper.to(device=device)
    wrapper.eval()
    for p in wrapper.parameters():
        p.requires_grad_(False)

    # Filter assignment to just `mtp.*` entries.
    mtp_assignment = {k: v for k, v in assignment.items() if k.startswith("mtp.")}
    if not mtp_assignment:
        return {}

    out, sub_hist = _materialize_tensors_inmemory(
        wrapper, mtp_assignment, bf16_passthrough=bf16_passthrough,
    )
    # Merge MTP histogram into caller's.
    for k, v in sub_hist.items():
        hist[("mtp_" + k[0], k[1])] = hist.get(("mtp_" + k[0], k[1]), 0) + v
    return out


def _load_source_passthrough(src_model: str,
                             prefix_filters: tuple[str, ...]
                             ) -> dict[str, torch.Tensor]:
    """Pull tensors from the source safetensors whose key begins with
    any of `prefix_filters`. Returns the loaded tensors so they can be
    written back verbatim into the export. Used for visual encoder +
    MTP head weights that the recipe doesn't touch but vLLM expects to
    find at load time.
    """
    import os
    from safetensors.torch import safe_open
    src_dir = Path(src_model)
    out: dict[str, torch.Tensor] = {}
    for f in sorted(os.listdir(src_dir)):
        if not f.endswith(".safetensors"):
            continue
        with safe_open(str(src_dir / f), framework="pt") as sf:
            for k in sf.keys():
                if any(k.startswith(p) for p in prefix_filters):
                    out[k] = sf.get_tensor(k)
    return out


_VISUAL_KEY_RE = re.compile(r"^(?:model\.)?visual\.")


def _apply_visual_recipe_quant(
    src_extra: dict[str, torch.Tensor],
    assignment: dict[str, str],
    *,
    device: torch.device = torch.device("cpu"),
) -> dict[str, torch.Tensor]:
    """Rewrite visual-encoder `.weight` entries in `src_extra` under the
    recipe's per-Linear format assignment.

    The allocator's `--visual-format` flag stamps every visual Linear
    with a uniform format (`BF16` | `NVFP4` | `MXFP8`). For BF16 we do
    nothing — the passthrough tensor is already in the right dtype
    (typically bf16 in the source). For NVFP4 / MXFP8 we route the
    rank-2 weight through `_quantize_2d` and replace the single
    `<name>.weight` key with the compressed-tensors tensor set
    (`<name>.weight_packed`, `<name>.weight_scale`,
    `<name>.weight_global_scale`, `<name>.input_global_scale` for NVFP4;
    `<name>.weight`, `<name>.weight_scale` for MXFP8).

    Non-Linear tensors (norms, conv1d, biases, buffers) and visual
    keys WITHOUT a recipe entry are passed through unchanged —
    consistent with the Phase 1 uniform-override contract: only
    Linears discovered by `discover_visual_linears_from_source` end up
    with a recipe entry, and that helper rejects anything that isn't
    rank-2.

    `device` is the compute device for quant arithmetic; outputs are
    moved to CPU before storage so they're ready for the sharded
    safetensors writer.
    """
    out: dict[str, torch.Tensor] = {}
    touched = 0
    for key, tensor in src_extra.items():
        if not key.endswith(".weight"):
            out[key] = tensor
            continue
        if not _VISUAL_KEY_RE.match(key):
            out[key] = tensor
            continue
        base = key[:-len(".weight")]
        fmt = assignment.get(base)
        if fmt is not None:
            fmt = _canonical_export_format(fmt)
        if fmt is None or fmt == "BF16":
            out[key] = tensor
            continue
        if tensor.ndim != 2:
            # Non-2D visual weights aren't Linear modules — skip them.
            out[key] = tensor
            continue
        weight = tensor.to(device=device, dtype=torch.float32)
        try:
            compressed = _quantize_2d(
                weight, fmt,
                nvfp4_global_real_override=None,
                linear_name=base,
            )
        except Exception as e:
            # Fail-safe: fall back to passthrough on any arithmetic
            # error. Better to land a BF16 visual Linear than crash
            # the whole export — the rest of the body/MTP are already
            # materialized.
            print(f"[export-stream] WARN visual quant failed for {base} "
                  f"({fmt}): {e}; falling back to BF16 passthrough",
                  flush=True)
            out[key] = tensor
            continue
        for suffix, t in compressed.items():
            out[f"{base}.{suffix}"] = t.cpu()
        touched += 1
    if touched:
        print(f"[export-stream] quantized {touched} visual Linear(s) "
              f"from recipe", flush=True)
    return out


def _copy_tokenizer(src_model: str, out_dir: Path) -> None:
    src = Path(src_model)
    for name in (
        "tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
        "special_tokens_map.json", "merges.txt", "vocab.json",
        "added_tokens.json", "generation_config.json", "configuration.json",
        # Multimodal preprocessor configs — vLLM's loader for
        # qwen3_vl_moe constructs the multimodal processor even for
        # text-only requests, so the preprocessor files must travel
        # with the checkpoint.
        "preprocessor_config.json", "video_preprocessor_config.json",
        "processor_config.json",
    ):
        p = src / name
        if p.exists():
            shutil.copy2(p, out_dir / name)
    # Custom architecture modules (trust_remote_code). MiniMax-M2 ships
    # `configuration_minimax_m2.py` + `modeling_minimax_m2.py`;
    # DeepSeek-V3 and similar use the same pattern. vLLM's config loader
    # re-reads these via `get_class_from_dynamic_module` when the
    # exported config's `auto_map` still references them, so they must
    # travel with the checkpoint. Copy every `.py` at the source root
    # (there's only ever a handful — the custom modules and occasionally
    # a `modular_*.py` generator; the autogen header warns not to ship
    # both but copying is harmless).
    for py in src.glob("*.py"):
        shutil.copy2(py, out_dir / py.name)


def _source_has_prefixed_weights(src_model: str, prefix: str) -> bool:
    """Return True when the source safetensors index contains any key
    beginning with `prefix`.

    Export-time validation should use the index rather than a loaded HF
    model because transformers intentionally drops `mtp.*` on load for
    Qwen3.5/3.6, which would otherwise make missing recipe coverage look
    benign.
    """
    idx_path = Path(src_model) / "model.safetensors.index.json"
    if not idx_path.exists():
        return False
    with open(idx_path) as f:
        weight_map = json.load(f).get("weight_map", {})
    return any(k.startswith(prefix) for k in weight_map)


def validate_mtp_assignment_coverage(src_model: str,
                                     assignment: dict[str, str],
                                     profile) -> None:
    """Fail fast when an architecture with MTP source weights is being
    exported without any allocator coverage for `mtp.*`.

    Passing raw MTP weights through silently produces a checkpoint that
    looks complete but violates PrismaQuant's intended contract: MTP must
    participate in the same probe/cost/allocation loop as the body. This
    exact state was observed on Qwen3.5-122B where the body artifacts on
    disk were generated without merged MTP probe/cost results.
    """
    if not profile.has_mtp():
        return
    if not _source_has_prefixed_weights(src_model, "mtp."):
        return
    if any(k.startswith("mtp.") for k in assignment):
        return
    raise RuntimeError(
        "source checkpoint contains mtp.* weights but the allocator recipe "
        "contains no mtp.* entries. Re-run the incremental probe + cost "
        "with --include-mtp (the default) so mtp.* tensors are measured, "
        "then rerun allocator/export."
    )


if __name__ == "__main__":
    main()
