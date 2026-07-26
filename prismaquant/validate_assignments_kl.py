"""Measure real last-token KL for one or more assignment JSON files."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

import torch

from prismaquant import format_registry as fr
from prismaquant.build_rtn_cache import (
    cache_reference_log_probs,
    kl_divergence,
    stage_multimodal,
)
from prismaquant.calibration_data import (
    _dtype_from_name,
    load_wikitext_calibration_windowed,
)
from prismaquant.gpu_guard import require_cuda_hot_path
from prismaquant.layer_config import canonicalize_format
from prismaquant.model_profiles import detect_profile_with_warning
from prismaquant.kl_measurement import (
    assignment_bit_total,
    assignment_hash,
    measure_assignment_kl,
)
from prismaquant.perturbed_x_cache import (
    PerturbedActivationCache,
    build_quantizable_map,
    calibration_data_hash,
)
from prismaquant.schemas import validate_cost_payload
from prismaquant.sensitivity_probe import load_calibration
from prismaquant.source_prefetch import prefetch_safetensors_checkpoint


def _load_json(path: str | Path):
    return json.loads(Path(path).read_text())


def _load_probe_stats(path: str | Path) -> dict:
    with Path(path).open("rb") as fh:
        payload = pickle.load(fh)
    if isinstance(payload, Mapping) and isinstance(payload.get("stats"), Mapping):
        return dict(payload["stats"])
    if isinstance(payload, Mapping):
        return dict(payload)
    raise ValueError(f"probe file {path} does not contain a stats mapping")


def _load_costs(path: str | Path) -> dict:
    with Path(path).open("rb") as fh:
        payload = pickle.load(fh)
    validate_cost_payload(payload, str(path))
    return dict(payload["costs"])


def load_assignment_json(path: str | Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    payload = _load_json(path)
    if isinstance(payload, Mapping) and isinstance(payload.get("assignment"), Mapping):
        assignment = {str(k): canonicalize_format(v) for k, v in payload["assignment"].items()}
    elif isinstance(payload, Mapping):
        assignment = {str(k): canonicalize_format(v) for k, v in payload.items()}
    else:
        raise ValueError(f"unsupported assignment JSON shape: {path}")
    if base is not None:
        merged = {str(k): canonicalize_format(v) for k, v in base.items()}
        merged.update(assignment)
        return merged
    return assignment


def _parse_labeled_path(value: str) -> tuple[str, Path]:
    if "=" in value:
        label, path = value.split("=", 1)
        return label, Path(path)
    path = Path(value)
    return path.stem, path

def _profile_excludes_bpp_name(name: str, fmt: str, profile) -> bool:
    del fmt
    if profile is None:
        return False
    is_pinned = getattr(profile, "is_pinned_name", None)
    if callable(is_pinned) and bool(is_pinned(name)):
        return True
    passthrough_prefixes = getattr(profile, "source_passthrough_prefixes", None)
    if callable(passthrough_prefixes):
        for raw_prefix in passthrough_prefixes():
            prefix = str(raw_prefix)
            if not prefix:
                continue
            if name == prefix.rstrip(".") or name.startswith(prefix):
                return True
    return False


def _assignment_bpp_details(
    stats: Mapping,
    assignment: Mapping[str, str],
    specs_by_name: Mapping[str, fr.FormatSpec],
    *,
    profile=None,
) -> dict[str, float | int]:
    names = [
        name for name, fmt in assignment.items()
        if name in stats and not _profile_excludes_bpp_name(str(name), str(fmt), profile)
    ]
    total_params = sum(int(stats[name].get("n_params", 0) or 0) for name in names)
    if total_params <= 0:
        return {
            "bpp": 0.0,
            "quantizable_entries": 0,
            "excluded_entries": sum(1 for name in assignment if name in stats),
            "quantizable_params": 0,
        }
    filtered_assignment = {name: assignment[name] for name in names}
    return {
        "bpp": assignment_bit_total(stats, filtered_assignment, specs_by_name) / float(total_params),
        "quantizable_entries": len(names),
        "excluded_entries": sum(
            1 for name, fmt in assignment.items()
            if name in stats and _profile_excludes_bpp_name(str(name), str(fmt), profile)
        ),
        "quantizable_params": total_params,
    }


def _assignment_bpp(
    stats: Mapping,
    assignment: Mapping[str, str],
    specs_by_name: Mapping[str, fr.FormatSpec],
    *,
    profile=None,
) -> float:
    return float(
        _assignment_bpp_details(
            stats,
            assignment,
            specs_by_name,
            profile=profile,
        )["bpp"]
    )


def _lookup_cost_entry(costs: Mapping, name: str, fmt: str) -> Mapping | None:
    per_name = costs.get(name)
    if not isinstance(per_name, Mapping):
        return None
    candidates = [str(fmt)]
    try:
        candidates.extend(fr.aliases_for(str(fmt)))
    except Exception:
        candidates.append(fr.canonical_format_name(str(fmt)))
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).strip().upper()
        if not key or key in seen:
            continue
        seen.add(key)
        entry = per_name.get(key)
        if isinstance(entry, Mapping) and "error" not in entry:
            return entry
    return None


def _assignment_cost_summary(
    costs: Mapping,
    assignment: Mapping[str, str],
) -> dict[str, object]:
    """Summarize local cost-table MSE for an assignment.

    These are local render/probe metrics, not end-to-end KL.  BF16 entries are
    counted as zero-error because they preserve the original Linear weights.
    """
    sums = {
        "weight_mse": 0.0,
        "output_mse": 0.0,
        "fisher_output_mse": 0.0,
        "rel_output_mse": 0.0,
        "predicted_dloss": 0.0,
    }
    counts = {
        "weight_mse": 0,
        "output_mse": 0,
        "fisher_output_mse": 0,
        "rel_output_mse": 0,
        "predicted_dloss": 0,
    }
    missing: list[str] = []
    unmeasured_output = 0
    format_counts: Counter[str] = Counter()
    for name, raw_fmt in assignment.items():
        fmt = fr.canonical_format_name(str(raw_fmt).strip().upper())
        format_counts[fmt] += 1
        if fmt == "BF16":
            for key in ("weight_mse", "output_mse", "rel_output_mse"):
                counts[key] += 1
            continue
        entry = _lookup_cost_entry(costs, str(name), fmt)
        if entry is None:
            missing.append(str(name))
            continue
        if entry.get("output_mse_measured") is False:
            unmeasured_output += 1
        for key in sums:
            value = entry.get(key)
            if value is None:
                continue
            try:
                value_f = float(value)
            except Exception:
                continue
            sums[key] += value_f
            counts[key] += 1
    means = {
        key: (sums[key] / counts[key] if counts[key] else None)
        for key in sums
    }
    return {
        "objective": "local_cost_table_mse",
        "weight_mse_sum": float(sums["weight_mse"]),
        "weight_mse_mean": means["weight_mse"],
        "output_mse_sum": float(sums["output_mse"]),
        "output_mse_mean": means["output_mse"],
        "fisher_output_mse_sum": float(sums["fisher_output_mse"]),
        "fisher_output_mse_mean": means["fisher_output_mse"],
        "rel_output_mse_sum": float(sums["rel_output_mse"]),
        "rel_output_mse_mean": means["rel_output_mse"],
        "predicted_dloss_sum": float(sums["predicted_dloss"]),
        "predicted_dloss_mean": means["predicted_dloss"],
        "counts": dict(counts),
        "formats": dict(format_counts),
        "missing_count": int(len(missing)),
        "missing_sample": missing[:8],
        "output_mse_unmeasured_count": int(unmeasured_output),
    }


def _device_arg(value: str) -> str:
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return value


@contextmanager
def _temporary_env(name: str, value: str):
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _git_provenance() -> dict[str, object]:
    repo = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout.strip()
    except Exception:
        commit = None
    try:
        dirty = bool(subprocess.run(
            ["git", "status", "--short"],
            cwd=repo,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout.strip())
    except Exception:
        dirty = None
    return {"commit": commit, "dirty": dirty}


def _calibration_provenance(calib_repeats: Sequence[torch.Tensor]) -> dict[str, object]:
    repeat_hashes = [calibration_data_hash(ids) for ids in calib_repeats]
    if not repeat_hashes:
        combined = None
    elif len(repeat_hashes) == 1:
        combined = repeat_hashes[0]
    else:
        combined = hashlib.sha256(
            "\n".join(repeat_hashes).encode("utf-8")
        ).hexdigest()
    return {
        "calib_hash": combined,
        "calib_repeat_hashes": repeat_hashes,
    }


def _strict_production_cache_enabled() -> bool:
    return os.environ.get(
        "PRISMAQUANT_STRICT_PRODUCTION_CACHE", "1"
    ) not in ("", "0", "false", "False")


def _expert_lazy_fill_enabled() -> bool:
    """M4: lazily render a frontier point's packed experts (e.g. FP8) into the
    shared cache just before scoring it. The format-menu build renders NVFP4
    experts eagerly; non-eager expert formats are gap-filled per-assignment so
    the validated frontier can SELECT expert format by real KL without an eager
    all-experts FP8 render. Off => the strict gate hard-fails on expert misses
    (legacy behavior)."""
    return os.environ.get(
        "PRISMAQUANT_EXPERT_LAZY_FILL", "1"
    ) not in ("", "0", "false", "False")


def _production_cache_assignment_diagnostics(
    production_cache,
    assignment: Mapping[str, str],
) -> dict[str, object] | None:
    if production_cache is None:
        return None
    if hasattr(production_cache, "assignment_keys"):
        # M4: count packed-MoE expert misses too. The default
        # include_packed_experts=False (a residency-caller convenience) silently
        # skips uncached packed-expert qnames, which made the packed-expert
        # fail-fast below a no-op — the generic materialization raise caught it
        # later with a less actionable message. Counting them here lets the
        # informative M4 hint fire before any ref-logprob caching.
        keys, missing = production_cache.assignment_keys(
            assignment, include_packed_experts=True)
    else:
        keys = []
        missing = []
        for name, fmt in assignment.items():
            fmt_canon = fr.canonical_format_name(str(fmt))
            if fmt_canon == "BF16":
                continue
            tensor = production_cache.get(str(name), fmt_canon)
            if tensor is None:
                missing.append((str(name), fmt_canon))
            else:
                keys.append((str(name), fmt_canon))
    strict = _strict_production_cache_enabled()
    diagnostics: dict[str, object] = {
        "required_entries": int(len(keys) + len(missing)),
        "cache_hit_count": int(len(keys)),
        "cache_miss_count": int(len(missing)),
        "rtn_fallback_count": int(len(missing) if not strict else 0),
        "strict": bool(strict),
    }
    if missing:
        diagnostics["missing_sample"] = [
            [str(name), str(fmt)] for name, fmt in missing[:8]
        ]
    return diagnostics


def _materialize_assignment_inplace(
    model,
    assignment: Mapping[str, str],
    production_cache,
    *,
    progress: bool = False,
    log_prefix: str = "[validate-kl/inplace]",
) -> dict[str, object]:
    """Destructively copy one rendered assignment into the live model.

    This is intentionally one-way: reference logits must be cached before
    calling it, and callers should reload the model for another assignment.
    It avoids whole-assignment hook clone/restore overhead and keeps rendered
    weights flowing through ``ProductionWeightCache`` one tensor at a time.
    """
    quant_map = build_quantizable_map(model)
    copied = 0
    copied_bytes = 0
    format_counts: Counter[str] = Counter()
    missing_model: list[str] = []
    missing_cache: list[tuple[str, str]] = []
    shape_mismatch: list[dict[str, object]] = []
    seen_targets: set[tuple[int, str]] = set()
    start = time.time()
    total_non_bf16 = sum(
        1
        for fmt in assignment.values()
        if fr.canonical_format_name(str(fmt)) != "BF16"
    )
    if progress:
        print(
            f"{log_prefix} materializing {total_non_bf16} rendered weights "
            "into the live model",
            flush=True,
        )
    for name, fmt in assignment.items():
        fmt_canon = fr.canonical_format_name(str(fmt))
        if fmt_canon == "BF16":
            continue
        target = quant_map.get(str(name))
        if target is None:
            missing_model.append(str(name))
            continue
        module, attr = target
        target_key = (id(module), attr)
        if target_key in seen_targets:
            continue
        seen_targets.add(target_key)
        param = getattr(module, attr)
        if not isinstance(param, torch.nn.Parameter) or param.is_meta:
            missing_model.append(str(name))
            continue
        rendered = production_cache.get(str(name), fmt_canon)
        if rendered is None:
            missing_cache.append((str(name), fmt_canon))
            continue
        if tuple(rendered.shape) != tuple(param.shape):
            shape_mismatch.append(
                {
                    "name": str(name),
                    "format": fmt_canon,
                    "rendered_shape": list(rendered.shape),
                    "param_shape": list(param.shape),
                }
            )
            continue
        with torch.no_grad():
            rendered_device = rendered.to(
                device=param.device,
                dtype=param.dtype,
                non_blocking=True,
            )
            param.data.copy_(rendered_device)
        copied += 1
        copied_bytes += int(param.numel() * param.element_size())
        format_counts[fmt_canon] += 1
        if progress and (copied == total_non_bf16 or copied % 64 == 0):
            print(
                f"{log_prefix} materialized {copied}/{total_non_bf16} "
                f"weights ({copied_bytes / 1024**3:.2f} GiB copied)",
                flush=True,
            )
        del rendered
        if "rendered_device" in locals():
            del rendered_device
    if missing_model or missing_cache or shape_mismatch:
        raise RuntimeError(
            "in-place assignment materialization failed: "
            f"missing_model={len(missing_model)} sample={missing_model[:8]} "
            f"missing_cache={len(missing_cache)} sample={missing_cache[:8]} "
            f"shape_mismatch={len(shape_mismatch)} sample={shape_mismatch[:3]}"
        )
    elapsed = time.time() - start
    if progress:
        gib_s = (copied_bytes / 1024**3 / elapsed) if elapsed > 0 else 0.0
        print(
            f"{log_prefix} materialized {copied} weights, "
            f"{copied_bytes / 1024**3:.2f} GiB in {elapsed:.1f}s "
            f"({gib_s:.2f} GiB/s)",
            flush=True,
        )
    return {
        "copied": int(copied),
        "copied_bytes": int(copied_bytes),
        "elapsed_seconds": float(elapsed),
        "format_counts": dict(format_counts),
    }


def _activation_quant_assignment(
    assignment: Mapping[str, str],
) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, fmt in assignment.items():
        spec = fr.get_format(fmt)
        if spec.act_bits is not None and int(spec.act_bits) < 16:
            out[str(name)] = spec.name
    return out


def _load_calibration_repeats(tokenizer, args) -> list[torch.Tensor]:
    repeats = max(int(args.calib_repeats), 1)
    n_samples = int(args.n_calib_samples)
    skip = max(int(getattr(args, "calib_skip_first", 0) or 0), 0)

    def _load_jsonl(n: int) -> torch.Tensor:
        # --calib-skip-first K: drop the first K windows of the deterministic
        # loader so selection KL is measured on windows DISJOINT from the
        # probe/cost/render calibration (which consumes windows [0, K)).
        # load_calibration is prefix-stable at a fixed seed, so [K, K+n) is
        # token-disjoint from [0, K) by construction. House rule: held-out
        # split is disjoint from cost generation (review criticals C3/C5).
        all_ids = load_calibration(
            tokenizer,
            args.dataset,
            n + skip,
            args.calib_seqlen,
            calib_seed=int(getattr(args, "calib_seed", 42) or 42),
        )
        if all_ids.size(0) < n + skip:
            raise RuntimeError(
                f"calibration source yielded {all_ids.size(0)} windows; "
                f"need {n + skip} (n={n} + skip-first={skip}). Use a larger "
                "corpus or reduce --calib-skip-first."
            )
        return all_ids[skip:]

    if repeats == 1:
        if args.dataset:
            return [_load_jsonl(n_samples)]
        return [load_wikitext_calibration_windowed(
            tokenizer,
            n_samples,
            args.calib_seqlen,
            split=args.calib_split,
            seed=args.calib_seed,
        )]
    if args.dataset:
        all_ids = _load_jsonl(n_samples * repeats)
        if all_ids.size(0) < n_samples * repeats:
            raise RuntimeError(
                f"requested {repeats} calibration repeats of {n_samples} samples, "
                f"but only loaded {all_ids.size(0)} samples"
            )
        return [
            all_ids[idx * n_samples:(idx + 1) * n_samples].contiguous()
            for idx in range(repeats)
        ]
    stride = int(args.calib_repeat_seed_stride)
    return [
        load_wikitext_calibration_windowed(
            tokenizer,
            n_samples,
            args.calib_seqlen,
            split=args.calib_split,
            seed=int(args.calib_seed) + idx * stride,
        )
        for idx in range(repeats)
    ]


def _load_expert_render_calib(tokenizer, args) -> torch.Tensor | None:
    """Calib draw for the M4 lazy packed-expert (FP8) render — the BUILD/render
    split, DISJOINT from the selection split that KL is measured on.

    With ``--calib-skip-first K`` the selection calib is windows ``[K, K+n)``
    (see ``_load_calibration_repeats``); this returns ALL K withheld render
    windows ``[0, K)`` at the validator's seqlen — token-disjoint from
    selection by construction (same-seqlen windowing; do NOT draw at a
    different seqlen or the [0,K)/[K,K+n) split stops being token-disjoint).
    Known volume caveat: the eager NVFP4 rung was rendered on the BUILD's
    calib volume, which can exceed this draw under thin-frontier configs — a
    render-volume asymmetry in the NVFP4-vs-FP8 comparison that the served
    re-validation gate, not this screen, ultimately arbitrates. Without a
    disjoint render split (skip==0) or a dataset it returns ``None`` so the
    caller can fall back to the selection calib WITH a loud in-sample warning
    (the FP8 rung is then in-sample and a reject-FP8 outcome is
    conservative-only — never promote an FP8-favorable frontier point off an
    in-sample render). House rule: held-out split disjoint from cost/render
    generation."""
    skip = max(int(getattr(args, "calib_skip_first", 0) or 0), 0)
    if skip <= 0 or not args.dataset:
        return None
    ids = load_calibration(
        tokenizer, args.dataset, skip, args.calib_seqlen,
        calib_seed=int(getattr(args, "calib_seed", 42) or 42))
    return ids[:skip].contiguous() if ids.size(0) >= 1 else None


def _persist_lazy_expert_renders(
    production_cache,
    cache_path: str,
    *,
    pristine_cache_dir: object = "__unset__",
) -> None:
    """M4: make lazily-rendered packed-expert entries durable.

    The gap-fill registers new ``(qname, fmt)`` keys only on the in-memory
    cache object; downstream consumers (production_recache, export) resolve
    keys via the PICKLED weights dict, so without a re-pickle the shards on
    disk are invisible and a selected FP8-expert frontier point would be
    unshippable — export must reuse the exact bytes real KL selected
    (principle #8). Atomic same-dir replace; never a tempdir on another
    filesystem.

    Validator-session state must NOT leak into the shared build artifact:
    ``pristine_cache_dir`` (captured before ``relocate()``) is restored for
    the dump so ``--production-cache-dir-override`` is not baked in, and any
    ``enable_lru`` bookkeeping is stripped and restored after.
    """
    if hasattr(production_cache, "compact_for_pickle"):
        production_cache.compact_for_pickle()
    saved: dict[str, object] = {}
    lru_defaults = {
        "_lru_max_bytes": 0,
        "_lru_order": None,
        "_lru_paths": None,
        "_lru_bytes": 0,
    }
    for attr, default in lru_defaults.items():
        if hasattr(production_cache, attr):
            saved[attr] = getattr(production_cache, attr)
            setattr(production_cache, attr, default)
    if pristine_cache_dir != "__unset__":
        saved["cache_dir"] = production_cache.cache_dir
        production_cache.cache_dir = pristine_cache_dir
    try:
        path = Path(cache_path)
        tmp = path.with_name(f"{path.name}.m4fill.{os.getpid()}.tmp")
        with tmp.open("wb") as fh:
            pickle.dump(production_cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
    finally:
        for attr, value in saved.items():
            setattr(production_cache, attr, value)


def _resolve_kl_activation_cache_dir(args) -> Path | None:
    """Return the probe/cost activation cache dir if it exists, else None.

    This is the ``${WORK_DIR}/act`` the probe wrote per-Linear AND per-experts-
    module input snapshots into (keyed by qname). Its presence switches the M4
    packed-expert render to the memory-bounded streaming path."""
    raw = getattr(args, "activation_cache_dir", None)
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


def _resolve_streaming_teacher(args, model_path: str) -> bool:
    """Decide whether the teacher reference is computed via the streaming
    teacher (task #38).

    ``on`` -> always; ``off`` -> never (35B-class default). ``auto`` -> stream
    only when the resident full teacher load would fail its memory preflight
    (the 295B/HY3 case: a 597 GB BF16 teacher cannot sit resident on a 121 GB
    GB10). ``auto`` never forces streaming on a model that fits resident, so it
    is safe to leave on by default in the pipeline.
    """
    choice = str(getattr(args, "streaming_teacher", "off") or "off").lower()
    if choice == "on":
        return True
    if choice == "off":
        return False
    # auto: probe whether the resident full load fits.
    try:
        from prismaquant.memory_preflight import (
            MemoryPreflightError,
            check_full_load,
        )
        check_full_load(str(model_path), stage="validate_assignments_kl_teacher")
        return False
    except MemoryPreflightError:
        print(
            "[validate-kl] streaming-teacher=auto: resident BF16 teacher load "
            "exceeds available RAM -> using the streaming teacher",
            flush=True,
        )
        return True
    except Exception:  # noqa: BLE001 — sizing failure -> conservative resident
        return False


def _streaming_teacher_offload_dir(args, work_root) -> object:
    """Return the activation-offload dir when the teacher should memmap its
    running hidden state between layers, else None.

    ``on`` -> always; ``off`` -> never; ``auto`` -> PASS THE DIR and defer to the
    module's size threshold (STREAMING_TEACHER_ACT_MEMMAP_MIN_GB).

    Pre-audit 'auto' returned None, i.e. it passed NO dir -- so the module could
    never memmap and 'auto' was identical to 'off'. The docstring claimed it
    deferred to the threshold; nothing deferred to anything. And 'on' set the
    preflight's ``activation_offloaded=True`` unconditionally, so the bound
    dropped the [N,T,H] term even when the module then decided the activation
    was under the threshold and kept it resident -- an under-estimate in exactly
    the direction that green-lights an OOM (audit pass A, finding 10g).

    Now: on/auto both pass the dir, and the preflight is handed
    ``activation_offload_dir`` so it asks the module for the REAL decision via
    ``activation_offload_engages``. The teacher forwards the WHOLE calib batch
    [N,T,H] per layer, so at 295B calib shapes this is not inert.
    """
    choice = str(getattr(args, "streaming_teacher_act_offload", "auto") or "auto").lower()
    if choice == "off":
        return None
    if choice in ("on", "auto"):
        return str(Path(work_root) / "streaming_teacher_act")
    return None


def _kl_expert_render_mode(args) -> str:
    """Which packed-expert render path KL will take, for the memory preflight.

    ``streaming`` when a probe activation cache is available (render one module
    at a time, bounded), else ``resident`` (the legacy full-model capture the
    preflight refuses on many-module MoE)."""
    return "streaming" if _resolve_kl_activation_cache_dir(args) is not None else "resident"


def _kl_streaming_expert_render(
    production_cache,
    model,
    profile,
    *,
    union_pairs: set,
    activation_cache_dir: Path,
    cache_dir,
    max_rows_per_expert: int = 2048,
    module_token_budget: int = 32768,
    render_mode: str = "batched",
    render_cache_budget_gb: float = 0.0,
) -> tuple[dict, int, list]:
    """Render the union of missing non-BF16 packed-expert tensors ONCE into the
    shared ``cache_dir`` via the STREAMING path.

    Sources each experts-module input snapshot X from the probe activation
    cache (``module_acts_override``) instead of a resident full-model forward,
    and renders ONE experts module at a time — freeing its X + GPTQ transient
    before the next.  Peak add ≈ one module's reservoir + one packed param,
    vs the resident path's whole-model forward + a reservoir for ALL modules
    (which OS-killed the 35B at expert 1/80, post-mortem 2026-07-20).  Because
    every candidate's experts share the SAME format on the 35B this renders
    the set exactly once (resume-skip no-ops any already-cached shard); every
    Pareto point then LOADs the identical shards, so KL ranks the exact bytes
    export ships (principle #8).

    ``union_pairs`` is a set of ``(recipe_key, fmt)`` across all candidates.
    Returns ``(coverage, n_modules_rendered, missing_snapshot_qnames)``.
    """
    import torch as _torch

    from prismaquant import format_registry as _fr
    from prismaquant.measure_quant_cost import ActivationIndex
    from prismaquant.production_weight_cache import (
        fill_packed_expert_cache_entries,
    )
    from prismaquant.sensitivity_probe import (
        _is_packed_experts_module,
        _packed_experts_param_names,
    )

    # Group the union by target format so a tensor requested at >1 format
    # across candidates (mixed-format frontier — the HY3 case) is rendered once
    # per distinct format, never lost to a dict last-wins collision.
    by_fmt: dict[str, dict[str, str]] = {}
    for recipe_key, fmt in union_pairs:
        by_fmt.setdefault(_fr.canonical_format_name(str(fmt)), {})[str(recipe_key)] = (
            _fr.canonical_format_name(str(fmt))
        )

    all_experts = [
        (qname, mod)
        for qname, mod in model.named_modules()
        if _is_packed_experts_module(mod, profile)
    ]
    act_index = ActivationIndex(
        Path(activation_cache_dir), [q for q, _ in all_experts]
    )

    def _module_needs(mod, qname, render_assignment) -> bool:
        for pn in _packed_experts_param_names(mod, profile):
            full = f"{qname}.{pn}" if qname else pn
            try:
                rk = profile.live_to_recipe_name(full)
            except Exception:
                rk = full
            fmt = render_assignment.get(rk)
            if fmt is None and rk != full:
                fmt = render_assignment.get(full)
            if fmt is not None and _fr.canonical_format_name(str(fmt)) != "BF16":
                return True
        return False

    # Task #38 gap #2 — bounded-DISK render cache. When a budget is set, wrap
    # the render sweep in an LRU that evicts least-recently-rendered decoder
    # layers' shards once the on-disk total exceeds the bound. This is SAFE
    # under inplace-per-candidate materialization (run-pipeline loops one
    # validate_assignments_kl process per Pareto point; each re-renders any
    # shard a prior point evicted, since fill_packed_expert_cache_entries
    # resume-renders missing shards). Under 'hooks' materialization all
    # candidates share ONE render pass, so eviction of a still-needed shard
    # would miss at load — the budget is inert there and a warning is emitted
    # by the caller.
    _lru = None
    if render_cache_budget_gb and float(render_cache_budget_gb) > 0 and cache_dir:
        from prismaquant.streaming_teacher_kl import RenderCacheDiskLRU
        _lru = RenderCacheDiskLRU(
            cache_dir, float(render_cache_budget_gb),
            log_prefix="[validate-kl/render-cache-lru]")

    def _shard_snapshot() -> set:
        if not cache_dir:
            return set()
        return set(Path(cache_dir).glob("*_mlp_experts_*"))

    coverage: dict = {}
    n_rendered = 0
    missing_snapshots: list = []
    _mod_seq = 0
    for fmt, render_assignment in by_fmt.items():
        for qname, mod in all_experts:
            if not _module_needs(mod, qname, render_assignment):
                continue
            if qname not in act_index:
                missing_snapshots.append(qname)
                continue
            X = act_index.load(qname)
            _before = _shard_snapshot() if _lru is not None else set()
            try:
                cov = fill_packed_expert_cache_entries(
                    production_cache,
                    model,
                    None,  # calib_ids unused: module_acts_override supplies X
                    render_assignment=render_assignment,
                    levers=production_cache.levers,
                    profile=profile,
                    cache_dir=cache_dir,
                    module_token_budget=module_token_budget,
                    max_rows_per_expert=max_rows_per_expert,
                    render_mode=render_mode,
                    module_acts_override={qname: X},
                    progress=True,
                )
            finally:
                del X
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
            if cov:
                coverage.update(cov)
                n_rendered += 1
            if _lru is not None:
                _new = _shard_snapshot() - _before
                if _new:
                    _lru.touch(_mod_seq, _new)
                # Protect the just-rendered module; evict older LRU layers.
                _lru.enforce(protect=[_mod_seq])
                _mod_seq += 1
    if _lru is not None:
        print(f"[validate-kl/render-cache-lru] render sweep done: "
              f"{_lru.summary()}", flush=True)
    return coverage, n_rendered, missing_snapshots


def _kl_repeat_summary(values: Sequence[float], *, ucb_z: float) -> dict[str, object]:
    vals = [float(value) for value in values]
    if not vals:
        raise ValueError("KL repeat summary received no values")
    mean = sum(vals) / len(vals)
    if len(vals) <= 1:
        std = 0.0
        stderr = 0.0
    else:
        var = sum((value - mean) ** 2 for value in vals) / (len(vals) - 1)
        std = math.sqrt(max(var, 0.0))
        stderr = std / math.sqrt(len(vals))
    return {
        "last_token_kl": float(mean),
        "kl_repeats": vals,
        "kl_repeat_count": len(vals),
        "kl_std": float(std),
        "kl_stderr": float(stderr),
        "kl_ucb": float(mean + float(ucb_z) * stderr),
        "kl_ucb_z": float(ucb_z),
    }


@torch.no_grad()
def _measure_inplace_assignment_kl(
    model,
    assignment: Mapping[str, str],
    calib_ids: torch.Tensor,
    ref_log_probs,
    *,
    work_root: Path,
    profile,
    production_cache,
    kl_scope: str,
    use_cuda_graphs: bool | None,
) -> tuple[float, dict[str, object]]:
    device = next(model.parameters()).device
    cal_hash = calibration_data_hash(calib_ids)
    calib_ids = calib_ids.to(device)
    full_sequence = kl_scope == "full_sequence"
    materialize_stats = _materialize_assignment_inplace(
        model,
        assignment,
        production_cache,
        progress=True,
    )
    hook_assignment = _activation_quant_assignment(assignment)
    hooks = PerturbedActivationCache(
        model,
        hook_assignment,
        Path(tempfile.mkdtemp(prefix="prismaquant_inplace_kl_", dir=str(work_root))),
        input_rows=0,
        cal_hash=cal_hash,
        profile=profile,
        production_weight_cache=production_cache,
        include_activation_quant=True,
        capture_inputs=False,
    )
    missing = [
        name for name in hooks.missing
        if fr.canonical_format_name(hook_assignment.get(name, "BF16")) != "BF16"
    ]
    if missing:
        raise RuntimeError(
            "assignment contains non-BF16 qnames that do not resolve on "
            f"the live model; missing={len(missing)} sample={missing[:8]}"
        )
    if hooks.skipped:
        raise RuntimeError(
            "assignment has conflicting activation-quant formats within at "
            f"least one module; sample={hooks.skipped[:3]}"
        )
    if use_cuda_graphs is None:
        # The in-place path is already one stable model graph, but CUDA graph
        # capture on 27B can exceed the GPU budget. Keep auto conservative.
        use_cuda_graphs = False
    values: list[float] = []
    graph_key = (
        id(model),
        "inplace",
        assignment_hash(assignment),
        kl_scope,
        cal_hash,
    )
    registry = None
    if use_cuda_graphs:
        from prismaquant.kl_measurement import _KL_CUDA_GRAPH_REGISTRY

        registry = _KL_CUDA_GRAPH_REGISTRY

    with _temporary_env("PRISMAQUANT_EXTERNAL_WEIGHT_MANAGEMENT", "1"):
        hooks.install()
        try:
            for i in range(calib_ids.size(0)):
                batch = calib_ids[i:i + 1]

                def _forward(batch_ids):
                    logits = model(batch_ids).logits
                    if not full_sequence:
                        logits = logits[:, -1:, :]
                    return logits.clone()

                if registry is not None:
                    logits = registry.run(
                        "assignment-kl-inplace-forward",
                        graph_key,
                        _forward,
                        batch,
                        enabled=True,
                        device=device,
                        keepalive=(hooks,),
                    )
                else:
                    logits = _forward(batch)
                teacher = ref_log_probs[i]
                if not full_sequence:
                    teacher = teacher[:, -1:, :]
                teacher = teacher.to(device, non_blocking=True)
                values.append(float(kl_divergence(logits, teacher).item()))
        finally:
            hooks.remove()
    stats = {
        "materialized": materialize_stats,
        "activation_hooks": {
            "plans": len(hooks.plans),
            "capture_inputs": False,
            "external_weight_management": True,
        },
        "cuda_graphs": bool(use_cuda_graphs),
    }
    return sum(values) / max(len(values), 1), stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate assignment JSONs with real KL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument(
        "--costs",
        default=None,
        help="Optional measure_quant_cost pickle. When supplied, each result "
        "includes assignment-level local MSE / predicted-Δloss summaries "
        "from the same cost table the allocator optimized.",
    )
    parser.add_argument("--base-assignment", required=True)
    parser.add_argument(
        "--assignment",
        action="append",
        required=True,
        help="Assignment path or label=path. Solve-result JSONs are overlaid on base.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--formats", default="NVFP4,FP8_DYNAMIC,BF16")
    parser.add_argument("--n-calib-samples", type=int, default=2)
    parser.add_argument("--calib-seqlen", type=int, default=128)
    parser.add_argument("--calib-split", default="train")
    parser.add_argument("--calib-seed", type=int, default=42)
    parser.add_argument(
        "--calib-skip-first", type=int, default=0,
        help="Drop the first K windows of the deterministic calibration "
        "loader before drawing validation windows. Pass the render "
        "calibration's NSAMPLES here to make selection KL token-disjoint "
        "from probe/cost/render calibration (review criticals C3/C5).")
    parser.add_argument(
        "--calib-repeats",
        type=int,
        default=1,
        help=(
            "Number of independent calibration chunks to measure per assignment. "
            "For --dataset, a single larger load is split into repeat chunks; "
            "for WikiText, seeds advance by --calib-repeat-seed-stride."
        ),
    )
    parser.add_argument("--calib-repeat-seed-stride", type=int, default=997)
    parser.add_argument(
        "--kl-ucb-z",
        type=float,
        default=1.0,
        help="Upper-confidence multiplier applied to KL stderr when repeats > 1.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional calibration source accepted by sensitivity_probe "
        "(HF dataset id, .jsonl, or .txt). When omitted, preserves the "
        "historical wikitext-2 windowed loader.",
    )
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--kl-scope",
        choices=("last_token", "full_sequence"),
        default="last_token",
        help="Token scope for KL. last_token is a triage SCREEN (CLAUDE.md "
        "§5); full_sequence is the gold-metric scope and is what run-pipeline "
        "passes for final frontier selection (M26). The full-sequence "
        "reference is streamed (hooks path), so 27B residency is not a blocker. "
        "This CLI default stays last_token for ad-hoc/probe-gate parity.",
    )
    parser.add_argument(
        "--kl-cuda-graphs",
        choices=("auto", "off", "on"),
        default="auto",
        help=(
            "CUDA graph mode for assignment KL replay. Use 'off' for large "
            "resident production-cache validations where graph capture would "
            "exceed the GPU memory budget."
        ),
    )
    parser.add_argument(
        "--assignment-materialization",
        choices=("auto", "hooks", "inplace"),
        default="auto",
        help=(
            "How to replay production-rendered assignments. 'auto' uses the "
            "in-place path for a single production-cache assignment and the "
            "legacy hook path otherwise."
        ),
    )
    parser.add_argument("--work-dir", default=None)
    parser.add_argument(
        "--source-prefetch",
        choices=("off", "auto", "require"),
        default="require",
        help=(
            "Prefetch local BF16 source safetensors before loading the teacher "
            "model. Default 'require' fails instead of allowing first-forward "
            "NVMe page faults on production KL validation."
        ),
    )
    parser.add_argument(
        "--source-prefetch-max-gb",
        type=float,
        default=0.0,
        help=(
            "Resident byte budget for source safetensors prefetch. 0 derives "
            "the budget from available memory minus --source-prefetch-headroom-gb."
        ),
    )
    parser.add_argument(
        "--source-prefetch-headroom-gb",
        type=float,
        default=16.0,
    )
    parser.add_argument("--source-prefetch-workers", type=int, default=2)
    parser.add_argument("--disable-frozen-weight-cache", action="store_true")
    parser.add_argument(
        "--production-weight-cache",
        default=None,
        help="Optional pickled ProductionWeightCache. When supplied, KL is "
        "measured on the same production-rendered W_tilde path used by export.",
    )
    parser.add_argument(
        "--production-cache-dir-override",
        default=None,
        help="Relocate disk-backed production cache entries to this directory.",
    )
    parser.add_argument(
        "--production-cache-lru-gb",
        type=float,
        default=4.0,
        help="Resident tensor budget for disk-backed production cache use.",
    )
    parser.add_argument(
        "--production-cache-prefetch",
        choices=("auto", "off", "require"),
        default="require",
        help="Preload assignment-required rendered weights before KL replay. "
             "'require' fails instead of allowing an NVMe-bound validation.",
    )
    parser.add_argument(
        "--production-cache-prefetch-workers",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--production-cache-file-prefetch-max-gb",
        type=float,
        default=0.0,
        help=(
            "Resident byte budget for production cache file-page prefetch in "
            "the in-place replay path. 0 derives the budget from available "
            "memory minus --production-cache-file-prefetch-headroom-gb."
        ),
    )
    parser.add_argument(
        "--production-cache-file-prefetch-headroom-gb",
        type=float,
        default=24.0,
    )
    parser.add_argument(
        "--activation-cache-dir",
        default=None,
        help=(
            "Probe/cost activation cache directory (the pipeline's "
            "${WORK_DIR}/act). When set, the M4 packed-MoE expert gap-fill "
            "renders each experts module via the memory-bounded STREAMING path "
            "— sourcing the module input snapshot X from this cache instead of "
            "a resident full-model forward — so the 35B-class render no longer "
            "OS-kills (post-mortem 2026-07-20). Required to render packed "
            "experts on many-module MoE; without it the memory preflight "
            "refuses the resident render."
        ),
    )
    parser.add_argument(
        "--expert-token-budget",
        type=int,
        default=32768,
        help=(
            "Per-module reservoir size (tokens) used to size the streaming "
            "expert render's memory preflight. Lower it to shrink peak memory "
            "if even the streaming render is refused on a very large MoE."
        ),
    )
    parser.add_argument(
        "--streaming-teacher",
        choices=("auto", "on", "off"),
        default="off",
        help=(
            "Compute the reference (teacher) last-token/full-sequence log-probs "
            "via the memory-bounded STREAMING teacher (task #38) instead of a "
            "resident BF16 forward. 'on' always streams; 'off' uses the resident "
            "teacher (35B-class default); 'auto' streams only when the resident "
            "full teacher load fails its memory preflight (295B/HY3: the 597 GB "
            "BF16 teacher cannot sit resident on a 121 GB GB10). The teacher "
            "reference is computed ONCE and cached (--streaming-teacher-cache), "
            "then reused across every Pareto candidate."
        ),
    )
    parser.add_argument(
        "--streaming-teacher-cache",
        default=None,
        help=(
            "Directory (or .safetensors path) to cache the streaming teacher "
            "reference log-probs. Keyed by (model fingerprint, calib "
            "fingerprint, kl-scope) so a resumed/repeated run reuses it. "
            "Defaults to <work-dir>/streaming_teacher when unset."
        ),
    )
    parser.add_argument(
        "--streaming-teacher-act-offload",
        choices=("auto", "on", "off"),
        default="auto",
        help=(
            "Offload the streaming teacher's cross-layer running hidden state "
            "[N,T,H] to a disk memmap between layers (mirrors PROBE_ACT_MEMMAP). "
            "'auto' offloads only when the activation exceeds "
            "STREAMING_TEACHER_ACT_MEMMAP_MIN_GB; teacher runs one window at a "
            "time so this is usually inert (small per-window activation)."
        ),
    )
    parser.add_argument(
        "--render-cache-budget-gb",
        type=float,
        default=0.0,
        help=(
            "DISK budget (GiB) for the rendered-student cache (task #38, gap "
            "#2): LRU-evict rendered decoder-layer shards once the on-disk total "
            "exceeds this bound (35B ~60-93 GB; 295B projects several hundred "
            "GB). 0 disables the bound. Independent of --production-cache-lru-gb, "
            "which bounds RAM (~12 GiB) on the unified pool."
        ),
    )
    args = parser.parse_args(argv)

    if args.disable_frozen_weight_cache:
        # NB: module-level `os` (do NOT `import os` here — a local import would
        # shadow it as a function-local for all of main(), leaving the
        # module-level references below unbound when this flag is off).
        os.environ["PRISMAQUANT_ASSIGNMENT_KL_FROZEN_WEIGHT_CACHE"] = "0"

    stats = _load_probe_stats(args.probe)
    costs = _load_costs(args.costs) if args.costs else None
    specs = [fr.get_format(part.strip()) for part in args.formats.split(",") if part.strip()]
    specs_by_name = {spec.name: spec for spec in specs}
    specs_by_name.update({fr.canonical_format_name(spec.name): spec for spec in specs})

    base_assignment = load_assignment_json(args.base_assignment)
    labeled_paths = [_parse_labeled_path(value) for value in args.assignment]
    assignments = [
        (label, load_assignment_json(path, base=base_assignment), str(path))
        for label, path in labeled_paths
    ]
    # The replay teacher is text-staged (stage_text_only_under_work_root):
    # visual-encoder modules do not exist in it and cannot affect measured
    # KL.  Uniform-stamped visual entries (--visual-format) also have no
    # production-cache renders under text-only calibration, so they must
    # not gate cache prefetch (post-mortem 2026-06-12: 110 uniform NVFP4
    # visual entries aborted KL validation at prefetch_assignment).
    from prismaquant.production_weight_cache import is_visual_qname

    filtered_assignments = []
    for label, assignment, path in assignments:
        kept = {q: f for q, f in assignment.items() if not is_visual_qname(q)}
        dropped = len(assignment) - len(kept)
        if dropped:
            print(
                f"[validate-kl] {label}: dropped {dropped} visual-encoder "
                "entries (inert in text-only replay; export handles them "
                "via direct packing)",
                flush=True,
            )
        filtered_assignments.append((label, kept, path))
    assignments = filtered_assignments

    device_str = _device_arg(args.device)
    device = require_cuda_hot_path("validate_assignments_kl", device_str)
    device_str = str(device)
    if args.device_map not in (None, "cuda"):
        raise RuntimeError(
            "validate_assignments_kl requires a CUDA-resident model. CPU/offload "
            f"device_map={args.device_map!r} is not allowed."
        )
    dtype = _dtype_from_name(args.dtype)
    staged, cleanup = stage_multimodal(args.model)
    if args.work_dir:
        work_root = Path(args.work_dir)
    else:
        # Never default to /tmp: it is cleared under OOM on this host
        # (2026-04-23 wiped artifacts mid-run) and this stage keeps live
        # cache/manifest state for multi-hour frontier measurements.
        # mkdtemp honors TMPDIR when set; otherwise fall back to a dir
        # next to the first assignment artifact.
        fallback = os.environ.get("TMPDIR") or str(
            Path(args.assignment[0].split("=", 1)[-1]).resolve().parent
        )
        work_root = Path(tempfile.mkdtemp(
            prefix="prismaquant_validate_kl_", dir=fallback))
    if str(work_root.resolve()).startswith("/tmp"):
        raise RuntimeError(
            f"validate_assignments_kl work root {work_root} is under /tmp, "
            "which is cleared on OOM on this host. Pass --work-dir or set "
            "TMPDIR to a durable path."
        )
    work_root.mkdir(parents=True, exist_ok=True)
    remove_work_root = args.work_dir is None
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer_kwargs = {
            "trust_remote_code": True,
            "local_files_only": bool(args.local_files_only or Path(staged).exists()),
        }
        load_kwargs = {
            "dtype": dtype,
            "trust_remote_code": True,
            "local_files_only": bool(args.local_files_only or Path(staged).exists()),
        }
        if args.device_map:
            load_kwargs["device_map"] = args.device_map
        elif device.type == "cuda":
            load_kwargs["device_map"] = device_str
        tokenizer = AutoTokenizer.from_pretrained(staged, **tokenizer_kwargs)
        calib_repeats = _load_calibration_repeats(tokenizer, args)
        # Source prefetch and the teacher materialization below are BOTH
        # resident at peak — refuse (or degrade auto->off) in seconds
        # rather than exhaust RAM+swap mid-load (post-mortem 2026-06-12).
        from prismaquant.memory_preflight import (
            MemoryPreflightError,
            check_kl_validation_load,
        )

        # The packed-expert render peak is part of THIS stage's footprint — the
        # preflight must size it too (the original teacher-only estimate
        # green-lit the 35B at ~83 GiB while the resident expert render's
        # reservoirs pushed past the 100 GiB container cap, a silent OS kill;
        # post-mortem 2026-07-20).  `resident` on a many-module MoE is refused
        # outright, naming --activation-cache-dir (the streaming remediation).
        _kl_expert_mode = _kl_expert_render_mode(args)
        _kl_expert_budget = int(getattr(args, "expert_token_budget", 32768) or 32768)

        # Resolve the streaming-teacher decision HERE, not 120 lines further
        # down (audit pass A, finding 10f). It was previously resolved AFTER
        # both this preflight and the resident `from_pretrained` below, so on a
        # 295B run the operator hit a preflight error that blamed "prefetch +
        # teacher load" -- for a teacher that was about to be STREAMED and was
        # never the blocker. The blocker is the resident STUDENT, and the
        # remediation is a different script entirely.
        _use_streaming_teacher = _resolve_streaming_teacher(args, staged)

        def _kl_preflight(prefetch: str) -> None:
            try:
                check_kl_validation_load(
                    args.model, source_prefetch=prefetch,
                    expert_render_mode=_kl_expert_mode,
                    module_token_budget=_kl_expert_budget,
                )
            except MemoryPreflightError as exc:
                if not _use_streaming_teacher:
                    raise
                raise MemoryPreflightError(
                    "validate_assignments_kl: the TEACHER is being streamed "
                    "(--streaming-teacher resolved on), so the residency this "
                    "preflight refuses is the STUDENT's: this stage still calls "
                    "AutoModelForCausalLM.from_pretrained on the full BF16 base "
                    "and then renders candidate weights into it in place. That "
                    "does not fit at 295B/HY3 scale (a 597.6 GB base on a "
                    "121 GiB GB10) and no teacher option changes it.\n"
                    "  -> For 295B use the RENDER-IN-THE-LOOP streaming student: "
                    "24-vLLM/work/hy3-295b/60_streaming_kl_probe.py, which "
                    "reuses this module's streaming teacher and streams the "
                    "student through the same StreamingContext.\n"
                    "  -> This path remains correct at 35B-class scale, where "
                    "the base does fit resident.\n"
                    f"  original preflight: {exc}"
                ) from exc

        try:
            _kl_preflight(args.source_prefetch)
        except MemoryPreflightError:
            if args.source_prefetch != "auto" or _use_streaming_teacher:
                raise
            print(
                "[validate-kl] memory preflight: prefetch + teacher load "
                "exceed available RAM; degrading --source-prefetch to off",
                flush=True,
            )
            args.source_prefetch = "off"
            _kl_preflight("off")
        calib_provenance = _calibration_provenance(calib_repeats)
        source_prefetch_stats = prefetch_safetensors_checkpoint(
            staged,
            mode=args.source_prefetch,
            max_resident_bytes=(
                int(float(args.source_prefetch_max_gb) * 1024**3)
                if float(args.source_prefetch_max_gb) > 0
                else None
            ),
            headroom_gb=float(args.source_prefetch_headroom_gb),
            workers=int(args.source_prefetch_workers),
            progress=True,
            log_prefix="[validate-kl/source]",
        )
        # THE RESIDENT STUDENT (audit pass A, finding 10f). Streaming the
        # teacher removed the teacher's residency; this load is the STUDENT's
        # and is still full-model. When it fails on a streamed-teacher run, say
        # what the actual route is instead of surfacing a bare HF OOM 40 frames
        # deep -- that ambiguity is what made #38 sec.7 read as "solved".
        def _resident_student_failure(exc):
            return RuntimeError(
                "validate_assignments_kl: could not materialize the RESIDENT "
                "student model. The streaming teacher (#38) removed the "
                "TEACHER's residency only -- this stage still loads the whole "
                "BF16 base as the student and renders candidate weights into "
                "it in place, which is impossible at 295B/HY3 scale.\n"
                "  -> Use 24-vLLM/work/hy3-295b/60_streaming_kl_probe.py: it "
                "streams BOTH sides (the validated streaming teacher plus a "
                "per-layer render hook on the same StreamingContext) and is the "
                "295B measured-KL route.\n"
                "  -> On 35B-class models this resident path is correct; a "
                "failure there is a real OOM to investigate.\n"
                f"  underlying error: {type(exc).__name__}: {exc}"
            )

        try:
            model = AutoModelForCausalLM.from_pretrained(staged, **load_kwargs)
        except ValueError as exc:
            if (
                "requires `accelerate`" not in str(exc)
                and "requires accelerate" not in str(exc)
            ):
                raise
            load_kwargs.pop("device_map", None)
            try:
                model = AutoModelForCausalLM.from_pretrained(staged, **load_kwargs)
            except (MemoryError, OSError, RuntimeError) as exc2:
                if _use_streaming_teacher:
                    raise _resident_student_failure(exc2) from exc2
                raise
            if device.type == "cuda":
                model.to(device)
        except (MemoryError, OSError, RuntimeError) as exc:
            if _use_streaming_teacher:
                raise _resident_student_failure(exc) from exc
            raise
        if not args.device_map and device.type != "cuda":
            model.to(device)
        model.eval()
        model_device = next(model.parameters()).device
        production_cache = None
        pristine_cache_dir: object = "__unset__"
        if args.production_weight_cache:
            import pickle

            with Path(args.production_weight_cache).open("rb") as fh:
                production_cache = pickle.load(fh)
            if args.production_cache_dir_override:
                # Remember the as-pickled cache_dir: if the M4 lazy gap-fill
                # re-pickles this cache, the session's dir override must not
                # be baked into the shared build artifact.
                pristine_cache_dir = getattr(production_cache, "cache_dir", None)
                production_cache.relocate(args.production_cache_dir_override)
            if (
                args.production_cache_lru_gb
                and float(args.production_cache_lru_gb) > 0
                and hasattr(production_cache, "enable_lru")
            ):
                production_cache.enable_lru(
                    int(float(args.production_cache_lru_gb) * 1024**3)
                )
        materialization_mode = args.assignment_materialization
        if materialization_mode == "auto":
            if production_cache is not None and len(assignments) == 1:
                materialization_mode = "inplace"
            else:
                materialization_mode = "hooks"
        if (
            float(getattr(args, "render_cache_budget_gb", 0.0) or 0.0) > 0
            and materialization_mode == "hooks"
            and len(assignments) > 1
        ):
            print(
                "[validate-kl] WARNING: --render-cache-budget-gb is set but "
                "materialization=hooks renders all candidates in ONE shared "
                "pass; evicting a still-needed shard would miss at load, so the "
                "disk-LRU eviction is INERT here. Use --assignment-"
                "materialization inplace (one process per Pareto point, the "
                "295B-fit path) for the render-cache bound to take effect.",
                flush=True,
            )
        if materialization_mode == "inplace":
            if production_cache is None:
                raise RuntimeError(
                    "--assignment-materialization=inplace requires "
                    "--production-weight-cache"
                )
            if len(assignments) != 1:
                raise RuntimeError(
                    "--assignment-materialization=inplace is destructive and "
                    "supports exactly one assignment per model load; run "
                    "multiple assignments as separate validator invocations."
                )
            if float(args.production_cache_lru_gb) <= 0:
                raise RuntimeError(
                    "in-place production-cache validation requires a bounded "
                    "--production-cache-lru-gb budget"
                )

        profile = detect_profile_with_warning(
            args.model,
            entrypoint="validate-kl",
        )
        # Teacher reference log-probs. The resident path forwards the fully
        # loaded BF16 model; the STREAMING path (task #38) never materializes
        # the whole model — it streams decoder layers from disk one at a time,
        # bounded by ~one layer's weights + the calib activation — so a 597 GB
        # HY3 teacher that cannot sit resident on a 121 GB GB10 is computable.
        # Either way the reference is computed ONCE and reused across every
        # Pareto candidate below (the teacher never re-runs per candidate).
        # (already resolved before the memory preflight above -- finding 10f)
        if _use_streaming_teacher:
            from prismaquant.streaming_teacher_kl import (
                check_streaming_teacher_load,
                compute_streaming_teacher_ref_log_probs,
            )
            _st_cache = args.streaming_teacher_cache or str(
                work_root / "streaming_teacher")
            _st_offload = _streaming_teacher_offload_dir(args, work_root)
            _n_win = int(calib_repeats[0].size(0)) if calib_repeats else 0
            _seqlen = int(calib_repeats[0].size(1)) if calib_repeats else 0
            # Hand the DIR to the preflight so it resolves the module's real
            # offload decision instead of assuming one (finding 10g), and tell
            # it the kl_scope so the host-side [N,T,V] fp32 reference aggregate
            # is in the budget (finding 10a).
            check_streaming_teacher_load(
                args.model,
                n_windows=_n_win,
                seqlen=_seqlen,
                dtype_bytes=(4 if dtype == torch.float32 else 2),
                activation_offload_dir=_st_offload,
                kl_scope=args.kl_scope,
            )
            print(
                f"[validate-kl] streaming teacher: computing reference "
                f"({_n_win}x{_seqlen}, scope={args.kl_scope}) via layer-streamed "
                f"forward; cache={_st_cache}",
                flush=True,
            )
            ref_log_prob_repeats = compute_streaming_teacher_ref_log_probs(
                args.model,
                calib_repeats,
                device=model_device,
                dtype=dtype,
                kl_scope=args.kl_scope,
                cache_path=_st_cache,
                offload_folder=str(work_root / "streaming_teacher_offload"),
                activation_offload_dir=_st_offload,
                log_prefix="[validate-kl/streaming-teacher]",
            )
        else:
            ref_log_prob_repeats = [
                cache_reference_log_probs(
                    model,
                    calib_ids,
                    model_device,
                    kl_scope=args.kl_scope,
                )
                for calib_ids in calib_repeats
            ]

        # M4: lazily render each frontier point's packed experts into the
        # shared cache BEFORE the strict gate. The format-menu build renders
        # NVFP4 experts eagerly; this gap-fills the rare Pareto point proposing
        # FP8 (or other non-eager) expert formats, rendering ONLY that point's
        # packed experts (resume-skip no-ops already-cached NVFP4). Keeps FP8
        # measurable so real-KL rejects it (route-flip floor) without the eager
        # ~64 GB / ~1 hr all-experts FP8 render. Disable: PRISMAQUANT_EXPERT_LAZY_FILL=0.
        if (
            production_cache is not None
            and _expert_lazy_fill_enabled()
            and hasattr(production_cache, "assignment_keys")
        ):
            from prismaquant.production_weight_cache import (
                fill_packed_expert_cache_entries,
                is_uncached_packed_expert_qname,
            )
            # Build the UNION of missing non-BF16 packed-expert (recipe_key, fmt)
            # renders across ALL candidates. The experts share ONE format across
            # the 5 Pareto points on the 35B, so the render is genuinely shared:
            # render each set ONCE into the shared cache_dir, then every
            # candidate LOADs the same shards. This (a) bounds peak memory to the
            # resident teacher (no reservoir explosion), (b) makes KL rank the
            # exact GPTQ-rendered bytes export ships (principle #8), and (c) is
            # ~Nx faster than the old per-candidate resident re-render.
            _union_pairs: set = set()
            for _label, _assignment, _path in assignments:
                _keys, _missing = production_cache.assignment_keys(
                    _assignment, include_packed_experts=True)
                _expert_miss = {
                    str(n) for n, _f in _missing
                    if is_uncached_packed_expert_qname(str(n))
                }
                for _n, _f in _assignment.items():
                    if str(_n) in _expert_miss:
                        _fc = fr.canonical_format_name(str(_f))
                        if _fc != "BF16":
                            _union_pairs.add((str(_n), _fc))
            _lazy_filled_total = 0
            if not _union_pairs:
                # Reuse: the cost/recache phase already streamed every required
                # packed-expert shard into the shared cache_dir — nothing to do.
                pass
            elif _resolve_kl_activation_cache_dir(args) is not None:
                _act_dir = _resolve_kl_activation_cache_dir(args)
                _fmts = sorted({_f for _, _f in _union_pairs})
                # DISK preflight: the streaming render TRADES RAM FOR DISK — it
                # writes each rendered expert as a large dequantized shard into
                # the shared cache_dir (~60 GiB on the 35B). Refuse cleanly if
                # the cache filesystem lacks room, rather than dying mid-write
                # with a cryptic torch.save iostream error on a full disk
                # (post-mortem 2026-07-21: render died at expert 75/80, 0 bytes
                # free). Resume subtracts shards already on disk.
                from prismaquant.memory_preflight import check_expert_render_disk
                _dtype_bytes = 4 if str(getattr(args, "dtype", "bf16")).lower() in (
                    "fp32", "float32", "f32") else 2
                _disk_cache_dir = (
                    getattr(production_cache, "cache_dir", None) or _act_dir)
                check_expert_render_disk(
                    _disk_cache_dir, model_path=args.model,
                    dtype_bytes=_dtype_bytes,
                )
                print(
                    f"[validate-kl/M4] streaming-rendering "
                    f"{len(_union_pairs)} packed-expert tensor(s) at {_fmts} "
                    f"ONCE into the shared cache from probe activations "
                    f"{_act_dir} (memory-bounded; no resident capture)",
                    flush=True,
                )
                _cov, _nmod, _missing_snap = _kl_streaming_expert_render(
                    production_cache, model, profile,
                    union_pairs=_union_pairs,
                    activation_cache_dir=_act_dir,
                    cache_dir=getattr(production_cache, "cache_dir", None),
                    max_rows_per_expert=2048,
                    module_token_budget=int(
                        getattr(args, "expert_token_budget", 32768) or 32768),
                    render_mode="batched",
                    render_cache_budget_gb=float(
                        getattr(args, "render_cache_budget_gb", 0.0) or 0.0),
                )
                if _missing_snap:
                    raise RuntimeError(
                        "[validate-kl/M4] streaming expert render: the probe "
                        f"activation cache {_act_dir} lacks experts-module input "
                        f"snapshots for {len(_missing_snap)} module(s) "
                        f"(e.g. {sorted(set(_missing_snap))[:3]}). Re-run the "
                        "probe/cost stage so every packed-experts module has a "
                        "cached snapshot, or pass the correct "
                        "--activation-cache-dir. Refusing to fall back to the "
                        "resident full-model capture (it OS-kills large MoE)."
                    )
                _lazy_filled_total = len(_cov)
                print(
                    f"[validate-kl/M4] streaming render complete: "
                    f"{len(_cov)} packed-expert tensor(s) across {_nmod} "
                    f"module(s) rendered into the shared cache_dir",
                    flush=True,
                )
            else:
                # Legacy RESIDENT gap-fill: only reached when no activation cache
                # was supplied. The memory preflight refuses this path on
                # many-module MoE (it OS-kills), so we only get here on small
                # models it cleared. Render each candidate's missing experts on
                # the BUILD/render split (disjoint from the selection calib);
                # resume-skip makes the 2nd+ candidate a no-op for shared formats.
                _expert_render_ids = _load_expert_render_calib(tokenizer, args)
                if _expert_render_ids is None:
                    _expert_render_ids = calib_repeats[0]
                    print(
                        "[validate-kl/M4] WARNING: lazy expert render uses the "
                        "SELECTION calib (no --calib-skip-first render split); "
                        "the FP8 expert rung is IN-SAMPLE — a reject-FP8 outcome "
                        "is conservative-only; do not promote an FP8-favorable "
                        "frontier point off this measurement.",
                        flush=True,
                    )
                print(
                    "[validate-kl/M4] WARNING: no --activation-cache-dir; using "
                    "the RESIDENT full-model expert capture. This OS-kills "
                    "many-module MoE — pass --activation-cache-dir <run>/act to "
                    "render via the memory-bounded streaming path.",
                    flush=True,
                )
                for _label, _assignment, _path in assignments:
                    _keys, _missing = production_cache.assignment_keys(
                        _assignment, include_packed_experts=True)
                    _expert_miss = {
                        str(n) for n, _f in _missing
                        if is_uncached_packed_expert_qname(str(n))
                    }
                    _expert_ra = {
                        n: f for n, f in _assignment.items()
                        if str(n) in _expert_miss
                        and fr.canonical_format_name(str(f)) != "BF16"
                    }
                    if not _expert_ra:
                        continue
                    print(
                        f"[validate-kl/M4] '{_label}': lazy-rendering "
                        f"{len(_expert_ra)} packed-expert tensor(s) at "
                        f"{sorted(set(_expert_ra.values()))} (gap-fill)",
                        flush=True,
                    )
                    _cov = fill_packed_expert_cache_entries(
                        production_cache, model, _expert_render_ids,
                        render_assignment=_expert_ra,
                        levers=production_cache.levers, profile=profile,
                        cache_dir=getattr(production_cache, "cache_dir", None),
                        render_mode="batched",
                    )
                    _lazy_filled_total += len(_cov)
                    if len(_cov) < len(_expert_ra):
                        print(
                            f"[validate-kl/M4] WARNING: '{_label}': gap-fill "
                            f"rendered only {len(_cov)}/{len(_expert_ra)} "
                            "requested packed-expert tensors (unpacked-expert "
                            "model or live/recipe name mismatch) — the strict "
                            "gate below will fail on the remainder.",
                            flush=True,
                        )
            if _lazy_filled_total:
                # Persist BEFORE measurement: shards without pickled keys are
                # invisible to recache/export (they resolve via the pickled
                # weights dict), which would make a selected FP8-expert point
                # unshippable. Failing here aborts pre-KL, not mid-KL.
                _persist_lazy_expert_renders(
                    production_cache, args.production_weight_cache,
                    pristine_cache_dir=pristine_cache_dir)
                print(
                    f"[validate-kl/M4] persisted {_lazy_filled_total} "
                    f"lazy-rendered packed-expert entr"
                    f"{'y' if _lazy_filled_total == 1 else 'ies'} to "
                    f"{args.production_weight_cache}",
                    flush=True,
                )

        if production_cache is not None and _strict_production_cache_enabled():
            # Fail-fast BEFORE any measurement: with the strict default
            # (M6), a cache missing required renders would otherwise abort
            # mid-KL after minutes-to-hours. After the M4 lazy expert gap-fill
            # above, any REMAINING miss is a non-expert (or lazy-fill-disabled)
            # packed-expert gap — the hint distinguishes them.
            for _label, _assignment, _path in assignments:
                _diag = _production_cache_assignment_diagnostics(
                    production_cache, _assignment)
                if _diag and _diag.get("cache_miss_count"):
                    _sample = _diag.get("missing_sample") or []
                    from prismaquant.production_weight_cache import (
                        is_uncached_packed_expert_qname,
                    )
                    _expert = [m for m in _sample
                               if is_uncached_packed_expert_qname(str(m[0]))]
                    _hint = (
                        (
                            " Missing entries include packed-MoE experts: "
                            "the lazy gap-fill RAN but could not render them "
                            "(unpacked-expert model, or the profile's expert "
                            "live/recipe naming does not round-trip through "
                            "cache resolve_key). Use SELECTION_MODE=surrogate "
                            "(--render-scope assignment) for this model, or "
                            "fix the profile naming. "
                            if _expert_lazy_fill_enabled() else
                            " Missing entries include packed-MoE experts: "
                            "lazy expert gap-fill is OFF "
                            "(PRISMAQUANT_EXPERT_LAZY_FILL=0), so non-eager "
                            "expert formats (e.g. FP8) were not rendered. "
                            "Re-enable it (default 1) to gap-fill each "
                            "Pareto point's experts just-in-time, or use "
                            "SELECTION_MODE=surrogate "
                            "(--render-scope assignment). "
                        )
                        + "PRISMAQUANT_STRICT_PRODUCTION_CACHE=0 falls "
                        "back to RTN for research runs only."
                        if _expert else
                        " Rebuild the cache to cover the assignment, or set "
                        "PRISMAQUANT_STRICT_PRODUCTION_CACHE=0 (research "
                        "only — RTN fallback)."
                    )
                    raise RuntimeError(
                        f"[validate-kl] assignment '{_label}' requires "
                        f"{_diag['cache_miss_count']} production-cache "
                        f"renders the cache lacks (sample={_sample[:4]})."
                        + _hint
                    )

        results = []
        # Per-candidate checkpoint: a multi-hour 8-candidate measurement
        # must not lose finished work to a mid-run abort (post-mortem
        # 2026-06-12: five measured candidates lost twice to memory
        # incidents because the JSON was only written at the very end).
        partial_path = Path(str(args.output) + ".partial.json") if args.output else None
        done_results: dict[str, dict] = {}
        if partial_path is not None and partial_path.is_file():
            try:
                done_results = {
                    str(r["label"]): r
                    for r in json.loads(partial_path.read_text())["results"]
                }
                if done_results:
                    print(
                        f"[validate-kl] resume: {len(done_results)} candidates "
                        "already measured; skipping them",
                        flush=True,
                    )
            except (ValueError, KeyError, TypeError) as e:
                print(
                    f"[validate-kl] resume: ignoring unreadable partial ({e})",
                    flush=True,
                )
                done_results = {}

        for label, assignment, path in assignments:
            if label in done_results:
                results.append(done_results[label])
                print(f"[validate-kl] {label}: resumed from checkpoint", flush=True)
                continue
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            prefetch_stats = None
            cache_diagnostics = _production_cache_assignment_diagnostics(
                production_cache,
                assignment,
            )
            if (
                production_cache is not None
                and args.production_cache_prefetch != "off"
            ):
                if materialization_mode == "inplace":
                    prefetch_stats = production_cache.prefetch_assignment_file_pages(
                        assignment,
                        mode=args.production_cache_prefetch,
                        max_resident_bytes=(
                            int(float(args.production_cache_file_prefetch_max_gb) * 1024**3)
                            if float(args.production_cache_file_prefetch_max_gb) > 0
                            else None
                        ),
                        headroom_gb=float(
                            args.production_cache_file_prefetch_headroom_gb
                        ),
                        max_workers=args.production_cache_prefetch_workers,
                        progress=True,
                        log_prefix="[validate-kl/prod-cache-files]",
                    )
                else:
                    preload_budget = (
                        getattr(production_cache, "_lru_max_bytes", 0) or None
                    )
                    prefetch_stats = production_cache.prefetch_assignment(
                        assignment,
                        max_resident_bytes=preload_budget,
                        max_workers=args.production_cache_prefetch_workers,
                        require=args.production_cache_prefetch == "require",
                        progress=True,
                        log_prefix="[validate-kl]",
                    )
            kl_values: list[float] = []
            replay_runs: list[dict[str, object]] = []
            for repeat_idx, (calib_ids, ref_log_probs) in enumerate(
                zip(calib_repeats, ref_log_prob_repeats, strict=True)
            ):
                if materialization_mode == "inplace":
                    kl_value, replay_stats = _measure_inplace_assignment_kl(
                        model,
                        assignment,
                        calib_ids,
                        ref_log_probs,
                        work_root=work_root,
                        profile=profile,
                        production_cache=production_cache,
                        kl_scope=args.kl_scope,
                        use_cuda_graphs=(
                            None if args.kl_cuda_graphs == "auto"
                            else args.kl_cuda_graphs == "on"
                        ),
                    )
                else:
                    kl_value = measure_assignment_kl(
                        model,
                        assignment,
                        calib_ids,
                        ref_log_probs,
                        work_root=work_root,
                        profile=profile,
                        use_frozen_weight_cache=not args.disable_frozen_weight_cache,
                        production_weight_cache=production_cache,
                        use_cuda_graphs=(
                            None if args.kl_cuda_graphs == "auto"
                            else args.kl_cuda_graphs == "on"
                        ),
                        kl_scope=args.kl_scope,
                        stream_ref_log_probs=args.kl_scope == "full_sequence",
                    )
                    replay_stats = {"mode": "hooks"}
                kl_values.append(float(kl_value))
                replay_runs.append({
                    "repeat": int(repeat_idx),
                    **dict(replay_stats),
                })
            kl_summary = _kl_repeat_summary(kl_values, ucb_z=float(args.kl_ucb_z))
            kl = float(kl_summary["last_token_kl"])
            replay_stats = {
                "mode": materialization_mode,
                "repeats": replay_runs,
            }
            counts = dict(Counter(assignment.values()))
            changed = sum(
                1
                for name, fmt in assignment.items()
                if base_assignment.get(name) != fmt
            )
            bpp_details = _assignment_bpp_details(
                stats,
                assignment,
                specs_by_name,
                profile=profile,
            )
            result = {
                "label": label,
                "path": path,
                **kl_summary,
                "bpp": float(bpp_details["bpp"]),
                "bpp_quantizable_entries": int(bpp_details["quantizable_entries"]),
                "bpp_excluded_entries": int(bpp_details["excluded_entries"]),
                "bpp_quantizable_params": int(bpp_details["quantizable_params"]),
                "format_counts": counts,
                "changed_vs_base": int(changed),
                "assignment_entries": len(assignment),
                "assignment_hash": assignment_hash(assignment),
                "kl_scope": args.kl_scope,
                "assignment_materialization": materialization_mode,
                "replay": replay_stats,
            }
            if costs is not None:
                result["mse"] = _assignment_cost_summary(costs, assignment)
            if cache_diagnostics is not None:
                result["production_cache_diagnostics"] = cache_diagnostics
            if prefetch_stats is not None:
                result["production_cache_prefetch"] = prefetch_stats
            results.append(result)
            mse_msg = ""
            if costs is not None:
                mse = result["mse"]
                mse_msg = (
                    f" output_mse={mse['output_mse_sum']:.6g}"
                    f" pred_dloss={mse['predicted_dloss_sum']:.6g}"
                    f" mse_missing={mse['missing_count']}"
                )
            print(
                f"[validate-kl] {label}: KL={kl:.8g} "
                f"bpp={result['bpp']:.6f}{mse_msg} "
                f"changed={changed} counts={counts}",
                flush=True,
            )
            if partial_path is not None:
                tmp = partial_path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"results": results}))
                tmp.replace(partial_path)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        git = _git_provenance()
        out = {
            "model": args.model,
            "probe": args.probe,
            "costs": args.costs,
            "base_assignment": args.base_assignment,
            "base_assignment_hash": assignment_hash(base_assignment),
            "git_commit": git["commit"],
            "git_dirty": git["dirty"],
            "formats": [spec.name for spec in specs],
            "calibration": {
                "n_calib_samples": int(args.n_calib_samples),
                "calib_seqlen": int(args.calib_seqlen),
                "calib_split": args.calib_split,
                "calib_seed": int(args.calib_seed),
                "calib_repeats": int(args.calib_repeats),
                "calib_repeat_seed_stride": int(args.calib_repeat_seed_stride),
                "dataset": args.dataset,
                "kl_scope": args.kl_scope,
                **calib_provenance,
            },
            "kl_cuda_graphs": args.kl_cuda_graphs,
            "assignment_materialization": materialization_mode,
            "production_cache": {
                "path": args.production_weight_cache,
                "cache_dir_override": args.production_cache_dir_override,
                "lru_gb": float(args.production_cache_lru_gb),
                "prefetch": args.production_cache_prefetch,
                "prefetch_workers": int(args.production_cache_prefetch_workers),
                "file_prefetch_max_gb": float(
                    args.production_cache_file_prefetch_max_gb
                ),
                "file_prefetch_headroom_gb": float(
                    args.production_cache_file_prefetch_headroom_gb
                ),
            } if args.production_weight_cache else None,
            "source_prefetch": source_prefetch_stats,
            "results": results,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(out, indent=2) + "\n")
        print(f"[validate-kl] wrote {output}", flush=True)
        if partial_path is not None:
            partial_path.unlink(missing_ok=True)
    finally:
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)
        if remove_work_root:
            shutil.rmtree(work_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
