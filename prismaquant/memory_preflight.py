"""Fail-fast RAM preflight for stages that materialize a full model.

The streaming probe/cost stages keep peak memory bounded, but the cache
builders (``build_production_cache``, ``build_rtn_cache``) call
``AutoModelForCausalLM.from_pretrained`` and materialize every weight at
once.  On unified-memory hosts (DGX Spark: one 121 GB LPDDR5X pool shared
by CPU and GPU) an over-budget full load is not a graceful failure — the
kernel OOM-killer fires mid-load after minutes of wasted work, and on a
busy box it can take out co-resident services.

Production post-mortem 2026-06-12: a 72 GB BF16 Qwen3.6-35B-A3B source was
OOM-killed at 82% of weight load, six minutes into
``build_production_cache`` stage 2b, on a 121 GB host with ~8 GB of small
services co-resident.  This module turns that into a sub-second,
actionable error before any weight is read.
"""
from __future__ import annotations

import os
from pathlib import Path

from prismaquant.autoscale import _available_ram_bytes

GiB = 1024 ** 3


def _model_weight_bytes_on_disk(model_path: str) -> int:
    """Sum of all ``*.safetensors`` blob sizes on disk. Works on both HF
    snapshots (``*.safetensors`` symlinks resolve to blob sizes via
    ``stat``) and staged copies. Falls back to 0 if the dir doesn't
    exist yet.

    This is the raw on-disk weight total the full-load preflight sizes
    against (overhead calibrated 2026-06-12 against a ~75 GiB BF16
    source). It previously lived in ``autoscale`` as a private helper,
    but the upstream merge 366d9d1 renamed autoscale's sizing helpers to
    the dtype-aware ``_model_resident_weight_bytes`` and dropped this
    one, breaking the top-level import here. Owning it locally keeps the
    preflight decoupled from autoscale's private API churn.
    """
    p = Path(model_path)
    if not p.exists():
        return 0
    total = 0
    for f in p.glob("*.safetensors"):
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return total

# Beyond raw weights, a full materialized load needs transient double
# buffering while safetensors pages are copied into allocated tensors,
# CUDA context + allocator slack under device_map=cuda, and
# tokenizer/calibration buffers.  12% of weights + 8 GiB flat is
# calibrated against the observed 35B failure (≈75 GB nominal weights
# died on a host that started the load with ~100 GB available).
LOAD_OVERHEAD_FRACTION = 0.12
LOAD_OVERHEAD_FLAT_BYTES = 8 * GiB

SKIP_ENV = "PRISMAQUANT_SKIP_MEMORY_PREFLIGHT"


class MemoryPreflightError(RuntimeError):
    """A full-model load would exceed currently-available RAM."""


def estimate_full_load_bytes(model_path: str) -> int:
    """Estimated peak bytes to materialize the checkpoint at *model_path*."""
    weights = _model_weight_bytes_on_disk(str(model_path))
    return int(weights * (1.0 + LOAD_OVERHEAD_FRACTION)) + LOAD_OVERHEAD_FLAT_BYTES


def available_ram_bytes() -> int:
    """MemAvailable on Linux; psutil/conservative fallback elsewhere.

    Reads ``/proc/meminfo`` directly so the answer is correct even when
    psutil is absent (the autoscale fallback of 64 GiB would wrongly
    block large hosts).
    """
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return _available_ram_bytes()


def check_kl_validation_load(model_path: str, *, source_prefetch: str) -> dict:
    """Preflight for validate_assignments_kl's teacher load.

    With source prefetch enabled the stage holds the prefetched source
    shards AND the materialized teacher model simultaneously (observed
    2026-06-12: a 67 GiB prefetch + full 35B materialization exhausted a
    121 GB host — RAM to 1 GB, swap 15/15 — before the prefetch budget
    logic ever noticed).  Required bytes therefore include the weights
    twice when prefetch is not 'off'.
    """
    weights = _model_weight_bytes_on_disk(str(model_path))
    need = int(weights * (1.0 + LOAD_OVERHEAD_FRACTION)) + LOAD_OVERHEAD_FLAT_BYTES
    if source_prefetch != "off":
        need += weights
    have = available_ram_bytes()
    report = {
        "stage": "validate_assignments_kl",
        "source_prefetch": source_prefetch,
        "need_bytes": need,
        "available_bytes": have,
        "fits": need <= have,
        "skipped": False,
    }
    if os.environ.get(SKIP_ENV, "") not in ("", "0"):
        report["skipped"] = True
        return report
    if need > have:
        raise MemoryPreflightError(
            f"validate_assignments_kl: teacher load needs ~{need / GiB:.0f} GiB "
            f"(weights {weights / GiB:.0f} GiB"
            + (
                " held TWICE: source prefetch + materialized model"
                if source_prefetch != "off" else ""
            )
            + f" + overhead) but only {have / GiB:.0f} GiB is available. "
            f"Set --source-prefetch off (env VALIDATED_SOURCE_PREFETCH=off) "
            f"to drop to single residency, free co-resident memory, or "
            f"bypass at your own risk with {SKIP_ENV}=1."
        )
    print(
        f"[memory-preflight] validate_assignments_kl: ok "
        f"(need ~{need / GiB:.0f} GiB <= available {have / GiB:.0f} GiB, "
        f"source_prefetch={source_prefetch})",
        flush=True,
    )
    return report


def check_full_load(model_path: str, *, stage: str) -> dict:
    """Raise :class:`MemoryPreflightError` if a full load cannot fit.

    Returns a report dict either way (used for logging):
    ``{stage, need_bytes, available_bytes, fits, skipped}``.
    Set ``PRISMAQUANT_SKIP_MEMORY_PREFLIGHT=1`` to bypass (escape hatch
    for hosts where /proc/meminfo misreports, at your own risk).
    """
    need = estimate_full_load_bytes(model_path)
    have = available_ram_bytes()
    report = {
        "stage": stage,
        "need_bytes": need,
        "available_bytes": have,
        "fits": need <= have,
        "skipped": False,
    }
    if os.environ.get(SKIP_ENV, "") not in ("", "0"):
        report["skipped"] = True
        print(
            f"[memory-preflight] {stage}: SKIPPED via {SKIP_ENV} "
            f"(need ~{need / GiB:.0f} GiB, available {have / GiB:.0f} GiB)",
            flush=True,
        )
        return report
    if need > have:
        raise MemoryPreflightError(
            f"{stage}: materializing the full model needs ~{need / GiB:.0f} GiB "
            f"(weights on disk {_model_weight_bytes_on_disk(str(model_path)) / GiB:.0f} GiB "
            f"+ load overhead) but only {have / GiB:.0f} GiB RAM is available right now. "
            f"Refusing to start a load the OOM-killer would end minutes from now. "
            f"Options: free memory (stop co-resident model servers/services); "
            f"use COST_MODE=local to skip the render-score cache stage; "
            f"or bypass at your own risk with {SKIP_ENV}=1."
        )
    print(
        f"[memory-preflight] {stage}: ok "
        f"(need ~{need / GiB:.0f} GiB <= available {have / GiB:.0f} GiB)",
        flush=True,
    )
    return report
