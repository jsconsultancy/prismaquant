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

import json
import os
import shutil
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


def _host_available_ram_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return _available_ram_bytes()


def _cgroup_available_ram_bytes() -> int | None:
    """Bytes the *container* can still allocate, or None outside a cgroup.

    The DGX Spark runs PrismaQuant inside ``docker run --memory=100g`` so the
    kernel OOM-killer fires at the CGROUP limit (100 GiB), NOT the host's
    121 GiB pool.  ``/proc/meminfo`` reports the *host* MemAvailable, so a
    preflight that trusts it alone green-lights a run the cgroup then kills
    (post-mortem 2026-07-20: validate-kl's expert render was cleared against
    116 GiB host-available and OS-killed at the 100 GiB cgroup cap).  Return
    ``limit - current`` so the caller can take the min with the host figure.
    """
    # cgroup v2 (unified hierarchy).
    try:
        with open("/sys/fs/cgroup/memory.max", encoding="ascii") as fh:
            raw = fh.read().strip()
        if raw and raw != "max":
            limit = int(raw)
            current = 0
            try:
                with open("/sys/fs/cgroup/memory.current", encoding="ascii") as fh:
                    current = int(fh.read().strip())
            except (OSError, ValueError):
                current = 0
            return max(limit - current, 0)
    except (OSError, ValueError):
        pass
    # cgroup v1.
    try:
        with open(
            "/sys/fs/cgroup/memory/memory.limit_in_bytes", encoding="ascii"
        ) as fh:
            limit = int(fh.read().strip())
        # v1 encodes "unlimited" as a huge sentinel (~ PAGE_COUNTER_MAX).
        if 0 < limit < (1 << 62):
            current = 0
            try:
                with open(
                    "/sys/fs/cgroup/memory/memory.usage_in_bytes", encoding="ascii"
                ) as fh:
                    current = int(fh.read().strip())
            except (OSError, ValueError):
                current = 0
            return max(limit - current, 0)
    except (OSError, ValueError):
        pass
    return None


def available_ram_bytes() -> int:
    """Bytes safely allocatable NOW, container-aware.

    The min of host ``MemAvailable`` and (when running under a memory cgroup)
    the container's remaining budget.  Reads ``/proc/meminfo`` directly so the
    answer is correct even when psutil is absent (the autoscale fallback of
    64 GiB would wrongly block large hosts); folds in the cgroup limit so a
    ``--memory``-capped container is sized against the cap the OOM-killer
    actually enforces.
    """
    host = _host_available_ram_bytes()
    cg = _cgroup_available_ram_bytes()
    if cg is not None:
        return min(host, cg)
    return host


# The resident packed-expert render accumulates a per-module activation
# reservoir for EVERY experts module (they are stored "on CPU", but on a
# unified-memory box that is the same physical pool) and drives a full-model
# forward to fill them.  A model with more than a handful of expert modules
# therefore cannot use the resident render on a memory-capped box — it must
# stream (one module resident at a time).  Above this many expert modules the
# preflight refuses the resident path outright and names the streaming
# remediation, rather than trusting a byte estimate the OOM-killer disproves
# (post-mortem 2026-07-20: 35B / 40 modules died at expert 1/80 after the
# reservoir capture, with the naive teacher-only estimate reading "ok").
RESIDENT_EXPERT_MODULE_LIMIT = 4


def _read_moe_config_dims(model_path: str) -> dict | None:
    """Best-effort ``hidden_size / moe_intermediate_size / num_experts /
    n_expert_modules`` for a checkpoint, reading ``config.json`` (incl. a
    nested ``text_config``).  Returns ``None`` if it can't be read — the
    caller then falls back to a conservative flat estimate."""
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return None

    def _get(*keys, default=None):
        for scope in (cfg, cfg.get("text_config", {}) if isinstance(cfg, dict) else {}):
            if isinstance(scope, dict):
                for k in keys:
                    if k in scope and isinstance(scope[k], (int, float)):
                        return int(scope[k])
        return default

    hidden = _get("hidden_size")
    inter = _get("moe_intermediate_size", "intermediate_size")
    n_exp = _get("num_experts", "n_routed_experts", "num_local_experts")
    n_layers = _get("num_hidden_layers")
    if hidden is None or n_exp is None:
        return None
    return {
        "hidden_size": int(hidden),
        "moe_intermediate_size": int(inter or hidden),
        "num_experts": int(n_exp),
        # One packed-experts module per decoder layer is the common MoE layout;
        # a safe upper bound for the resident-reservoir count.
        "n_expert_modules": int(n_layers or 0),
    }


def estimate_expert_render_peak_bytes(
    model_path: str, *, mode: str, module_token_budget: int = 32768,
) -> tuple[int, dict]:
    """Extra peak bytes the packed-MoE expert render adds ON TOP of the
    resident teacher, for ``mode`` in ``{"none", "streaming", "resident"}``.

    * ``none``   → 0 (no packed experts / nothing to render).
    * ``streaming`` → one experts module resident at a time: one module input
      reservoir + one fp32 packed param + GPTQ working set.  ~constant in the
      model's layer count (the memory win over resident).
    * ``resident`` → the full-model capture holds a reservoir for ALL expert
      modules simultaneously, plus one module's render transient.
    """
    dims = _read_moe_config_dims(model_path)
    info: dict = {"mode": mode, "dims": dims}
    if mode == "none" or dims is None:
        return 0, info
    hidden = dims["hidden_size"]
    inter = dims["moe_intermediate_size"]
    E = dims["num_experts"]
    n_mod = max(dims["n_expert_modules"], 1)
    # One experts-module input reservoir X: [budget, hidden] fp32.
    reservoir = int(module_token_budget) * hidden * 4
    # Per-module render transient: fp32 packed gate_up param [E, 2*inter, hidden]
    # + per-expert Hessian [in, in] (in == hidden for gate_up) + derived routed
    # activations + batched-GPTQ working copies.  ~3x the packed param is a
    # deliberately conservative envelope.
    packed_param = E * (2 * inter) * hidden * 4
    module_transient = 3 * packed_param
    info.update({
        "reservoir_per_module_bytes": reservoir,
        "module_transient_bytes": module_transient,
        "n_expert_modules": n_mod,
    })
    if mode == "streaming":
        return reservoir + module_transient, info
    # resident
    return n_mod * reservoir + module_transient, info


def check_kl_validation_load(
    model_path: str,
    *,
    source_prefetch: str,
    expert_render_mode: str = "none",
    module_token_budget: int = 32768,
) -> dict:
    """Preflight for validate_assignments_kl's teacher load AND its packed-MoE
    expert render.

    With source prefetch enabled the stage holds the prefetched source
    shards AND the materialized teacher model simultaneously (observed
    2026-06-12: a 67 GiB prefetch + full 35B materialization exhausted a
    121 GB host — RAM to 1 GB, swap 15/15 — before the prefetch budget
    logic ever noticed).  Required bytes therefore include the weights
    twice when prefetch is not 'off'.

    ``expert_render_mode`` folds the packed-expert render peak into the
    estimate (the ORIGINAL bug: the teacher-only estimate green-lit the 35B
    at ~83 GiB while the resident expert render's reservoirs + transient
    pushed past the 100 GiB container cap — a silent OS kill at expert 1/80,
    post-mortem 2026-07-20).  ``resident`` on a many-module MoE is refused
    outright (it does not fit on a capped box); the remediation is to render
    via the memory-bounded streaming path (``--activation-cache-dir``).
    """
    weights = _model_weight_bytes_on_disk(str(model_path))
    load_peak = int(weights * (1.0 + LOAD_OVERHEAD_FRACTION)) + LOAD_OVERHEAD_FLAT_BYTES
    if source_prefetch != "off":
        load_peak += weights
    have = available_ram_bytes()

    # Resident render on a many-module MoE cannot fit a capped box regardless
    # of the fine arithmetic — refuse and name the streaming remediation.
    dims = _read_moe_config_dims(str(model_path))
    n_expert_modules = int(dims["n_expert_modules"]) if dims else 0
    skip_enabled = os.environ.get(SKIP_ENV, "") not in ("", "0")
    if (
        expert_render_mode == "resident"
        and n_expert_modules > RESIDENT_EXPERT_MODULE_LIMIT
        and not skip_enabled
    ):
        raise MemoryPreflightError(
            f"validate_assignments_kl: the RESIDENT packed-expert render "
            f"accumulates an activation reservoir for all {n_expert_modules} "
            f"experts modules plus a full-model capture forward — it OS-kills "
            f"a memory-capped host on large MoE (post-mortem 2026-07-20: this "
            f"model died at expert 1/80). Render the experts via the "
            f"memory-bounded STREAMING path instead: pass --activation-cache-dir "
            f"<run>/act (the probe/cost activation cache) so KL sources each "
            f"experts-module input snapshot from disk and renders one module at "
            f"a time. Bypass at your own risk with {SKIP_ENV}=1."
        )

    expert_add, expert_info = estimate_expert_render_peak_bytes(
        str(model_path), mode=expert_render_mode,
        module_token_budget=module_token_budget,
    )
    # Steady-state render peak = resident teacher weights + the expert render
    # add.  Overall peak is the max of the (transient) load peak and the render
    # peak.  A headroom margin covers pinned buffers / allocator fragmentation
    # on the unified pool that byte-counting misses.
    render_peak = weights + expert_add
    need = max(load_peak, render_peak)
    headroom = max(8 * GiB, int(0.10 * have))
    report = {
        "stage": "validate_assignments_kl",
        "source_prefetch": source_prefetch,
        "expert_render_mode": expert_render_mode,
        "load_peak_bytes": load_peak,
        "render_peak_bytes": render_peak,
        "expert_add_bytes": expert_add,
        "need_bytes": need,
        "available_bytes": have,
        "headroom_bytes": headroom,
        "fits": need + headroom <= have,
        "skipped": False,
        "expert_info": expert_info,
    }
    if skip_enabled:
        report["skipped"] = True
        return report
    if need + headroom > have:
        raise MemoryPreflightError(
            f"validate_assignments_kl: peak need ~{need / GiB:.0f} GiB "
            f"(teacher {weights / GiB:.0f} GiB"
            + (
                " held TWICE: source prefetch + materialized model"
                if source_prefetch != "off" else ""
            )
            + (
                f" + {expert_render_mode} expert render "
                f"~{expert_add / GiB:.0f} GiB"
                if expert_add else ""
            )
            + f") + ~{headroom / GiB:.0f} GiB headroom exceeds available "
            f"{have / GiB:.0f} GiB. Options: set --source-prefetch off "
            f"(env VALIDATED_SOURCE_PREFETCH=off) to drop to single residency; "
            + (
                "lower the expert render's --expert-token-budget (smaller "
                "per-module reservoir); "
                if expert_render_mode == "streaming" else ""
            )
            + f"free co-resident memory; or bypass at your own risk with "
            f"{SKIP_ENV}=1."
        )
    print(
        f"[memory-preflight] validate_assignments_kl: ok "
        f"(need ~{need / GiB:.0f} GiB + ~{headroom / GiB:.0f} GiB headroom <= "
        f"available {have / GiB:.0f} GiB, source_prefetch={source_prefetch}, "
        f"expert_render={expert_render_mode}"
        + (f" ~{expert_add / GiB:.0f} GiB" if expert_add else "")
        + ")",
        flush=True,
    )
    return report


# The streaming packed-expert render TRADES RAM FOR DISK: it renders each
# experts module one at a time (bounded RAM) but WRITES every rendered expert
# tensor as a DEQUANTIZED shard into the shared cache dir.  Those shards are
# large — stored at the model's load dtype, not the packed format (observed on
# the 35B: NVFP4 gate_up [E, 2*inter, hidden] = 1.0 GiB bf16, down
# [E, hidden, inter] = 0.5 GiB bf16, i.e. ~1.5 GiB per experts module, ~60 GiB
# across 40 modules).  On a near-full disk ``torch.save`` fails deep in the zip
# writer with a cryptic ``basic_ios::clear: iostream error`` / ``unexpected pos``
# and leaves a partial ``.tmp`` (post-mortem 2026-07-21: the 35B render died at
# expert 75/80 on a 0-byte-free disk).  This preflight turns that into an
# actionable refusal before the first shard is written.

def estimate_expert_render_cache_bytes(
    model_path: str, *, dtype_bytes: int = 2,
) -> tuple[int, dict]:
    """Estimated disk bytes the packed-expert render writes into the cache dir.

    Each experts module contributes two dequantized shards — ``gate_up``
    ([E, 2*inter, hidden]) and ``down`` ([E, hidden, inter]) — stored at the
    load dtype (``dtype_bytes``; bf16/fp16 = 2, fp32 = 4).  Returns
    ``(total_bytes, info)``; ``0`` when the model has no MoE config dims.
    """
    dims = _read_moe_config_dims(model_path)
    info: dict = {"dims": dims, "dtype_bytes": dtype_bytes}
    if dims is None:
        return 0, info
    hidden = dims["hidden_size"]
    inter = dims["moe_intermediate_size"]
    E = dims["num_experts"]
    n_mod = max(dims["n_expert_modules"], 1)
    # gate_up: E*(2*inter)*hidden ; down: E*hidden*inter -> E*hidden*inter*3
    per_module = (2 * inter + inter) * hidden * E * dtype_bytes
    total = n_mod * per_module
    info.update({"per_module_bytes": per_module, "n_expert_modules": n_mod})
    return int(total), info


def _free_disk_bytes(path) -> int | None:
    try:
        return int(shutil.disk_usage(str(path)).free)
    except (OSError, ValueError):
        return None


def _existing_expert_shard_bytes(cache_dir) -> int:
    """Bytes of packed-expert shards already written to ``cache_dir`` (a resume
    only needs to write the REMAINING ones)."""
    p = Path(cache_dir)
    if not p.is_dir():
        return 0
    total = 0
    for f in p.glob("*_mlp_experts_*"):
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return total


def check_expert_render_disk(
    cache_dir,
    *,
    model_path: str,
    dtype_bytes: int = 2,
    margin_gb: float = 8.0,
) -> dict:
    """Refuse the streaming packed-expert render if the cache filesystem lacks
    room for the dequantized shards it must write.

    Sizes the FULL expert render cache, subtracts shards already on disk (resume
    skips them), and compares the remainder + a margin against free space on the
    cache mount.  Raises :class:`MemoryPreflightError` naming the remediation
    (free disk / point the cache dir elsewhere) rather than letting ``torch.save``
    die mid-write on a full disk.
    """
    est, info = estimate_expert_render_cache_bytes(
        model_path, dtype_bytes=dtype_bytes)
    already = _existing_expert_shard_bytes(cache_dir)
    remaining = max(0, est - already)
    free = _free_disk_bytes(cache_dir)
    margin = int(margin_gb * GiB)
    report = {
        "stage": "kl_expert_render_disk",
        "cache_dir": str(cache_dir),
        "estimate_bytes": est,
        "already_bytes": already,
        "remaining_bytes": remaining,
        "free_bytes": free if free is not None else -1,
        "margin_bytes": margin,
        "fits": (free is None) or (remaining + margin <= free),
        "skipped": False,
    }
    if est <= 0:
        report["skipped"] = True
        return report
    if os.environ.get(SKIP_ENV, "") not in ("", "0"):
        report["skipped"] = True
        return report
    if free is not None and remaining + margin > free:
        raise MemoryPreflightError(
            f"validate_assignments_kl: the streaming packed-expert render will "
            f"write ~{remaining / GiB:.0f} GiB of dequantized expert shards into "
            f"{cache_dir} (full render cache ~{est / GiB:.0f} GiB, "
            f"~{already / GiB:.0f} GiB already present) but only "
            f"~{free / GiB:.0f} GiB is free on that filesystem (need "
            f"~{margin / GiB:.0f} GiB margin). The streaming render trades RAM "
            f"for DISK. Free space on the cache mount, or point "
            f"--production-cache-dir-override / --cache-dir at a larger "
            f"filesystem. Bypass at your own risk with {SKIP_ENV}=1."
        )
    if free is not None:
        print(
            f"[disk-preflight] kl expert render: ok (write ~{remaining / GiB:.0f} "
            f"GiB remaining of ~{est / GiB:.0f} GiB cache <= free "
            f"{free / GiB:.0f} GiB - {margin / GiB:.0f} GiB margin, {cache_dir})",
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
