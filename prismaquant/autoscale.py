"""Hardware-adaptive memory sizing for the PrismaQuant pipeline.

Two knobs the probe/cost passes care about:

  1. `layers_per_shard` — how many decoder layers get their Fisher stats
     accumulated in a single reverse sweep. Bigger shards = fewer sweeps
     through the full model = faster probe, but each shard needs more
     gradient + retained-activation memory.

  2. `cache_headroom_gb` — safety margin subtracted from available RAM
     when sizing the streaming layer cache. Lower headroom = bigger
     cache = fewer evictions = fewer `torch.cuda.empty_cache()` stalls
     on UMA hosts, but less slack for autograd spikes.

Both defaults were historically tuned for a 35B-A3B MoE on a 128 GB
Spark. Dense-27B / 122B-A10B / etc. want different values. This module
derives them from the actual checkpoint + host at runtime.

The heuristic is deliberately simple:

    per_layer_bytes(shard) ≈ weight + activations + gradients
    available = free_RAM - safety
    reserved_for_cache = num_layers * per_layer_weight   # hold all layers ⇒ no evictions
    layers_per_shard = (available - reserved_for_cache) / per_layer_bytes

and clamped to [1, num_layers]. Explicit env overrides always win.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


DEFAULT_SAFETY_GB = 20.0     # slack above the committed estimate. NEVER rely on
                             # swap — kernel OOM-kills BEFORE swap fills on many
                             # Linux configs.
DEFAULT_ACT_MULT = 12        # multiplier in (N*T*hidden*dtype*K) per tracked
                             # layer. Captures backward transient scratch.
DEFAULT_DTYPE_BYTES = 2      # bf16
# Observed on Qwen3.6-27B dense: gradient checkpointing retains activations
# at ~sqrt(n_layers) boundaries, so the full autograd graph adds a
# per-layer-mix overhead independent of how many layers are tracked. Plus
# HF transformers wrappers, tokenizer caches, and Python heap contribute a
# roughly model-independent floor. Empirically ~35 GB at nsamples=32,
# seqlen=1024, hidden=5120. Scale by N*T*hidden so the term tracks
# calibration size.
DEFAULT_FULL_GRAPH_ACT_MULT = 48   # 64 layers × sqrt ≈ 8 × 6 (per-layer-mix overshoot)
DEFAULT_FIXED_OVERHEAD_GB = 15.0   # HF transformers + tokenizer + Python heap floor


def _num_layers(cfg: dict) -> int:
    tc = cfg.get("text_config") or cfg
    return int(tc.get("num_hidden_layers")
               or tc.get("n_layer")
               or cfg.get("num_hidden_layers", 0))


def _hidden_size(cfg: dict) -> int:
    tc = cfg.get("text_config") or cfg
    return int(tc.get("hidden_size")
               or tc.get("n_embd")
               or cfg.get("hidden_size", 0))


def _act_width(cfg: dict) -> int:
    """Widest per-Linear activation the probe/cost retains.

    The retained-activation estimate must track the *widest* projection
    activation a layer holds, not just ``hidden_size``. A transformer MLP's
    ``down_proj`` reads an ``intermediate_size``-wide input, and the cost
    step's batched render materializes ``intermediate_size``-wide outputs
    (gate/up) in fp32 scratch. On models where ``intermediate_size`` ≫
    ``hidden_size`` (Gemma4-31B: 21504 vs 5376, 4×) sizing on ``hidden_size``
    undershoots host RAM ~4× and the watchdog aborts the shard.

    Returns ``max(hidden, ffn, moe_ffn)`` so the estimate is governed by the
    true widest activation. Collapses to ``hidden_size`` when no FFN width is
    declared (== hidden for plain models)."""
    tc = cfg.get("text_config") or cfg
    hidden = _hidden_size(cfg)
    widths = [hidden]
    for key in ("intermediate_size", "moe_intermediate_size",
                "ffn_dim", "n_inner", "shared_expert_intermediate_size"):
        v = tc.get(key) or cfg.get(key)
        if v:
            try:
                widths.append(int(v))
            except (TypeError, ValueError):
                pass
    return max(w for w in widths if w > 0) if any(w > 0 for w in widths) else hidden


def _safetensors_source_float_bytes(dtype_name: str) -> int | None:
    """On-disk bytes/element for a safetensors *floating* dtype name;
    None for non-float dtypes (kept verbatim by the streaming loader)."""
    dt = str(dtype_name).upper()
    if dt.startswith("F8"):
        return 1
    if dt in ("F16", "BF16"):
        return 2
    if dt == "F32":
        return 4
    if dt == "F64":
        return 8
    return None


def _shard_resident_bytes(path: Path, dtype_bytes: int) -> int:
    """Resident bytes for one safetensors shard after streaming load.

    `_read_layer_to_device` casts every floating tensor to the execution
    dtype (native-FP8 weights are block-dequanted to bf16), so resident
    bytes per float element = ``dtype_bytes`` regardless of on-disk
    element size — the same rule `streaming_model._estimate_layer_cache_bytes`
    applies per tensor. fp8-native checkpoints (1 byte/elem on disk)
    therefore occupy 2x their disk size in the layer cache; sizing from
    raw file size undercounts them 2x and blows the memory budget.

    Parses the safetensors JSON header directly (stdlib-only; no tensor
    data is read). Raises on malformed files; the caller falls back to
    the raw file size."""
    with open(path, "rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        if header_len <= 0 or header_len > 512 * 1024 ** 2:
            raise ValueError(
                f"implausible safetensors header length {header_len} in {path}"
            )
        header = json.loads(f.read(header_len))
    total = 0
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        off = meta["data_offsets"]
        nbytes = int(off[1]) - int(off[0])
        src_bytes = _safetensors_source_float_bytes(meta.get("dtype", ""))
        if src_bytes is None:
            total += nbytes
        else:
            total += (nbytes // src_bytes) * int(dtype_bytes)
    return total


def _model_resident_weight_bytes(model_path: str, dtype_bytes: int) -> int:
    """Sum of resident (post-cast/dequant) bytes across all *.safetensors
    blobs — dtype-aware, see `_shard_resident_bytes`. Falls back to the
    raw blob size per shard when a header can't be parsed, and to 0 if
    the dir doesn't exist yet."""
    p = Path(model_path)
    if not p.exists():
        return 0
    total = 0
    for f in p.glob("*.safetensors"):
        try:
            total += _shard_resident_bytes(f, dtype_bytes)
        except Exception:
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def _available_ram_bytes() -> int:
    """Bytes safely allocatable NOW, CGROUP-AWARE. On UMA (Grace-Blackwell)
    this is the shared LPDDR5X pool that both CPU and GPU draw from.

    Returns ``min(host MemAvailable, container's remaining cgroup budget)`` so a
    ``--memory``-capped container is sized against the cap the OOM-killer
    actually enforces, NOT host free RAM. Task #38 Gate B: the old host-only
    ``psutil`` reading returned ``free=111 GiB`` under a 100 GiB ``--memory``
    cap, so the layer-cache autoscale grabbed an 88 GiB cache; that plus a
    resident load in the same process tripped the HOST global OOM-killer. Folding
    in the cgroup budget makes such an over-grab impossible by construction.

    Imports only ``memory_preflight._cgroup_available_ram_bytes`` (a self-
    contained /sys/fs/cgroup reader) — NOT ``available_ram_bytes`` — to avoid the
    ``memory_preflight._host_available_ram_bytes -> autoscale._available_ram_bytes``
    back-edge becoming infinite recursion.
    """
    try:
        import psutil
        host = int(psutil.virtual_memory().available)
    except Exception:
        host = 64 * 1024 ** 3  # conservative fallback
    try:
        from prismaquant.memory_preflight import _cgroup_available_ram_bytes
        cg = _cgroup_available_ram_bytes()
        if cg is not None:
            return min(host, int(cg))
    except Exception:
        pass
    return host


def estimate_per_layer_bytes(
    model_path: str,
    num_layers: int,
    hidden_size: int,
    nsamples: int,
    seqlen: int,
    dtype_bytes: int = DEFAULT_DTYPE_BYTES,
    act_mult: int = DEFAULT_ACT_MULT,
    act_width: int | None = None,
) -> tuple[int, int]:
    """Return `(per_layer_weight_bytes, per_layer_active_shard_bytes)`.

    - weight bytes: *resident* size / num_layers, minus head/embed
      approximation. Resident is dtype-aware: floating checkpoint tensors
      cast to the execution dtype at load, so fp8-native sources dequant
      to bf16 in the layer cache (2 bytes/elem resident, not the 1
      byte/elem on disk — sizing from disk undercounted those 2x).
    - active_shard bytes: gradients (~weight) + retained activations
      (N·T·act_width·dtype·act_mult)

    `act_width` is the widest per-Linear activation the layer retains —
    `max(hidden, intermediate)` (see `_act_width`). Defaults to `hidden_size`
    for back-compat; pass the FFN-aware width so large-MLP models size right.
    """
    total_resident = _model_resident_weight_bytes(model_path, dtype_bytes)
    if total_resident > 0 and num_layers > 0:
        # subtract a conservative 10% for non-layer weights (embed, lm_head, norms)
        body_bytes = int(total_resident * 0.90)
        per_layer_weight = body_bytes // num_layers
    else:
        per_layer_weight = 1 * 1024 ** 3  # 1 GB fallback

    grad_bytes = per_layer_weight  # same shape, same dtype
    width = act_width if act_width else hidden_size
    act_bytes = nsamples * seqlen * width * dtype_bytes * act_mult
    per_layer_active = grad_bytes + act_bytes
    return per_layer_weight, per_layer_active


def pick_layers_per_shard(
    model_path: str,
    *,
    nsamples: int,
    seqlen: int,
    dtype_bytes: int = DEFAULT_DTYPE_BYTES,
    act_mult: int = DEFAULT_ACT_MULT,
    safety_gb: float = DEFAULT_SAFETY_GB,
    full_graph_act_mult: int = DEFAULT_FULL_GRAPH_ACT_MULT,
    fixed_overhead_gb: float = DEFAULT_FIXED_OVERHEAD_GB,
    available_ram_bytes: int | None = None,
    hold_all_layers_in_cache: bool = True,
    default: int = 2,
) -> tuple[int, dict]:
    """Pick LAYERS_PER_SHARD from host memory + model size.

    Returns `(lps, diagnostics)` so callers can log the derivation.

    `hold_all_layers_in_cache=True` reserves enough RAM for the layer
    cache to fit every decoder layer (zero evictions → no empty_cache
    stalls). Falls back to holding half the layers if that leaves
    too little for shard work.
    """
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.exists():
        return default, {"reason": "no config.json", "lps": default}
    with open(cfg_path) as f:
        cfg = json.load(f)
    n_layers = _num_layers(cfg)
    hidden = _hidden_size(cfg)
    if n_layers <= 0 or hidden <= 0:
        return default, {"reason": "missing layer/hidden in config", "lps": default}

    per_layer_weight, per_layer_active = estimate_per_layer_bytes(
        model_path, n_layers, hidden, nsamples, seqlen,
        dtype_bytes=dtype_bytes, act_mult=act_mult, act_width=_act_width(cfg),
    )
    avail = available_ram_bytes if available_ram_bytes is not None else _available_ram_bytes()
    safety = int(safety_gb * 1024 ** 3)

    if hold_all_layers_in_cache:
        cache_reserve = n_layers * per_layer_weight
    else:
        cache_reserve = (n_layers // 2) * per_layer_weight

    # Full-graph checkpointed activations: autograd retains activations
    # at ~sqrt(n_layers) boundaries across ALL layers, not just tracked
    # ones — this is fixed memory that any shard incurs. Plus HF /
    # tokenizer / Python overhead floor.
    full_graph_act = nsamples * seqlen * hidden * dtype_bytes * full_graph_act_mult
    overhead = int(fixed_overhead_gb * 1024 ** 3)

    shard_budget = avail - safety - cache_reserve - full_graph_act - overhead
    # If reserving the full cache leaves too little, fall back to half-cache
    if shard_budget < per_layer_active and hold_all_layers_in_cache:
        return pick_layers_per_shard(
            model_path, nsamples=nsamples, seqlen=seqlen,
            dtype_bytes=dtype_bytes, act_mult=act_mult,
            safety_gb=safety_gb,
            full_graph_act_mult=full_graph_act_mult,
            fixed_overhead_gb=fixed_overhead_gb,
            available_ram_bytes=avail,
            hold_all_layers_in_cache=False, default=default,
        )
    shard_budget = max(shard_budget, per_layer_active)  # never below 1 layer

    lps = max(1, int(shard_budget // per_layer_active))
    lps = min(lps, n_layers)

    return lps, {
        "lps": lps,
        "n_layers": n_layers,
        "hidden": hidden,
        "per_layer_weight_gb": per_layer_weight / 1024 ** 3,
        "per_layer_active_gb": per_layer_active / 1024 ** 3,
        "full_graph_act_gb": full_graph_act / 1024 ** 3,
        "fixed_overhead_gb": fixed_overhead_gb,
        "available_gb": avail / 1024 ** 3,
        "safety_gb": safety_gb,
        "cache_reserve_gb": cache_reserve / 1024 ** 3,
        "shard_budget_gb": shard_budget / 1024 ** 3,
        "hold_all_layers": hold_all_layers_in_cache,
    }


def pick_cache_headroom_gb(
    model_path: str,
    *,
    safety_gb: float = DEFAULT_SAFETY_GB,
    layers_per_shard: int = 1,
    nsamples: int = 32,
    seqlen: int = 1024,
    default: float = 75.0,
) -> tuple[float, dict]:
    """Pick `cache_headroom_gb` so the layer cache gets (available - headroom)
    bytes for fitting decoder layers. Returns `(headroom_gb, diagnostics)`.

    The probe's active working set dominates the headroom: safety margin
    + gradients/activations for `layers_per_shard` layers. Anything
    leftover goes to the streaming cache.
    """
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.exists():
        return default, {"reason": "no config.json", "headroom_gb": default}
    with open(cfg_path) as f:
        cfg = json.load(f)
    n_layers = _num_layers(cfg)
    hidden = _hidden_size(cfg)
    if n_layers <= 0 or hidden <= 0:
        return default, {"reason": "missing layer/hidden", "headroom_gb": default}

    _, per_layer_active = estimate_per_layer_bytes(
        model_path, n_layers, hidden, nsamples, seqlen, act_width=_act_width(cfg),
    )
    shard_working_bytes = layers_per_shard * per_layer_active
    headroom_bytes = shard_working_bytes + int(safety_gb * 1024 ** 3)
    headroom_gb = headroom_bytes / 1024 ** 3
    return headroom_gb, {
        "headroom_gb": headroom_gb,
        "shard_working_gb": shard_working_bytes / 1024 ** 3,
        "safety_gb": safety_gb,
        "layers_per_shard": layers_per_shard,
    }


def layers_per_shard_options(
    model_path: str,
    *,
    nsamples: int,
    seqlen: int,
    candidates: tuple[int, ...] = (1, 2, 4, 8),
    safety_gb: float = DEFAULT_SAFETY_GB,
    available_ram_bytes: int | None = None,
) -> dict:
    """Build a user-facing comparison of LAYERS_PER_SHARD choices.

    Larger shards mean fewer reverse sweeps (faster probe) at the cost
    of more gradient + retained-activation memory per shard.  Returns::

        {"auto": <picked lps>, "diagnostics": {...},
         "options": [{"lps", "auto", "sweeps", "shard_active_gb", "fits"}]}

    ``options`` is empty when the model config can't be read (the same
    condition under which :func:`pick_layers_per_shard` falls back to its
    default).  Render with :func:`format_layers_per_shard_options`.
    """
    auto_lps, diag = pick_layers_per_shard(
        model_path, nsamples=nsamples, seqlen=seqlen, safety_gb=safety_gb,
        available_ram_bytes=available_ram_bytes,
    )
    n_layers = diag.get("n_layers")
    per_active = diag.get("per_layer_active_gb")
    budget = diag.get("shard_budget_gb")
    report = {"auto": auto_lps, "diagnostics": diag, "options": []}
    if not n_layers or not per_active:
        return report
    cands = sorted({c for c in candidates if 1 <= c <= n_layers} | {auto_lps})
    for c in cands:
        shard_gb = per_active * c
        report["options"].append({
            "lps": c,
            "auto": c == auto_lps,
            "sweeps": -(-n_layers // c),  # ceil
            "shard_active_gb": round(shard_gb, 2),
            "fits": (shard_gb <= budget) if budget else None,
        })
    return report


def format_layers_per_shard_options(report: dict) -> list[str]:
    """Render :func:`layers_per_shard_options` as log lines."""
    options = report.get("options") or []
    if not options:
        return [
            "[autoscale] LAYERS_PER_SHARD options unavailable "
            "(model config unreadable); using "
            f"lps={report.get('auto')}"
        ]
    budget = (report.get("diagnostics") or {}).get("shard_budget_gb")
    lines = [
        "[autoscale] LAYERS_PER_SHARD options "
        "(override with env LAYERS_PER_SHARD=<n>; * = auto pick):"
    ]
    for o in options:
        mark = "*" if o["auto"] else " "
        warn = "" if o["fits"] in (None, True) else "  <- exceeds shard budget"
        lines.append(
            f"[autoscale]   {mark} lps={o['lps']:<3d} sweeps={o['sweeps']:<4d} "
            f"shard_mem~{o['shard_active_gb']:6.1f} GB{warn}"
        )
    if budget:
        lines.append(
            f"[autoscale]   fewer sweeps = faster probe, more per-shard memory "
            f"(shard budget {budget:.1f} GB)"
        )
    return lines


def autoscale(
    model_path: str,
    *,
    nsamples: int,
    seqlen: int,
    layers_per_shard_env: str | int | None = None,
    cache_headroom_gb_env: str | float | None = None,
    safety_gb: float = DEFAULT_SAFETY_GB,
) -> tuple[int, float, dict]:
    """Compute `(layers_per_shard, cache_headroom_gb)` from model + host.

    Explicit env overrides win:
      - `layers_per_shard_env` (int or stringified int) skips LPS autoscale
      - `cache_headroom_gb_env` (float or stringified float) skips headroom autoscale

    Use `"auto"` or `None` to request autoscale.
    """
    diag: dict = {}

    # Parse LPS override
    lps: int
    if layers_per_shard_env in (None, "", "auto", "AUTO"):
        lps, lps_diag = pick_layers_per_shard(
            model_path, nsamples=nsamples, seqlen=seqlen, safety_gb=safety_gb,
        )
        diag["lps_autoscaled"] = lps_diag
    else:
        lps = int(layers_per_shard_env)
        diag["lps_source"] = f"explicit={lps}"

    # Parse headroom override
    headroom: float
    if cache_headroom_gb_env in (None, "", "auto", "AUTO"):
        headroom, hr_diag = pick_cache_headroom_gb(
            model_path, safety_gb=safety_gb,
            layers_per_shard=lps, nsamples=nsamples, seqlen=seqlen,
        )
        diag["headroom_autoscaled"] = hr_diag
    else:
        headroom = float(cache_headroom_gb_env)
        diag["headroom_source"] = f"explicit={headroom}"

    return lps, headroom, diag


if __name__ == "__main__":
    # CLI usage: python -m prismaquant.autoscale <model_path> [--nsamples N --seqlen T]
    import argparse
    ap = argparse.ArgumentParser(description="Print autoscaled memory knobs.")
    ap.add_argument("model_path")
    ap.add_argument("--nsamples", type=int, default=int(os.environ.get("NSAMPLES", 32)))
    ap.add_argument("--seqlen", type=int, default=int(os.environ.get("SEQLEN", 1024)))
    ap.add_argument("--safety-gb", type=float, default=DEFAULT_SAFETY_GB)
    ap.add_argument("--lps", default=os.environ.get("LAYERS_PER_SHARD"))
    ap.add_argument("--headroom", default=os.environ.get("CACHE_HEADROOM_GB"))
    args = ap.parse_args()

    lps, hr, diag = autoscale(
        args.model_path,
        nsamples=args.nsamples, seqlen=args.seqlen,
        layers_per_shard_env=args.lps,
        cache_headroom_gb_env=args.headroom,
        safety_gb=args.safety_gb,
    )
    print(f"LAYERS_PER_SHARD={lps}")
    print(f"CACHE_HEADROOM_GB={hr:.1f}")
    print(json.dumps(diag, indent=2))
