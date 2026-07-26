#!/usr/bin/env python3
"""streaming_teacher_kl.py — memory-bounded streaming BF16 teacher for the
validated-surrogate (measured-KL) frontier at 295B/HY3 scale.

Task #38, residual #1.  The validated-surrogate KL step (``validate_assignments_kl``)
computes reference last-token log-probs from a *resident* BF16 teacher
(``build_rtn_cache.cache_reference_log_probs(model, ...)`` on a fully-loaded
``AutoModelForCausalLM``).  A 295B-A / HY3 BF16 teacher is ~597.6 GB and cannot
sit resident on a 121 GB GB10 Spark, so the resident teacher forward is
impossible at that scale.

This module computes the *identical* teacher reference — same weights, same
``_call_layer`` decoder forward, same final norm + ``lm_head`` head, same fp32
``log_softmax`` — WITHOUT ever materializing the whole model, by mirroring the
#35 streaming-render house style (``streaming_model._build_streaming_context`` +
``layer_streaming._call_layer``):

  * the head (embed_tokens / final norm / lm_head / rotary) stays resident;
  * each decoder layer's weights are streamed from safetensors on demand,
    installed, forwarded over the WHOLE calibration batch (activation-checkpoint
    style — one layer, all windows, then advance), and evicted (LRU via
    ``LayerCache``) before the next layer loads;
  * native-FP8 source blocks are dequanted inline and PREPACKED fused-expert
    3D tensors are packed inline, both via ``_read_layer_to_device`` — a single
    295B MoE decoder layer (192 experts) is ~7-8 GB BF16;
  * the running hidden state ``[N, T, H]`` is the only cross-layer resident
    tensor.  When it exceeds a budget it is offloaded to a disk memmap between
    layers, mirroring the probe's ``PROBE_ACT_MEMMAP`` pattern.

Product: the teacher last-token (or full-sequence) log-probs for the calibration
set, computed ONCE and cached to disk, then reused across ALL Pareto candidates
— the teacher never runs again per-candidate.

Peak-memory bound (the preflight refuses if this exceeds budget)::

    peak = head_resident                 # embed + final-norm + lm_head weights
         + max_layer_weight_bytes        # ONE decoder layer, dequanted/packed
         + prefetch_slack                 # LayerCache keeps >=1 extra layer hot
         + calib_activation_bytes         # hidden [N, T, H] * dtype  (0 if offloaded)
         + head_transient                 # chunked lm_head -> [N, chunk_T, V] fp32

which is bounded in the model's *layer count* (the whole point vs the resident
597 GB) — it scales only with one layer's size, the calib batch, and the vocab.

The core layer-streaming loop is factored into the pure function
``stream_layer_loop`` so a CPU unit test can exercise it on a tiny synthetic
checkpoint (torch + safetensors only), proving the stream-and-evict loop is
bit-identical to an all-layers-resident forward.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Sequence

import torch
import torch.nn.functional as F

GiB = 1024 ** 3


# ---------------------------------------------------------------------------
# Pure, unit-testable core: the stream-and-evict layer loop.
# ---------------------------------------------------------------------------
def stream_layer_loop(
    hidden,
    num_layers: int,
    *,
    load_and_install: Callable[[int], object],
    forward_layer: Callable[[int, "torch.Tensor"], "torch.Tensor"],
    unload: Callable[[int], object],
    activation_offload: "ActivationOffload | None" = None,
    on_layer: Callable[[int, str], None] | None = None,
) -> "torch.Tensor":
    """Run a full decoder forward one layer at a time, evicting each layer's
    weights before the next loads.

    This is the memory-bounding heart of the streaming teacher, kept pure and
    dependency-free (only the callables it is handed) so a CPU test can drive it
    against a tiny synthetic checkpoint and assert bit-identity with a
    conventional all-resident forward.

    Contract, per layer ``L`` in ``0..num_layers-1``:
      1. ``load_and_install(L)`` — bring layer L's weights resident and bind
         them into the executable layer module (returns an opaque provenance
         tag, e.g. "cold"/"hot", forwarded to ``on_layer``).
      2. ``hidden = forward_layer(L, hidden)`` — run the decoder layer over the
         WHOLE calibration batch (activation-checkpoint style: all windows
         through one layer before advancing).
      3. ``unload(L)`` — evict layer L's weights (back to meta / LRU-drop).
      4. optionally round-trip ``hidden`` through the activation offload so the
         cross-layer running state does not pin the fast memory pool.

    Peak resident weight bytes are therefore bounded by one layer (plus whatever
    the caller's cache/prefetch chooses to retain), never the whole model.
    """
    if num_layers < 0:
        raise ValueError(f"num_layers must be >= 0, got {num_layers}")
    for L in range(num_layers):
        src = load_and_install(L)
        hidden = forward_layer(L, hidden)
        unload(L)
        if activation_offload is not None:
            hidden = activation_offload.roundtrip(L, hidden)
        if on_layer is not None:
            on_layer(L, str(src))
    return hidden


# ---------------------------------------------------------------------------
# Activation offload: keep the cross-layer hidden state off the fast pool.
# Mirrors incremental_probe's PROBE_ACT_MEMMAP disk-backed boundary buffer.
# ---------------------------------------------------------------------------
class ActivationOffload:
    """Round-trips the running hidden state through a disk memmap between
    layers so it does not occupy the unified pool during a layer's forward.

    Lossless: the memmap holds the exact dtype/shape, so the value read back is
    bit-identical to what was written (the offload only changes *where* the
    bytes live, never their value).  Used only when the calib activation
    ``[N, T, H]`` is large enough to matter (env ``STREAMING_TEACHER_ACT_MEMMAP_MIN_GB``);
    tiny activations stay resident (offload disabled -> ``None``).
    """

    def __init__(self, path: str | Path, shape, dtype: "torch.dtype"):
        self.path = str(path)
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        n = 1
        for s in self.shape:
            n *= int(s)
        self._n = n
        self._flat = torch.from_file(
            self.path, shared=True, size=n, dtype=dtype)
        self._buf = self._flat.view(*self.shape)

    def roundtrip(self, layer_idx: int, hidden: "torch.Tensor") -> "torch.Tensor":
        del layer_idx
        if tuple(hidden.shape) != self.shape:
            # Shape changed (e.g. a profile hidden expansion) — do not offload;
            # returning the input unchanged keeps correctness over the (rare)
            # memory win.
            return hidden
        self._buf.copy_(hidden.detach().to("cpu", dtype=self.dtype))
        return self._buf

    def close(self) -> None:
        self._buf = None
        self._flat = None


# ---------------------------------------------------------------------------
# Per-layer weight-byte accounting (checkpoint index only, no data read).
# ---------------------------------------------------------------------------
def max_layer_weight_bytes(
    model_path: str, *, target_dtype: "torch.dtype" = torch.bfloat16,
) -> tuple[int, dict]:
    """Return ``(max_bytes_over_decoder_layers, info)`` — the dequanted/packed
    bytes of the single largest decoder layer, read from the safetensors index
    (shapes + dtypes only, no tensor data).  This is the ``one layer's weights``
    term of the streaming-teacher peak bound.
    """
    from prismaquant.streaming_model import _estimate_layer_cache_bytes
    from prismaquant.layer_streaming import _build_weight_map, _get_layer_list
    from prismaquant.sensitivity_probe import stage_text_only

    try:
        from transformers import AutoConfig
        try:
            from accelerate import init_empty_weights
        except ModuleNotFoundError:
            from contextlib import contextmanager

            @contextmanager
            def init_empty_weights():
                with torch.device("meta"):
                    yield

        staged = stage_text_only(model_path)
        config = AutoConfig.from_pretrained(staged, trust_remote_code=True)
        num_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
        # Resolve the decoder-layer name prefix from a meta skeleton.
        from transformers import AutoModelForCausalLM
        with init_empty_weights():
            skeleton = AutoModelForCausalLM.from_config(
                config, trust_remote_code=True)
        base_model, layers = _get_layer_list(skeleton)
        from prismaquant.layer_streaming import _resolve_base_prefix
        base_prefix = _resolve_base_prefix(skeleton, base_model)
        layers_prefix = f"{base_prefix}.layers." if base_prefix else "layers."
        num_layers = num_layers or len(layers)
        weight_shard, weight_ckpt = _build_weight_map(staged, multimodal=False)
        max_bytes, sizes = _estimate_layer_cache_bytes(
            weight_shard=weight_shard,
            weight_ckpt=weight_ckpt,
            layers_prefix=layers_prefix,
            num_layers=num_layers,
            target_dtype=target_dtype,
        )
        info = {
            "num_layers": num_layers,
            "layers_prefix": layers_prefix,
            "max_layer_bytes": int(max_bytes),
            "mean_layer_bytes": int(sum(sizes) / len(sizes)) if sizes else 0,
        }
        return int(max_bytes), info
    except Exception as exc:  # noqa: BLE001 — best-effort sizing
        return 0, {"error": f"{type(exc).__name__}: {exc}"}


def _head_weight_bytes(model_path: str, *, target_dtype: "torch.dtype") -> int:
    """Bytes of the always-resident head (embed_tokens + final norm + lm_head)
    read from the safetensors index."""
    from safetensors import safe_open
    from prismaquant.layer_streaming import _build_weight_map
    from prismaquant.streaming_model import _safetensors_cache_dtype_bytes
    from prismaquant.sensitivity_probe import stage_text_only

    staged = stage_text_only(model_path)
    weight_shard, weight_ckpt = _build_weight_map(staged, multimodal=False)
    head_substrings = ("embed_tokens.", "lm_head.")
    head_suffixes = (".norm.weight", ".norm.bias", "norm.weight", "norm.bias")
    by_shard: dict[str, list[str]] = {}
    names: list[str] = []
    for model_name in weight_shard:
        is_head = (
            any(s in model_name for s in head_substrings)
            or model_name.endswith(head_suffixes)
        )
        # Exclude decoder-layer norms (they live under `.layers.<i>.`).
        if is_head and ".layers." not in model_name:
            names.append(model_name)
    for model_name in names:
        by_shard.setdefault(weight_shard[model_name], []).append(
            weight_ckpt[model_name])
    total = 0
    try:
        for shard, ckpt_names in by_shard.items():
            with safe_open(shard, framework="pt") as f:
                for ckpt_name in ckpt_names:
                    sl = f.get_slice(ckpt_name)
                    n = 1
                    for dim in sl.get_shape():
                        n *= int(dim)
                    total += n * _safetensors_cache_dtype_bytes(
                        sl.get_dtype(), target_dtype)
    except Exception:  # noqa: BLE001
        return total
    return total


def streaming_teacher_peak_bound_bytes(
    model_path: str,
    *,
    n_windows: int,
    seqlen: int,
    hidden_size: int | None = None,
    vocab_size: int | None = None,
    dtype_bytes: int = 2,
    head_chunk_tokens: int = 256,
    activation_offloaded: bool = False,
    prefetch_slack_layers: float = 1.0,
    kl_scope: str = "last_token",
) -> tuple[int, dict]:
    """Compute the streaming-teacher peak-memory bound from the checkpoint index.

    ``peak = head_resident + max_layer_weight + prefetch_slack
             + calib_activation + head_transient``

    ``calib_activation`` (the running hidden ``[N, T, H]``) is ~0 when it is
    memmap-offloaded between layers.  ``head_transient`` sizes the chunked
    ``lm_head`` output ``[N, chunk_T, V]`` in fp32.

    HOST-SIDE AGGREGATE (audit pass A, finding 10a).  ``peak`` bounds the DEVICE
    working set only.  ``window_log_probs`` also ACCUMULATES the returned
    reference across windows: ``N * T * V * 4`` bytes under
    ``kl_scope='full_sequence'`` (``N * 1 * V * 4`` under ``last_token``).  At
    32x1024 with V=120832 that aggregate is ~14.8 GiB — larger than the entire
    device bound this function was reporting, and completely absent from it.
    The results now live on the CPU as they are produced, so the term is
    host-side; ``info['host_ref_log_probs_bytes']`` reports it and
    ``info['peak_with_host_ref_bytes']`` reports the sum.  On the GB10's UNIFIED
    pool those are the same physical memory, which is why
    ``check_streaming_teacher_load`` gates on the host-inclusive figure.
    """
    from transformers import AutoConfig
    from prismaquant.sensitivity_probe import stage_text_only

    staged = stage_text_only(model_path)
    cfg = AutoConfig.from_pretrained(staged, trust_remote_code=True)

    def _cfg(*keys, default=None):
        for scope in (cfg, getattr(cfg, "text_config", None)):
            if scope is None:
                continue
            for k in keys:
                v = getattr(scope, k, None)
                if isinstance(v, (int, float)):
                    return int(v)
        return default

    H = int(hidden_size or _cfg("hidden_size") or 0)
    V = int(vocab_size or _cfg("vocab_size") or 0)
    target_dtype = torch.bfloat16 if dtype_bytes == 2 else (
        torch.float32 if dtype_bytes == 4 else torch.float16)

    head_resident = _head_weight_bytes(model_path, target_dtype=target_dtype)
    max_layer, layer_info = max_layer_weight_bytes(
        model_path, target_dtype=target_dtype)
    prefetch_slack = int(prefetch_slack_layers * max_layer)
    calib_act = 0 if activation_offloaded else int(
        n_windows * seqlen * H * dtype_bytes)
    # Chunked lm_head: [N, chunk_T, V] fp32 logits transient.
    head_transient = int(n_windows * min(head_chunk_tokens, seqlen) * V * 4)

    peak = (
        head_resident + max_layer + prefetch_slack + calib_act + head_transient
    )
    # CPU-side aggregate of the returned reference (see the docstring).
    ref_tokens = seqlen if kl_scope == "full_sequence" else 1
    host_ref = int(n_windows * ref_tokens * V * 4)
    info = {
        "head_resident_bytes": head_resident,
        "max_layer_weight_bytes": max_layer,
        "prefetch_slack_bytes": prefetch_slack,
        "calib_activation_bytes": calib_act,
        "head_transient_bytes": head_transient,
        "peak_bytes": peak,
        # host-side, NOT part of the device bound above
        "host_ref_log_probs_bytes": host_ref,
        "peak_with_host_ref_bytes": peak + host_ref,
        "kl_scope": kl_scope,
        "hidden_size": H,
        "vocab_size": V,
        "n_windows": n_windows,
        "seqlen": seqlen,
        "dtype_bytes": dtype_bytes,
        "activation_offloaded": activation_offloaded,
        "layer_info": layer_info,
    }
    return peak, info


def activation_offload_engages(
    *, n_windows: int, seqlen: int, hidden_size: int, dtype_bytes: int = 2,
) -> bool:
    """The module's REAL activation-offload decision.

    ``window_log_probs`` memmaps the running hidden state only when it exceeds
    ``STREAMING_TEACHER_ACT_MEMMAP_MIN_GB``.  Callers must ask this rather than
    assume, so the preflight's ``activation_offloaded`` accounting matches what
    actually happens (audit pass A, finding 10g)."""
    min_gb = float(os.environ.get("STREAMING_TEACHER_ACT_MEMMAP_MIN_GB", "8"))
    return int(n_windows) * int(seqlen) * int(hidden_size) * int(dtype_bytes) \
        > min_gb * GiB


def check_streaming_teacher_load(
    model_path: str,
    *,
    n_windows: int,
    seqlen: int,
    dtype_bytes: int = 2,
    activation_offloaded: bool = False,
    activation_offload_dir: str | None = None,
    kl_scope: str = "last_token",
) -> dict:
    """Refuse the streaming teacher if its peak bound exceeds available RAM.

    Mirrors ``memory_preflight.check_kl_validation_load``: cgroup-aware
    available RAM, an 8 GiB / 10 %-of-available headroom margin, and a
    ``PRISMAQUANT_SKIP_MEMORY_PREFLIGHT`` bypass.  Unlike the resident-teacher
    preflight this sizes ONE layer, not the whole 597 GB model.

    Gates on ``peak_with_host_ref_bytes`` — the device bound PLUS the host-side
    reference aggregate — because the GB10's pool is unified (finding 10a).

    HARD-FAILS when the sizing itself failed (finding 10e): a
    ``max_layer_weight_bytes`` of 0, or a ``layer_info['error']``, means
    ``max_layer_weight_bytes`` swallowed an exception and returned ``(0, {...})``
    — so the "bound" is just the head plus the activation and this preflight
    was CERTIFYING A MODEL IT NEVER SIZED.  That is strictly worse than no
    preflight, because it prints a reassuring number.
    """
    from prismaquant.memory_preflight import (
        MemoryPreflightError,
        SKIP_ENV,
        available_ram_bytes,
    )

    if activation_offload_dir is not None:
        # Ask the module what it will ACTUALLY do rather than assume (10g).
        from transformers import AutoConfig
        from prismaquant.sensitivity_probe import stage_text_only
        try:
            _cfg = AutoConfig.from_pretrained(
                stage_text_only(model_path), trust_remote_code=True)
            _h = int(getattr(_cfg, "hidden_size", 0)
                     or getattr(getattr(_cfg, "text_config", None),
                                "hidden_size", 0) or 0)
        except Exception:  # noqa: BLE001 — fall back to the caller's claim
            _h = 0
        if _h:
            activation_offloaded = activation_offload_engages(
                n_windows=n_windows, seqlen=seqlen, hidden_size=_h,
                dtype_bytes=dtype_bytes)

    peak, info = streaming_teacher_peak_bound_bytes(
        model_path,
        n_windows=n_windows,
        seqlen=seqlen,
        dtype_bytes=dtype_bytes,
        activation_offloaded=activation_offloaded,
        kl_scope=kl_scope,
    )
    skip_enabled = os.environ.get(SKIP_ENV, "") not in ("", "0")
    layer_info = info.get("layer_info") or {}
    if not skip_enabled and (
        int(info.get("max_layer_weight_bytes") or 0) <= 0
        or "error" in layer_info
    ):
        raise MemoryPreflightError(
            f"streaming_teacher_kl: the peak bound could NOT be computed — "
            f"max_layer_weight_bytes="
            f"{info.get('max_layer_weight_bytes')!r}, "
            f"layer_info={layer_info!r}. `max_layer_weight_bytes()` is "
            f"best-effort and returns (0, {{'error': ...}}) on any failure, so "
            f"continuing here would 'certify' a model whose largest decoder "
            f"layer was never measured — the bound would be the head plus the "
            f"calib activation and nothing else. Fix the sizing (usually a "
            f"missing trust_remote_code dep, an unreadable index, or an "
            f"unsupported layer prefix) rather than proceeding. Bypass at your "
            f"own risk with {SKIP_ENV}=1."
        )
    need = int(info["peak_with_host_ref_bytes"])
    have = available_ram_bytes()
    headroom = max(8 * GiB, int(0.10 * have))
    report = {
        "stage": "streaming_teacher_kl",
        "need_bytes": need,
        "device_peak_bytes": peak,
        "available_bytes": have,
        "headroom_bytes": headroom,
        "fits": need + headroom <= have,
        "skipped": False,
        **info,
    }
    if skip_enabled:
        report["skipped"] = True
        return report
    peak = need
    if peak + headroom > have:
        raise MemoryPreflightError(
            f"streaming_teacher_kl: peak bound ~{peak / GiB:.1f} GiB "
            f"(head {info['head_resident_bytes'] / GiB:.1f} + one layer "
            f"{info['max_layer_weight_bytes'] / GiB:.1f} + slack "
            f"{info['prefetch_slack_bytes'] / GiB:.1f} + calib-act "
            f"{info['calib_activation_bytes'] / GiB:.1f} + head-transient "
            f"{info['head_transient_bytes'] / GiB:.1f} + host ref-log-probs "
            f"{info['host_ref_log_probs_bytes'] / GiB:.1f} [{kl_scope}]) + "
            f"~{headroom / GiB:.0f} GiB headroom exceeds available "
            f"{have / GiB:.1f} GiB. Options: enable activation offload "
            f"(STREAMING_TEACHER_ACT_OFFLOAD=on), shrink the calib "
            f"(VALIDATED_FRONTIER_NSAMPLES / _SEQLEN), or free RAM. Bypass at "
            f"your own risk with {SKIP_ENV}=1."
        )
    return report


# ---------------------------------------------------------------------------
# Disk cache for the reused teacher reference (computed ONCE, shared).
# ---------------------------------------------------------------------------
def _calib_fingerprint(calib_repeats: Sequence["torch.Tensor"]) -> str:
    h = hashlib.sha256()
    for calib_ids in calib_repeats:
        t = calib_ids.detach().to("cpu", dtype=torch.int64).contiguous()
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def _model_fingerprint(model_path: str) -> str:
    """Identify the checkpoint by its CONTENT LAYOUT, not just its total size.

    The pre-audit fingerprint was ``resolve()|total_weight_bytes``.  Two
    checkpoints with the same byte total — a re-quantised export, a repacked
    shard set, a base swapped in place at the same path — collided, so a stale
    teacher reference was silently reused against a DIFFERENT model and every
    downstream KL was measured against the wrong teacher.  Hash the index.json
    CONTENT plus each shard's (name, size, mtime_ns): cheap (stat only, no data
    read) and sensitive to any repack or in-place swap.
    """
    p = Path(model_path)
    h = hashlib.sha256()
    h.update(str(p.resolve()).encode())
    saw_index = False
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        f = p / name
        if f.is_file():
            h.update(name.encode())
            h.update(f.read_bytes())
            saw_index = True
            break
    shards = sorted(p.glob("*.safetensors")) or sorted(p.glob("*.bin"))
    for s in shards:
        try:
            st = s.stat()
        except OSError:  # noqa: PERF203 — a vanished shard must change the key
            h.update(f"{s.name}|missing".encode())
            continue
        h.update(f"{s.name}|{st.st_size}|{st.st_mtime_ns}".encode())
    if not saw_index and not shards:
        # Nothing enumerable (a staged/streamed path): fall back to the old
        # total-bytes signal rather than fingerprinting nothing at all.
        from prismaquant.memory_preflight import _model_weight_bytes_on_disk

        h.update(str(_model_weight_bytes_on_disk(str(model_path))).encode())
    return h.hexdigest()[:16]


def _dtype_tag(dtype) -> str:
    return str(dtype).replace("torch.", "") if dtype is not None else "na"


def streaming_teacher_cache_key(
    model_path: str,
    calib_repeats: Sequence["torch.Tensor"],
    *,
    kl_scope: str,
    dtype=None,
) -> str:
    """Cache key for the reusable teacher reference.

    ``dtype`` is PART OF THE KEY: a bf16 and an fp32 teacher produce different
    log-probs from the same weights and the same calib, and the pre-audit key
    could not tell them apart — a bf16 run would happily reuse an fp32 cache
    (and vice versa) and report the difference as a quantisation effect.
    """
    return (
        f"teacher_ref_{_model_fingerprint(model_path)}_"
        f"{_calib_fingerprint(calib_repeats)}_{kl_scope}_{_dtype_tag(dtype)}"
    )


def _save_ref_repeats(path: Path, ref_repeats: list[list["torch.Tensor"]],
                      *, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Flatten to a single safetensors with an index; log-probs are fp32.
    from safetensors.torch import save_file
    flat: dict[str, torch.Tensor] = {}
    index: list[list[str]] = []
    for r, windows in enumerate(ref_repeats):
        keys = []
        for w, t in enumerate(windows):
            k = f"r{r}_w{w}"
            flat[k] = t.detach().to("cpu", torch.float32).contiguous()
            keys.append(k)
        index.append(keys)
    save_file(flat, str(path))
    path.with_suffix(".index.json").write_text(
        json.dumps({"index": index, "meta": meta}, indent=2))


def _load_ref_repeats(path: Path) -> list[list["torch.Tensor"]]:
    from safetensors import safe_open
    idx = json.loads(path.with_suffix(".index.json").read_text())["index"]
    out: list[list[torch.Tensor]] = []
    with safe_open(str(path), framework="pt") as f:
        for keys in idx:
            out.append([f.get_tensor(k) for k in keys])
    return out


def _cache_meta(path: Path) -> dict:
    try:
        return json.loads(path.with_suffix(".index.json").read_text()).get("meta", {})
    except Exception:  # noqa: BLE001 — an unreadable sidecar is a mismatch
        return {}


def _validate_cache_meta(meta: dict, *, want: dict, cache_file: Path) -> None:
    """Refuse a cached teacher reference that was not computed for THIS request.

    The auto-named cache path encodes model/calib/scope/dtype in its FILENAME,
    so a mismatch cannot occur there.  An EXPLICIT ``--streaming-teacher-cache
    ref.safetensors`` bypasses the key entirely: pre-audit, the file was reused
    if it merely existed, so pointing two different models (or two different
    calibs, or two kl_scopes) at one path silently measured every candidate
    against the wrong teacher and reported it as a quantisation result (audit
    pass A, finding 10b).  The stored meta now carries the calib fingerprint
    too, and every field is checked.
    """
    bad = []
    for k, v in want.items():
        got = meta.get(k)
        if got is None:
            bad.append(f"{k}: MISSING from the cache (written by an older "
                       f"build); expected {v!r}")
        elif str(got) != str(v):
            bad.append(f"{k}: cached {got!r} != requested {v!r}")
    if bad:
        raise ValueError(
            f"streaming teacher cache {cache_file} does not match this request:"
            + "".join(f"\n  - {b}" for b in bad)
            + "\nDelete it, or point --streaming-teacher-cache at a DIRECTORY "
              "so each (model, calib, scope, dtype) gets its own keyed file."
        )


# ---------------------------------------------------------------------------
# The streaming teacher forward.
# ---------------------------------------------------------------------------
class StreamingTeacher:
    """A memory-bounded BF16 teacher: head resident, decoder layers streamed.

    Wraps ``streaming_model._build_streaming_context`` (the #35 skeleton-on-meta
    plumbing) and drives the exact ``incremental_probe`` phase-1 forward
    (embed -> position embeddings -> per-layer ``_call_layer`` -> final norm ->
    ``lm_head``), returning per-window fp32 log-probs identical to
    ``build_rtn_cache.cache_reference_log_probs`` on a resident model.
    """

    def __init__(self, ctx, *, device, dtype, log_prefix="[streaming-teacher]"):
        self.ctx = ctx
        self.device = device
        self.dtype = dtype
        self.log_prefix = log_prefix

    @classmethod
    def build(
        cls,
        model_path: str,
        *,
        device: "torch.device",
        dtype: "torch.dtype",
        offload_folder: str,
        prefetch_workers=None,
        log_prefix: str = "[streaming-teacher]",
    ) -> "StreamingTeacher":
        from prismaquant.streaming_model import _build_streaming_context

        ctx = _build_streaming_context(
            model_path,
            device=device,
            dtype=dtype,
            offload_folder=offload_folder,
            prefetch_workers=prefetch_workers,
            log_prefix=log_prefix,
        )
        return cls(ctx, device=device, dtype=dtype, log_prefix=log_prefix)

    @torch.no_grad()
    def window_log_probs(
        self,
        calib_ids: "torch.Tensor",
        *,
        kl_scope: str = "full_sequence",
        head_chunk_tokens: int = 256,
        activation_offload_dir: str | None = None,
    ) -> list["torch.Tensor"]:
        """Return per-window fp32 log-probs for ``calib_ids`` [N, T].

        WHOLE-BATCH-PER-LAYER ordering (the #38 requirement): each decoder layer
        is loaded from disk ONCE and forwarded over the ENTIRE calib batch
        ``[N, T, H]`` before advancing — so a USB-resident base is read
        sequentially one layer at a time, not re-read per window. The running
        hidden ``[N, T, H]`` is the only cross-layer resident tensor (optionally
        memmap-offloaded between layers via ``activation_offload_dir``).

        ``kl_scope='last_token'`` returns ``[1, 1, V]`` per window (small on
        disk); ``'full_sequence'`` returns ``[1, T, V]`` per window (the default
        selection scope, but the aggregate cache is large — the caller sizes it).
        The head is applied per-window + chunked over tokens so the fp32 logits
        transient stays ``[1, chunk_T, V]``.
        """
        if kl_scope not in {"last_token", "full_sequence"}:
            raise ValueError(f"kl_scope must be last_token|full_sequence, got {kl_scope!r}")
        from prismaquant.layer_streaming import (
            _call_layer,
            _compute_attention_mask,
            _compute_position_embeddings,
            _get_final_norm,
        )
        from prismaquant.model_profiles import profile_from_model as _profile_from_model

        ctx = self.ctx
        model = ctx.model
        base_model = ctx.base_model
        layers = ctx.layers
        num_layers = ctx.num_layers
        device = self.device
        dtype = self.dtype
        profile = _profile_from_model(base_model)

        prefetch_depth = 3
        try:
            prefetch_depth = int(ctx.suggest_prefetch_lookahead())
        except Exception:  # noqa: BLE001
            pass

        ids = calib_ids.to(device)                       # [N, T]
        n_windows, seqlen = int(ids.size(0)), int(ids.size(1))
        position_ids = torch.arange(seqlen, device=device).unsqueeze(0)
        hidden = base_model.embed_tokens(ids).to(dtype)  # [N, T, H]
        position_embeddings = _compute_position_embeddings(
            base_model, hidden, position_ids)
        causal_mask = _compute_attention_mask(base_model, hidden, position_ids)
        hidden = profile.expand_hidden_for_layers(hidden, base_model)
        pass_state = profile.new_forward_pass_state()

        # Activation offload for the [N, T, H] running state (mirrors the
        # probe's PROBE_ACT_MEMMAP): only when it exceeds the size threshold.
        offload = None
        if activation_offload_dir is not None:
            _min_gb = float(os.environ.get(
                "STREAMING_TEACHER_ACT_MEMMAP_MIN_GB", "8"))
            _act_bytes = hidden.element_size() * hidden.nelement()
            if _act_bytes > _min_gb * GiB:
                offload = ActivationOffload(
                    str(Path(activation_offload_dir) / "teacher_running_acts.memmap"),
                    tuple(hidden.shape), hidden.dtype)

        for d in range(prefetch_depth):
            ctx.schedule_prefetch(d)

        def _load_and_install(L):
            src = ctx.install(L)
            ctx.schedule_prefetch(L + prefetch_depth)
            return src

        def _forward(L, h):
            h = h.to(device)
            return _call_layer(
                layers[L], h,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask,
                position_ids=position_ids,
                **profile.extra_layer_kwargs(input_ids=ids),
                **pass_state,
            )

        hidden = stream_layer_loop(
            hidden, num_layers,
            load_and_install=_load_and_install,
            forward_layer=_forward,
            unload=ctx.unload,
            activation_offload=offload,
        )
        if offload is not None:
            hidden = hidden.to(device)

        final_hidden = profile.collapse_hidden_after_layers(hidden, base_model)
        norm_out = _get_final_norm(base_model)(final_hidden)  # [N, T, H]
        if offload is not None:
            offload.close()

        # Apply the head per-window (+ token-chunked for full_sequence) to bound
        # the fp32 logits transient to [1, chunk_T, V].
        #
        # EVERY RESULT IS MOVED TO CPU AS IT IS PRODUCED (audit pass A, finding
        # 10a).  Pre-audit the whole [N, T, V] fp32 aggregate accumulated ON THE
        # DEVICE while the loop ran — ~14.8 GiB at 32x1024 with V=120832, larger
        # than the entire peak bound the preflight had just certified, and
        # invisible to it.  Chunk parts are moved before the `cat` so the
        # per-window transient stays [1, chunk_T, V].  This also makes the
        # fresh-compute path return CPU tensors exactly like `_load_ref_repeats`
        # does, so downstream consumers see one device convention instead of
        # two (a cached run and a fresh run behaved differently).
        results: list[torch.Tensor] = []
        for n in range(n_windows):
            row = norm_out[n:n + 1]
            if kl_scope == "last_token":
                logits = model.lm_head(row[:, -1:, :]).float()
                results.append(F.log_softmax(logits, dim=-1).to("cpu"))
            else:
                parts = []
                for start in range(0, seqlen, head_chunk_tokens):
                    end = min(start + head_chunk_tokens, seqlen)
                    preds = model.lm_head(row[:, start:end, :]).float()
                    parts.append(F.log_softmax(preds, dim=-1).to("cpu"))
                    del preds
                results.append(torch.cat(parts, dim=1))
                del parts
        return results

    def shutdown(self) -> None:
        try:
            self.ctx.shutdown()
        except Exception:  # noqa: BLE001
            pass


def compute_streaming_teacher_ref_log_probs(
    model_path: str,
    calib_repeats: Sequence["torch.Tensor"],
    *,
    device: "torch.device",
    dtype: "torch.dtype",
    kl_scope: str,
    cache_path: str | Path | None,
    offload_folder: str,
    prefetch_workers=None,
    head_chunk_tokens: int = 256,
    activation_offload_dir: str | None = None,
    log_prefix: str = "[streaming-teacher]",
) -> list[list["torch.Tensor"]]:
    """Top-level entry: return ``ref_log_prob_repeats`` (list-per-repeat of
    list-per-window fp32 log-probs) computed via the streaming teacher, cached
    to ``cache_path`` and reused verbatim on subsequent calls.

    The return shape is byte-for-byte compatible with
    ``[cache_reference_log_probs(model, calib_ids, ...) for calib_ids in calib_repeats]``
    so ``validate_assignments_kl``'s downstream ``measure_assignment_kl`` /
    ``_measure_inplace_assignment_kl`` consume it unchanged.
    """
    want_meta = {
        "model_fingerprint": _model_fingerprint(model_path),
        "calib_fingerprint": _calib_fingerprint(calib_repeats),
        "kl_scope": kl_scope,
        "dtype": _dtype_tag(dtype),
    }
    cache_file = None
    if cache_path is not None:
        key = streaming_teacher_cache_key(model_path, calib_repeats,
                                          kl_scope=kl_scope, dtype=dtype)
        cp = Path(cache_path)
        cache_file = cp if cp.suffix == ".safetensors" else cp / f"{key}.safetensors"
        if cache_file.is_file() and cache_file.with_suffix(".index.json").is_file():
            # Validate before reuse -- an explicit .safetensors path carries no
            # key in its name (finding 10b).
            _validate_cache_meta(_cache_meta(cache_file), want=want_meta,
                                 cache_file=cache_file)
            print(f"{log_prefix} reusing cached teacher reference {cache_file}",
                  flush=True)
            return _load_ref_repeats(cache_file)

    teacher = StreamingTeacher.build(
        model_path, device=device, dtype=dtype, offload_folder=offload_folder,
        prefetch_workers=prefetch_workers, log_prefix=log_prefix)
    try:
        ref_repeats: list[list[torch.Tensor]] = []
        for ri, calib_ids in enumerate(calib_repeats):
            print(f"{log_prefix} computing teacher reference repeat "
                  f"{ri + 1}/{len(calib_repeats)} "
                  f"(N={calib_ids.size(0)} T={calib_ids.size(1)} scope={kl_scope})",
                  flush=True)
            ref_repeats.append(teacher.window_log_probs(
                calib_ids, kl_scope=kl_scope, head_chunk_tokens=head_chunk_tokens,
                activation_offload_dir=activation_offload_dir))
    finally:
        teacher.shutdown()

    if cache_file is not None:
        _save_ref_repeats(
            cache_file, ref_repeats,
            meta={
                "model_path": str(model_path),
                "n_repeats": len(calib_repeats),
                # identity fields checked on every reuse (finding 10b)
                **want_meta,
            },
        )
        print(f"{log_prefix} cached teacher reference -> {cache_file}", flush=True)
    return ref_repeats


# ---------------------------------------------------------------------------
# Gap #2: bounded-DISK render cache with LRU-by-layer eviction.
# ---------------------------------------------------------------------------
class RenderCacheDiskLRU:
    """Bound the on-DISK rendered-student cache under ``--render-cache-budget-gb``.

    At 35B the rendered-student shards were ~60-93 GB on disk; at 295B they
    project to several hundred GB, so the render cache must stream-and-evict.
    This tracks rendered shard files by their owning decoder-layer index and,
    whenever the tracked total exceeds the byte budget, evicts (deletes) the
    least-recently-used layer's shards.  A candidate that later needs an evicted
    layer re-renders it (compute-for-disk trade) — correctness is preserved
    because eviction only removes reproducible render artifacts, never source.

    This is the DISK analogue of ``production_weight_cache``'s ``enable_lru``
    (which bounds RAM ~12 GiB on the unified pool); the two knobs are
    independent — this one never touches the RAM budget.
    """

    def __init__(self, cache_dir: str | Path, budget_gb: float,
                 *, log_prefix: str = "[render-cache-lru]"):
        self.cache_dir = Path(cache_dir)
        self.budget_bytes = int(float(budget_gb) * GiB)
        self.log_prefix = log_prefix
        # layer_idx -> {"files": set[Path], "bytes": int, "seq": int}
        self._layers: dict[int, dict] = {}
        self._seq = 0
        self.evictions = 0
        self.evicted_bytes = 0

    def _bytes(self) -> int:
        return sum(e["bytes"] for e in self._layers.values())

    def touch(self, layer_idx: int, files: Sequence[str | Path]) -> None:
        """Record that ``layer_idx``'s render produced ``files`` (mark MRU).

        The tracked set is the UNION of everything this layer has produced, not
        just the most recent call (audit pass A, finding 10h).  A layer is
        rendered in pieces — one call per shard / per format — and the
        pre-audit ``entry["files"] = set(paths)`` REPLACED the set on every
        call, so only the last shard stayed tracked: the earlier shards were
        dropped from both the byte total (the budget under-counted, so eviction
        fired late or never) and from the eviction file list (so when the layer
        was finally evicted its earlier shards were never deleted — a permanent
        disk leak, which is the exact failure this class exists to prevent).
        Bytes are recomputed over the whole union from stat().
        """
        paths = {Path(f) for f in files}
        self._seq += 1
        entry = self._layers.get(layer_idx, {"files": set(), "bytes": 0})
        entry["files"] = set(entry["files"]) | paths
        total = 0
        for f in entry["files"]:
            try:
                total += f.stat().st_size
            except OSError:
                pass
        entry["bytes"] = total
        entry["seq"] = self._seq
        self._layers[layer_idx] = entry

    def enforce(self, *, protect: Sequence[int] = ()) -> int:
        """Evict LRU layers until under budget.  Never evicts a layer in
        ``protect`` (e.g. the layer currently being consumed).  Returns bytes
        freed this call."""
        if self.budget_bytes <= 0:
            return 0
        protect_set = set(protect)
        freed = 0
        while self._bytes() > self.budget_bytes:
            candidates = [
                (e["seq"], L) for L, e in self._layers.items()
                if L not in protect_set and e["files"]
            ]
            if not candidates:
                break
            candidates.sort()
            _, victim = candidates[0]
            entry = self._layers.pop(victim)
            for f in entry["files"]:
                try:
                    sz = f.stat().st_size
                    f.unlink()
                    freed += sz
                except OSError:
                    pass
            self.evictions += 1
            self.evicted_bytes += entry["bytes"]
            print(f"{self.log_prefix} evicted layer {victim} "
                  f"({entry['bytes'] / GiB:.2f} GiB); "
                  f"total now {self._bytes() / GiB:.1f}/"
                  f"{self.budget_bytes / GiB:.0f} GiB", flush=True)
        return freed

    def summary(self) -> dict:
        return {
            "budget_gb": self.budget_bytes / GiB,
            "resident_gb": self._bytes() / GiB,
            "tracked_layers": len(self._layers),
            "evictions": self.evictions,
            "evicted_gb": self.evicted_bytes / GiB,
        }
