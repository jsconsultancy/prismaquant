#!/usr/bin/env python3
"""rope_streaming.py — config-driven rotary construction for streaming skeletons.

WHY THIS MODULE EXISTS
======================
PrismaQuant's streaming teacher builds the model skeleton on ``meta`` and then
materializes only the head + one decoder layer at a time.  Rotary embeddings
are **non-persistent buffers**: they are not in the checkpoint, so
``from_pretrained`` never writes them and they stay on ``meta`` (or, on some
transformers builds, land as an all-zero real tensor — the "inv_freq-zeroed"
episode of task #38, where a resident teacher silently applied *no rope at
all*).  ``streaming_model._init_rotary_inplace`` therefore has to recreate them.

Until now it recreated **default rope only**: it called the rotary's
``compute_default_rope_parameters`` unconditionally, ignoring
``rope_parameters['rope_type']``.  For any scaled rope that is silently wrong:

  * ``yarn`` / ``linear`` / ``llama3`` / ``longrope`` / ``dynamic`` get default
    frequencies **and** ``attention_scaling = 1.0`` (YaRN's attention factor is
    a multiplier on cos/sin — dropping it is a second, independent error);
  * ``partial_rotary_factor`` is honoured by the *scaled* init functions but
    NOT by most classes' ``compute_default_rope_parameters``, so the rebuilt
    ``inv_freq`` can even have the **wrong length** (e.g. a YaRN layer with
    ``partial_rotary_factor=0.5`` and ``head_dim=32`` wants 8 entries, the
    default path produces 16);
  * models that key rope **per layer type** (``config.rope_parameters`` is a
    dict of ``{layer_type: {...}}``, buffers named ``<lt>_inv_freq`` — Gemma3
    and poolside/Laguna-S-2.1) raise ``KeyError: None`` or, worse, get one
    layer type's rope applied to all layers.

DESIGN PRINCIPLE (learned the hard way)
=======================================
**Do not hand-reimplement rotary math.**  Every frequency here comes from
transformers' own code: ``ROPE_INIT_FUNCTIONS[rope_type]`` for scaled ropes and
the rotary *class's own* ``compute_default_rope_parameters`` staticmethod for
default rope (model classes override it — Qwen3.5/3.6-MoE's applies
``partial_rotary_factor``, Llama's does not — so the class must be asked, never
a copy of the formula).  The construction mirrors, buffer for buffer, what
``PreTrainedModel._init_weights`` does for ``*RotaryEmbedding`` modules and what
``Gemma3RotaryEmbedding.__init__`` does per layer type.  mRoPE needs no
frequency work at all: its interleaving lives in the rotary's ``forward``, and
``mrope_section`` is a plain python attribute set by ``__init__`` (which *does*
run under ``init_empty_weights``) — it only needs the right ``inv_freq``.

STANDALONE BY DESIGN
====================
This module imports **only torch and (lazily) transformers** and uses no
relative imports, so the CPU unit tests can load it straight from its file path
without importing ``prismaquant/__init__`` (which pulls ``compressed_tensors``,
absent on the source-only Windows box).

TRANSPORT ACROSS TRANSFORMERS VERSIONS
======================================
transformers v5 moved default-rope computation onto the rotary class and
dropped the ``"default"`` key from ``ROPE_INIT_FUNCTIONS``; v4 kept it there.
``resolve_rope_init_fn`` tries the registry first and the class second, so both
layouts work.  Config access goes through ``rope_parameters`` when present and
falls back to the legacy ``rope_scaling`` dict.
"""
from __future__ import annotations

from typing import Any, Callable

import torch

__all__ = [
    "ROTARY_ATTR_NAMES",
    "find_rotary_modules",
    "rotaries_by_layer_type",
    "build_position_embeddings",
    "rope_parameters_of",
    "rope_type_of",
    "rotary_layer_types",
    "resolve_rope_init_fn",
    "init_rotary_module",
    "describe_rope",
    "has_meta_buffers",
    "unusable_freq_buffers",
    "RopeInitError",
]


class RopeInitError(RuntimeError):
    """Raised when rotary buffers could not be rebuilt on the target device.

    Loud by construction: a silently-meta or silently-zero ``inv_freq`` means
    "no rope", which produces a plausible-looking but badly wrong teacher
    distribution (task #38).  Failing here is always better.
    """


# Attribute names under which architectures hang their rotary module(s).
# ``rotary_emb`` is the near-universal one; the ``*_local`` / ``*_sliding`` /
# ``swa_*`` variants are the two-module dialect (one rotary per attention type)
# used by Gemma2 and by poolside/Laguna-S-2.1 (``rotary_emb`` = YaRN full
# attention, ``swa_rotary_emb`` = default rope, sliding window 512).
ROTARY_ATTR_NAMES: tuple[str, ...] = (
    "rotary_emb",
    "rope",
    "rotary_embedding",
    "pos_emb",
    "rotary_emb_local",
    "rotary_emb_sliding",
    "local_rotary_emb",
    "sliding_rotary_emb",
    "swa_rotary_emb",
)

# Which attention layer type a secondary rotary module serves, for the
# two-module dialect.  Only consulted when a model exposes more than one
# rotary; single-rotary models never touch this table.
_ROTARY_ATTR_LAYER_TYPE: dict[str, str] = {
    "rotary_emb": "full_attention",
    "rope": "full_attention",
    "rotary_embedding": "full_attention",
    "pos_emb": "full_attention",
    "rotary_emb_local": "sliding_attention",
    "rotary_emb_sliding": "sliding_attention",
    "local_rotary_emb": "sliding_attention",
    "sliding_rotary_emb": "sliding_attention",
    "swa_rotary_emb": "sliding_attention",  # poolside/Laguna-S-2.1 (LG-B)
}

_DEFAULT_ROPE_TYPES = {None, "", "default"}


# ---------------------------------------------------------------------------
# transformers interop
# ---------------------------------------------------------------------------
def _rope_init_functions() -> dict:
    """transformers' central rope registry, or ``{}`` if unavailable."""
    try:
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        return dict(ROPE_INIT_FUNCTIONS)
    except Exception:  # noqa: BLE001 - transformers optional at import time
        return {}


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------
def find_rotary_modules(base_model) -> list[tuple[str, Any]]:
    """Return ``[(attr_name, module)]`` for every rotary hung off ``base_model``.

    Scans the known attribute names first (deterministic order), then any
    remaining *direct child* whose class name contains ``RotaryEmbedding``.
    Deliberately does NOT recurse: per-layer rotaries live inside decoder
    layers, which the streaming loader materializes (and evicts) per shard, and
    vision towers carry their own rotary that the text path never calls.
    """
    if base_model is None:
        return []
    out: list[tuple[str, Any]] = []
    seen: set[int] = set()
    for attr in ROTARY_ATTR_NAMES:
        mod = getattr(base_model, attr, None)
        if mod is None or id(mod) in seen:
            continue
        seen.add(id(mod))
        out.append((attr, mod))
    try:
        children = list(base_model.named_children())
    except Exception:  # noqa: BLE001 - not an nn.Module
        children = []
    for name, mod in children:
        if id(mod) in seen:
            continue
        if "RotaryEmbedding" in type(mod).__name__:
            seen.add(id(mod))
            out.append((name, mod))
    return out


def rotaries_by_layer_type(base_model) -> dict[str, Any]:
    """Map ``layer_type -> rotary module`` for the *multi-module* rope dialect.

    Returns ``{}`` for the overwhelmingly common single-rotary case (so callers
    keep their existing code path byte-for-byte) and for multi-module layouts
    whose attribute names carry no layer-type meaning.
    """
    found = find_rotary_modules(base_model)
    if len(found) < 2:
        return {}
    mapping: dict[str, Any] = {}
    for name, mod in found:
        lt = _ROTARY_ATTR_LAYER_TYPE.get(name)
        if lt is None or lt in mapping:
            return {}
        mapping[lt] = mod
    cfg_types = set(getattr(getattr(base_model, "config", None), "layer_types", ()) or ())
    if cfg_types and not set(mapping).issubset(cfg_types):
        return {}
    return mapping


# ---------------------------------------------------------------------------
# config reading
# ---------------------------------------------------------------------------
def rope_parameters_of(cfg, layer_type: str | None = None) -> dict:
    """The rope-parameter dict for ``layer_type`` (or the global one).

    Handles both the v5 ``config.rope_parameters`` field and the legacy
    ``config.rope_scaling`` dict, and both the flat and the per-layer-type
    nesting.  Returns ``{}`` when the config carries no rope parameters.
    """
    params = getattr(cfg, "rope_parameters", None)
    if params is None:
        params = getattr(cfg, "rope_scaling", None)
    if not isinstance(params, dict):
        return {}
    if layer_type is not None:
        nested = params.get(layer_type)
        return nested if isinstance(nested, dict) else {}
    return params


def rotary_layer_types(rotary, cfg) -> tuple[str, ...]:
    """Layer types this rotary keys its frequencies by; ``()`` if single-rope.

    A rotary is multi-layer-type when it advertises ``layer_types`` AND the
    config's rope parameters are nested under those same keys (the Gemma3 /
    Laguna shape).  DeepSeek-V4-style rotaries that expose ``layer_types`` but
    share one rope across all of them do not match, and correctly fall through
    to the single-rope path.
    """
    declared = getattr(rotary, "layer_types", None)
    if not declared:
        declared = getattr(cfg, "layer_types", None)
    if not declared:
        return ()
    try:
        types = tuple(dict.fromkeys(declared))  # de-dup, stable order
    except TypeError:
        return ()
    params = getattr(cfg, "rope_parameters", None)
    if params is None:
        params = getattr(cfg, "rope_scaling", None)
    if not isinstance(params, dict):
        return ()
    keyed = [lt for lt in types if isinstance(params.get(lt), dict)]
    if not keyed:
        return ()
    return tuple(keyed)


def rope_type_of(rotary, cfg, layer_type: str | None = None) -> str:
    """The rope type in force, preferring what the rotary itself recorded.

    Every HF rotary ``__init__`` stores ``self.rope_type`` (a str, or a
    ``{layer_type: str}`` dict for the multi-type classes).  That runs even on a
    meta skeleton, so it is the most faithful source; the config is the
    fallback for custom classes that do not set it.
    """
    recorded = getattr(rotary, "rope_type", None)
    if isinstance(recorded, dict):
        if layer_type is not None and isinstance(recorded.get(layer_type), str):
            return recorded[layer_type]
    elif isinstance(recorded, str) and recorded:
        return recorded
    params = rope_parameters_of(cfg, layer_type)
    rope_type = params.get("rope_type") or params.get("type")
    return rope_type or "default"


def describe_rope(rotary, cfg) -> dict:
    """A small JSON-able summary of the rope configuration, for logging."""
    layer_types = rotary_layer_types(rotary, cfg)
    if layer_types:
        return {
            "shape": "per_layer_type",
            "layer_types": {
                lt: {
                    "rope_type": rope_type_of(rotary, cfg, lt),
                    "rope_theta": rope_parameters_of(cfg, lt).get("rope_theta"),
                    "partial_rotary_factor": rope_parameters_of(cfg, lt).get(
                        "partial_rotary_factor", 1.0),
                }
                for lt in layer_types
            },
        }
    params = rope_parameters_of(cfg)
    return {
        "shape": "single",
        "rope_type": rope_type_of(rotary, cfg),
        "rope_theta": params.get("rope_theta"),
        "partial_rotary_factor": params.get("partial_rotary_factor", 1.0),
        "mrope_section": getattr(rotary, "mrope_section", None)
        or params.get("mrope_section"),
    }


# ---------------------------------------------------------------------------
# init-function resolution
# ---------------------------------------------------------------------------
def resolve_rope_init_fn(rotary, rope_type: str) -> Callable | None:
    """The transformers callable that computes ``inv_freq`` for ``rope_type``.

    Order matters and mirrors ``PreTrainedModel._init_weights``:

      1. non-default types come from ``ROPE_INIT_FUNCTIONS`` (yarn, linear,
         dynamic, llama3, longrope, ... — whatever the installed transformers
         registers, so new types are picked up for free);
      2. default rope comes from **the rotary class's own**
         ``compute_default_rope_parameters`` — model classes override it
         (Qwen3.5/3.6-MoE applies ``partial_rotary_factor`` there, Llama does
         not), so asking the class is the only correct answer;
      3. an unknown/registry-missing type (a v4 build where ``"default"`` still
         lives in the registry, or a custom ``trust_remote_code`` rope type)
         falls back to the registry entry if present, else ``None`` — the
         caller then re-runs the class's ``__init__``, which is by definition
         the model's own construction.
    """
    registry = _rope_init_functions()
    if rope_type not in _DEFAULT_ROPE_TYPES:
        fn = registry.get(rope_type)
        if fn is not None:
            return fn
    fn = getattr(rotary, "compute_default_rope_parameters", None)
    if fn is not None and rope_type in _DEFAULT_ROPE_TYPES:
        return fn
    if rope_type in _DEFAULT_ROPE_TYPES and "default" in registry:
        return registry["default"]  # transformers v4 layout
    return None


def _call_init_fn(fn, cfg, device, layer_type: str | None):
    """Call a rope-init function, tolerating the ``layer_type`` kwarg gap.

    v5 init functions take ``(config, device, seq_len=None, layer_type=None)``;
    single-type class staticmethods (and v4 functions) do not accept
    ``layer_type``.
    """
    if layer_type is None:
        return fn(cfg, device)
    try:
        return fn(cfg, device, layer_type=layer_type)
    except TypeError:
        return fn(cfg, device)


# ---------------------------------------------------------------------------
# buffer (re)construction
# ---------------------------------------------------------------------------
def has_meta_buffers(module) -> bool:
    """True if any buffer of ``module`` is still on the ``meta`` device."""
    try:
        buffers = list(module.buffers(recurse=True))
    except Exception:  # noqa: BLE001
        return False
    return any(b is not None and b.is_meta for b in buffers)


def _register(rotary, name: str, tensor: torch.Tensor, device) -> None:
    rotary.register_buffer(
        name, tensor.to(dtype=torch.float32, device=device), persistent=False)


def _init_single_rope(rotary, cfg, device) -> str:
    """Rebuild ``inv_freq`` / ``original_inv_freq`` / ``attention_scaling``.

    This is the path plain-rope models take (Qwen3 / MiniMax / DSv3 / HY3), and
    for ``rope_type='default'`` it is line-for-line the pre-existing behaviour —
    the trunc-HY3 Gate-A result is reproduced bit-for-bit.  mRoPE models also
    land here: their ``mrope_section`` interleaving is applied in the rotary's
    ``forward``, so a correct ``inv_freq`` is all they need.
    """
    rope_type = rope_type_of(rotary, cfg)
    fn = resolve_rope_init_fn(rotary, rope_type)
    if fn is None:
        return ""
    inv_freq, attention_scaling = _call_init_fn(fn, cfg, device, None)
    _register(rotary, "inv_freq", inv_freq, device)
    if hasattr(rotary, "original_inv_freq"):
        _register(rotary, "original_inv_freq", inv_freq.clone(), device)
    rotary.attention_scaling = attention_scaling
    return f"single:{rope_type}"


def _init_per_layer_type_rope(rotary, cfg, device,
                              layer_types: tuple[str, ...]) -> str:
    """Rebuild ``<lt>_inv_freq`` / ``<lt>_original_inv_freq`` per layer type.

    Mirrors ``Gemma3RotaryEmbedding.__init__``.  This is the poolside/Laguna
    shape: one rotary module holding a YaRN + partial-rotary frequency set for
    the full-attention layers and a default full-rotary set for the
    sliding-window layers, selected at forward time by ``layer_type``.
    """
    done: list[str] = []
    rope_types = getattr(rotary, "rope_type", None)
    if not isinstance(rope_types, dict):
        rope_types = {}
    for lt in layer_types:
        params = rope_parameters_of(cfg, lt)
        if not params:
            continue  # e.g. an explicit NoPE layer type
        rope_type = rope_type_of(rotary, cfg, lt)
        fn = resolve_rope_init_fn(rotary, rope_type)
        if fn is None:
            return ""
        inv_freq, attention_scaling = _call_init_fn(fn, cfg, device, lt)
        _register(rotary, f"{lt}_inv_freq", inv_freq, device)
        _register(rotary, f"{lt}_original_inv_freq", inv_freq.clone(), device)
        setattr(rotary, f"{lt}_attention_scaling", attention_scaling)
        rope_types.setdefault(lt, rope_type)
        done.append(f"{lt}={rope_type}")
    if not done:
        return ""
    if rope_types:
        rotary.rope_type = rope_types
    return "per_layer_type:" + ",".join(done)


def _reinit_via_class(rotary, cfg, device) -> bool:
    """Last resort: re-run the rotary class's own ``__init__`` on ``device``.

    The most faithful reconstruction possible — it *is* the model's code — but
    it is a blunt instrument (``nn.Module.__init__`` resets the module's buffer
    and submodule dicts), so it is reserved for rope shapes this module cannot
    resolve from the config: custom ``trust_remote_code`` rope types, or
    classes that build buffers no registry knows about.  Same trick
    ``Gemma4Profile.init_rotaries`` has used since refactor #32.
    """
    try:
        type(rotary).__init__(rotary, cfg, device=device)
    except Exception:  # noqa: BLE001 - signature/shape mismatch
        try:
            type(rotary).__init__(rotary, cfg)
        except Exception:  # noqa: BLE001
            return False
        _move_buffers_to(rotary, device)
    return not unusable_freq_buffers(rotary, device)


def _move_buffers_to(rotary, device) -> None:
    for name, buf in list(rotary.named_buffers(recurse=False)):
        if buf is not None and not buf.is_meta:
            rotary.register_buffer(name, buf.to(device), persistent=False)


def init_rotary_module(rotary, cfg, device, dtype=None, *,
                       strict: bool = True) -> str:
    """Populate one rotary module's frequency buffers on ``device``.

    Returns a short mode string describing which construction was used
    (``"single:default"``, ``"single:yarn"``, ``"per_layer_type:..."``,
    ``"class_init"``, ``"reset_rope_cache"``, ``"noop"``) — logged by the
    streaming loader and asserted by the unit tests so a config silently
    changing lanes is visible.

    Raises :class:`RopeInitError` when ``strict`` and any frequency buffer is
    left unusable (meta / wrong device / all-zero — see
    :func:`unusable_freq_buffers`).  A quiet failure here is the exact shape of
    the bug that cost task #38 a week.
    """
    del dtype  # frequencies are always fp32; kept for call-site compatibility
    if rotary is None:
        return "noop"
    if cfg is None:
        cfg = getattr(rotary, "config", None)
    if cfg is None:
        if strict and has_meta_buffers(rotary):
            raise RopeInitError(
                f"{type(rotary).__name__} has meta buffers but no config to "
                "rebuild them from")
        return "noop"

    # Some architectures own the whole job (`reset_rope_cache` rebuilds every
    # cached buffer, not just inv_freq). Honour it first — pre-existing
    # behaviour, unchanged.
    if hasattr(rotary, "reset_rope_cache"):
        rotary.reset_rope_cache(device)
        mode = "reset_rope_cache"
    else:
        layer_types = rotary_layer_types(rotary, cfg)
        if layer_types:
            mode = _init_per_layer_type_rope(rotary, cfg, device, layer_types)
        else:
            mode = _init_single_rope(rotary, cfg, device)

    # Anything left unusable (unresolved rope type, a buffer this module does
    # not know the name of, a stale meta/zero tensor) gets one last shot at the
    # model's own construction before we give up loudly.
    if not mode or unusable_freq_buffers(rotary, device):
        if _reinit_via_class(rotary, cfg, device):
            mode = f"{mode}+class_init" if mode else "class_init"

    unusable = unusable_freq_buffers(rotary, device)
    if strict and unusable:
        raise RopeInitError(
            f"rotary {type(rotary).__name__} still has unusable frequency "
            f"buffers after init (mode={mode or 'unresolved'!r}, "
            f"rope={describe_rope(rotary, cfg)}): {unusable}"
        )
    return mode or "noop"


def build_position_embeddings(base_model, hidden, position_ids):
    """`{layer_type: (cos, sin)}` for the *multi-module* rope dialect, else None.

    Returns ``None`` — meaning "not my case, use your existing path" — for
    single-rotary models and for the single-module-multi-layer-type dialect
    (which the caller already handles via ``rotary(x, pos, layer_type=...)``).
    That keeps the plain-rope streaming lane byte-for-byte unchanged while
    giving hybrid models whose modeling code hangs one rotary per attention
    type (Gemma2's ``rotary_emb`` + ``rotary_emb_local``, and any custom
    `trust_remote_code` hybrid that copies it) a correct per-layer rope instead
    of silently applying the first rotary's frequencies to every layer.
    """
    by_type = rotaries_by_layer_type(base_model)
    if not by_type:
        return None
    with torch.no_grad():
        return {lt: tuple(rot(hidden, position_ids))
                for lt, rot in by_type.items()}


def unusable_freq_buffers(rotary, device) -> list[str]:
    """Names of ``inv_freq`` buffers that would give a WRONG rope, if any.

    Post-condition check for :func:`init_rotary_module`.  Three ways a rotary
    can be silently wrong after a skeleton build, all of which have actually
    happened:

      * still on ``meta`` — the forward faults, or (worse) a later ``.to()``
        materializes garbage;
      * on a different device than the forward will run on;
      * **all zero** — the exact #38 failure: some transformers builds leave the
        non-persistent buffer zeroed, which applies NO rope and yields a
        plausible-looking but badly wrong distribution.  A real ``inv_freq``
        always starts at 1.0.
    """
    bad: list[str] = []
    try:
        want = torch.device(device).type
        buffers = list(rotary.named_buffers())
    except Exception:  # noqa: BLE001
        return bad
    for name, buf in buffers:
        if buf is None or "inv_freq" not in name:
            continue
        if buf.is_meta:
            bad.append(f"{name}:meta")
        elif buf.device.type != want:
            bad.append(f"{name}:on-{buf.device.type}-not-{want}")
        elif buf.numel() and not bool(buf.any()):
            bad.append(f"{name}:all-zero")
    return bad
