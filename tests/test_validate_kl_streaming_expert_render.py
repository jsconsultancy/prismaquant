"""validate_assignments_kl renders packed-MoE experts via the STREAMING path.

Regression: on the 35B (40 experts modules) the KL step's M4 packed-expert
gap-fill ran the RESIDENT renderer — a full-model forward that captures an
activation reservoir for EVERY experts module at once — while the BF16 teacher
was also resident. On the GB10 unified pool (and under the 100 GiB container
cap) that OS-killed the run at expert 1/80 (post-mortem 2026-07-20). The fix
routes the render through ``fill_packed_expert_cache_entries`` with
``module_acts_override`` sourced from the probe activation cache, one module at
a time — the SAME memory-bounded path the streaming cache builder and the
export inline renderer already use.

This test drives the new ``_kl_streaming_expert_render`` helper on a tiny
packed-experts MoE and asserts the properties that make it safe and correct:

  * it performs NO whole-model forward (the memory win) — proven by patching
    ``model.forward`` to raise and requiring the render to still succeed;
  * every non-BF16 packed-expert tensor is rendered into the shared cache_dir,
    registered in the cache's weights, correctly shaped, finite, and covered;
  * it is idempotent — a second call renders nothing (resume-skip), which is
    exactly what lets the render be shared ONCE across all Pareto candidates.

Render-math parity (streaming == resident bytes) is covered by
``test_streaming_production_cache.py`` — this helper calls the identical
``fill_packed_expert_cache_entries(module_acts_override=...)``.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="packed-expert batched GPTQ render is GPU-or-bust",
)

# Reuse the proven tiny per-expert-source MoE + probe-shaped activation cache.
from test_streaming_production_cache import (  # noqa: E402
    NUM_EXPERTS,
    VOCAB,
    ToyModel,
    _dense_qnames,
    _write_act_cache,
)


def _load_shard(cache, cache_dir, key):
    from prismaquant.production_weight_cache import _cache_weight_filename

    value = cache.weights[key]
    path = cache_dir / (
        value if isinstance(value, str) else _cache_weight_filename(*key)
    )
    return torch.load(path, map_location="cpu", weights_only=False)


def test_kl_streaming_expert_render_no_forward_idempotent(tmp_path):
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.sensitivity_probe import _is_packed_experts_module
    from prismaquant.validate_assignments_kl import _kl_streaming_expert_render

    torch.manual_seed(20260721)
    device = torch.device("cuda")
    model = ToyModel().to(device=device, dtype=torch.bfloat16).eval()
    try:
        from prismaquant.model_profiles import profile_from_model
        profile = profile_from_model(model)
    except Exception:
        profile = None

    dense_qnames = _dense_qnames(model, profile)
    experts_qnames = [
        n for n, m in model.named_modules()
        if _is_packed_experts_module(m, profile)
    ]
    assert experts_qnames, "toy model must expose packed experts modules"

    calib_ids = torch.randint(0, VOCAB, (2, 8))
    act_dir = tmp_path / "act"
    act_dir.mkdir()
    _write_act_cache(model, calib_ids, dense_qnames, experts_qnames, act_dir,
                     device)

    cache_dir = tmp_path / "prod_cache"
    cache_dir.mkdir()
    cache = ProductionWeightCache(
        weights={},
        levers={"gptq": True, "static_act_order": True, "joint_scale_opt": True},
        activation_max_abs={},
        failed={},
        cache_dir=str(cache_dir),
        metadata={},
    )

    # Two Pareto candidates, both assigning the packed experts NVFP4 (the 35B
    # case). The UNION of missing (tensor, fmt) collapses to one set — the
    # render must happen exactly once and be shared.
    packed_tensors = []
    for eq in experts_qnames:
        packed_tensors.append(f"{eq}.gate_up_proj")
        packed_tensors.append(f"{eq}.down_proj")
    union_pairs = {(name, "NVFP4") for name in packed_tensors}

    # THE MEMORY PROOF: any whole-model forward must blow up. The streaming
    # render only touches per-module ops (router + expert matmuls via
    # derive_per_expert_activations), never model(...). The resident path would
    # call model(batch) in its activation collector and fail here.
    def _forbidden_forward(*a, **k):  # pragma: no cover - must never run
        raise AssertionError(
            "streaming expert render performed a whole-model forward — the "
            "resident capture the fix removes")

    orig_forward = model.forward
    model.forward = _forbidden_forward  # type: ignore[method-assign]
    try:
        coverage, n_rendered, missing = _kl_streaming_expert_render(
            cache, model, profile,
            union_pairs=union_pairs,
            activation_cache_dir=act_dir,
            cache_dir=str(cache_dir),
            max_rows_per_expert=2048,
            module_token_budget=1 << 20,
            render_mode="batched",
        )
    finally:
        model.forward = orig_forward  # type: ignore[method-assign]

    assert not missing, f"act cache should cover every experts module: {missing}"
    assert n_rendered == len(experts_qnames), (
        f"expected one render per experts module ({len(experts_qnames)}), "
        f"got {n_rendered}")

    # Every non-BF16 packed-expert tensor is now a shard in the shared cache_dir,
    # registered in the cache, correctly shaped and finite.
    for name in packed_tensors:
        key = (name, "NVFP4")
        assert key in cache.weights, f"{name}: not registered in cache.weights"
        w = _load_shard(cache, cache_dir, key)
        assert w.shape[0] == NUM_EXPERTS, f"{name}: expert dim {w.shape}"
        assert torch.isfinite(w.float()).all(), f"{name}: non-finite render"
    assert coverage, "coverage dict must be populated"

    # IDEMPOTENT / SHARED: a second render is a full no-op (resume-skip) — this
    # is what lets the union render be produced ONCE and loaded by every
    # candidate instead of re-rendered per candidate.
    coverage2, n_rendered2, missing2 = _kl_streaming_expert_render(
        cache, model, profile,
        union_pairs=union_pairs,
        activation_cache_dir=act_dir,
        cache_dir=str(cache_dir),
        max_rows_per_expert=2048,
        module_token_budget=1 << 20,
        render_mode="batched",
    )
    assert not missing2
    assert n_rendered2 == 0, (
        f"second render must be a resume-skip no-op, rendered {n_rendered2}")


def test_kl_expert_render_mode_selects_streaming_when_cache_present(tmp_path):
    """The preflight-mode selector reports `streaming` iff an activation cache
    dir exists, else `resident` (which the preflight refuses on large MoE)."""
    import argparse

    from prismaquant.validate_assignments_kl import (
        _kl_expert_render_mode,
        _resolve_kl_activation_cache_dir,
    )

    ns_none = argparse.Namespace(activation_cache_dir=None)
    assert _kl_expert_render_mode(ns_none) == "resident"
    assert _resolve_kl_activation_cache_dir(ns_none) is None

    missing = argparse.Namespace(activation_cache_dir=str(tmp_path / "nope"))
    assert _kl_expert_render_mode(missing) == "resident"

    act = tmp_path / "act"
    act.mkdir()
    ns_ok = argparse.Namespace(activation_cache_dir=str(act))
    assert _kl_expert_render_mode(ns_ok) == "streaming"
    assert _resolve_kl_activation_cache_dir(ns_ok) == act
