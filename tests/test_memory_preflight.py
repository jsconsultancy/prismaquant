"""Tests for the full-load RAM preflight.

Regression context: build_production_cache materializes the entire model
via from_pretrained; a 72 GB BF16 35B source was OOM-killed at 82% of
weight load on a 121 GB unified-memory host (2026-06-12).  The preflight
must turn that into an immediate, actionable error — and must never block
a load that genuinely fits.
"""
from __future__ import annotations

import pytest

from prismaquant import memory_preflight as mp


GiB = mp.GiB


def _fake_model_dir(tmp_path, n_shards: int, shard_bytes: int):
    d = tmp_path / "model"
    d.mkdir()
    for i in range(n_shards):
        f = d / f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        with open(f, "wb") as fh:
            fh.truncate(shard_bytes)  # sparse — no real disk usage
    return d


def test_estimate_includes_overhead(tmp_path):
    d = _fake_model_dir(tmp_path, n_shards=4, shard_bytes=GiB)
    est = mp.estimate_full_load_bytes(str(d))
    assert est > 4 * GiB, "estimate must exceed raw weight bytes"
    assert est == int(4 * GiB * (1 + mp.LOAD_OVERHEAD_FRACTION)) + mp.LOAD_OVERHEAD_FLAT_BYTES


def test_fits_passes_and_reports(tmp_path, monkeypatch):
    d = _fake_model_dir(tmp_path, 2, GiB)
    monkeypatch.setattr(mp, "available_ram_bytes", lambda: 100 * GiB)
    report = mp.check_full_load(str(d), stage="unit-test")
    assert report["fits"] is True and report["skipped"] is False


def test_over_budget_raises_actionable_error(tmp_path, monkeypatch):
    # 72 GiB of weights, 30 GiB available: the production failure shape.
    d = _fake_model_dir(tmp_path, 8, 9 * GiB)
    monkeypatch.setattr(mp, "available_ram_bytes", lambda: 30 * GiB)
    monkeypatch.delenv(mp.SKIP_ENV, raising=False)
    with pytest.raises(mp.MemoryPreflightError) as exc:
        mp.check_full_load(str(d), stage="build_production_cache")
    msg = str(exc.value)
    assert "build_production_cache" in msg
    assert "GiB" in msg
    assert "COST_MODE=local" in msg, "error must name a remediation"
    assert mp.SKIP_ENV in msg, "error must name the escape hatch"


def test_skip_env_bypasses(tmp_path, monkeypatch):
    d = _fake_model_dir(tmp_path, 8, 9 * GiB)
    monkeypatch.setattr(mp, "available_ram_bytes", lambda: 1 * GiB)
    monkeypatch.setenv(mp.SKIP_ENV, "1")
    report = mp.check_full_load(str(d), stage="unit-test")
    assert report["skipped"] is True and report["fits"] is False


def test_available_ram_reads_meminfo_when_present():
    # On Linux CI/containers this exercises the real /proc path; the value
    # must be sane (between 100 MiB and 4 TiB) rather than the 64 GiB
    # psutil-less fallback constant.
    have = mp.available_ram_bytes()
    assert 100 * 1024 ** 2 < have < 4 * 1024 ** 4


def test_build_production_cache_wires_preflight(tmp_path, monkeypatch):
    """The CLI must refuse before any transformers/model work starts."""
    from prismaquant import build_production_cache as bpc

    d = _fake_model_dir(tmp_path, 8, 9 * GiB)
    monkeypatch.setattr(mp, "available_ram_bytes", lambda: 30 * GiB)
    monkeypatch.delenv(mp.SKIP_ENV, raising=False)
    with pytest.raises(mp.MemoryPreflightError):
        bpc.main([
            "--model", str(d),
            "--output", str(tmp_path / "out.pkl"),
            "--formats", "NVFP4",
        ])


def test_kl_validation_doubles_need_with_prefetch(tmp_path, monkeypatch):
    d = _fake_model_dir(tmp_path, 8, 9 * GiB)  # 72 GiB weights
    monkeypatch.delenv(mp.SKIP_ENV, raising=False)
    # 110 GiB available: single residency fits, double does not.
    monkeypatch.setattr(mp, "available_ram_bytes", lambda: 110 * GiB)
    ok = mp.check_kl_validation_load(str(d), source_prefetch="off")
    assert ok["fits"] is True
    with pytest.raises(mp.MemoryPreflightError) as exc:
        mp.check_kl_validation_load(str(d), source_prefetch="require")
    msg = str(exc.value)
    assert "TWICE" in msg and "--source-prefetch off" in msg


def test_kl_validation_pass_reports_mode(tmp_path, monkeypatch):
    d = _fake_model_dir(tmp_path, 2, GiB)
    monkeypatch.setattr(mp, "available_ram_bytes", lambda: 100 * GiB)
    rep = mp.check_kl_validation_load(str(d), source_prefetch="require")
    assert rep["fits"] is True and rep["source_prefetch"] == "require"


def _write_moe_config(model_dir, *, n_layers, n_experts=256, hidden=2048,
                      moe_inter=512):
    import json
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5_moe",
        "text_config": {
            "hidden_size": hidden,
            "moe_intermediate_size": moe_inter,
            "num_experts": n_experts,
            "num_hidden_layers": n_layers,
        },
    }))


def test_kl_resident_expert_render_refused_on_large_moe(tmp_path, monkeypatch):
    """The reservoir-per-module resident render cannot fit a capped box on a
    many-module MoE — refuse outright and name the streaming remediation
    (the 35B / 40-module OS-kill, post-mortem 2026-07-20)."""
    d = _fake_model_dir(tmp_path, 8, 8 * GiB)  # ~64 GiB teacher, like the 35B
    _write_moe_config(d, n_layers=40)
    monkeypatch.setattr(mp, "available_ram_bytes", lambda: 100 * GiB)
    monkeypatch.delenv(mp.SKIP_ENV, raising=False)
    with pytest.raises(mp.MemoryPreflightError) as exc:
        mp.check_kl_validation_load(
            str(d), source_prefetch="off", expert_render_mode="resident")
    msg = str(exc.value)
    assert "--activation-cache-dir" in msg, "must name the streaming remediation"
    assert "40" in msg, "must state the module count"


def test_kl_streaming_expert_render_fits_where_resident_refuses(tmp_path, monkeypatch):
    """Same 35B-shaped model + budget: the STREAMING render (one module at a
    time) clears the preflight that the resident render is refused on."""
    d = _fake_model_dir(tmp_path, 8, 8 * GiB)
    _write_moe_config(d, n_layers=40)
    monkeypatch.setattr(mp, "available_ram_bytes", lambda: 100 * GiB)
    monkeypatch.delenv(mp.SKIP_ENV, raising=False)
    rep = mp.check_kl_validation_load(
        str(d), source_prefetch="off", expert_render_mode="streaming")
    assert rep["fits"] is True
    assert rep["expert_render_mode"] == "streaming"
    # Streaming's expert add is bounded (one module), far below the resident
    # per-module reservoir accumulated across all 40 modules.
    stream_add, _ = mp.estimate_expert_render_peak_bytes(
        str(d), mode="streaming")
    resident_add, _ = mp.estimate_expert_render_peak_bytes(
        str(d), mode="resident")
    assert 0 < stream_add < resident_add


def test_expert_render_disk_estimate_matches_dequant_shards(tmp_path):
    """The disk estimate matches the observed dequant shard sizes: on the 35B
    (hidden 2048, moe_inter 512, E 256, 40 layers) gate_up = 1.0 GiB + down =
    0.5 GiB per module, ~60 GiB total in bf16."""
    d = _fake_model_dir(tmp_path, 1, GiB)
    _write_moe_config(d, n_layers=40, n_experts=256, hidden=2048, moe_inter=512)
    est, info = mp.estimate_expert_render_cache_bytes(str(d), dtype_bytes=2)
    per_module = info["per_module_bytes"]
    assert per_module == (2 * 512 + 512) * 2048 * 256 * 2  # 1.5 GiB
    assert per_module == int(1.5 * GiB)
    assert est == 40 * per_module == 60 * GiB


def test_expert_render_disk_refused_when_full(tmp_path, monkeypatch):
    """A near-full cache filesystem refuses the render (the 2026-07-21 kill),
    naming the disk remediation — instead of dying mid torch.save."""
    d = _fake_model_dir(tmp_path, 1, GiB)
    _write_moe_config(d, n_layers=40, n_experts=256, hidden=2048, moe_inter=512)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.delenv(mp.SKIP_ENV, raising=False)
    monkeypatch.setattr(mp, "_free_disk_bytes", lambda p: 3 * GiB)  # ~full
    with pytest.raises(mp.MemoryPreflightError) as exc:
        mp.check_expert_render_disk(str(cache_dir), model_path=str(d))
    msg = str(exc.value)
    assert "disk" in msg.lower() and "cache" in msg.lower()
    assert "--production-cache-dir-override" in msg or "larger filesystem" in msg


def test_expert_render_disk_resume_subtracts_existing(tmp_path, monkeypatch):
    """A resume only needs room for the REMAINING shards; existing ones on disk
    are subtracted, so a mostly-done render fits where a fresh one would not."""
    d = _fake_model_dir(tmp_path, 1, GiB)
    _write_moe_config(d, n_layers=40, n_experts=256, hidden=2048, moe_inter=512)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    # Simulate 56 GiB of expert shards already rendered (75/80), sparse files.
    for i in range(56):
        f = cache_dir / f"model_layers_{i}_mlp_experts_gate_up_proj__NVFP4.pt"
        with open(f, "wb") as fh:
            fh.truncate(GiB)
    monkeypatch.delenv(mp.SKIP_ENV, raising=False)
    # ~15 GiB free: a fresh 60 GiB render (needs 60 + 8 margin) is refused, but
    # the ~4 GiB remaining after subtracting 56 GiB already-present (+ 8 margin
    # = 12) fits.
    monkeypatch.setattr(mp, "_free_disk_bytes", lambda p: 15 * GiB)
    rep = mp.check_expert_render_disk(str(cache_dir), model_path=str(d))
    assert rep["fits"] is True
    assert rep["already_bytes"] == 56 * GiB
    assert rep["remaining_bytes"] == (60 - 56) * GiB
    # Contrast: the SAME 15 GiB free rejects a fresh render (nothing present).
    empty = tmp_path / "cache_empty"
    empty.mkdir()
    with pytest.raises(mp.MemoryPreflightError):
        mp.check_expert_render_disk(str(empty), model_path=str(d))


def test_available_ram_folds_in_cgroup_limit(monkeypatch):
    """available_ram_bytes takes the min of host MemAvailable and the container
    cgroup budget — the cap the OOM-killer actually enforces."""
    monkeypatch.setattr(mp, "_host_available_ram_bytes", lambda: 116 * GiB)
    monkeypatch.setattr(mp, "_cgroup_available_ram_bytes", lambda: 40 * GiB)
    assert mp.available_ram_bytes() == 40 * GiB
    # No cgroup => host figure stands.
    monkeypatch.setattr(mp, "_cgroup_available_ram_bytes", lambda: None)
    assert mp.available_ram_bytes() == 116 * GiB
