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
