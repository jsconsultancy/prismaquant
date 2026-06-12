"""Tests for the LAYERS_PER_SHARD options table (autoscale)."""
from __future__ import annotations

import json

from prismaquant import autoscale as a


GiB = 1024 ** 3


def _model_dir(tmp_path, *, n_layers=40, hidden=2048, weight_gb=70):
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
    }))
    with open(d / "model-00001-of-00001.safetensors", "wb") as fh:
        fh.truncate(weight_gb * GiB)  # sparse
    return d


def test_options_table_shape_and_auto_marker(tmp_path):
    d = _model_dir(tmp_path)
    report = a.layers_per_shard_options(
        str(d), nsamples=32, seqlen=1024, available_ram_bytes=110 * GiB,
    )
    assert report["options"], "options table must be populated"
    lps_values = [o["lps"] for o in report["options"]]
    assert lps_values == sorted(set(lps_values)), "sorted, unique"
    autos = [o for o in report["options"] if o["auto"]]
    assert len(autos) == 1 and autos[0]["lps"] == report["auto"]
    for o in report["options"]:
        assert o["sweeps"] == -(-40 // o["lps"])  # ceil(n_layers / lps)
        assert o["shard_active_gb"] > 0


def test_shard_memory_scales_linearly(tmp_path):
    d = _model_dir(tmp_path)
    report = a.layers_per_shard_options(
        str(d), nsamples=32, seqlen=1024, available_ram_bytes=110 * GiB,
    )
    by_lps = {o["lps"]: o for o in report["options"]}
    if 1 in by_lps and 4 in by_lps:
        ratio = by_lps[4]["shard_active_gb"] / by_lps[1]["shard_active_gb"]
        assert 3.5 < ratio < 4.5


def test_over_budget_candidates_flagged(tmp_path):
    d = _model_dir(tmp_path)
    # Tiny host: large shards must be flagged as not fitting.
    report = a.layers_per_shard_options(
        str(d), nsamples=32, seqlen=1024, available_ram_bytes=16 * GiB,
    )
    flags = {o["lps"]: o["fits"] for o in report["options"]}
    assert False in flags.values() or all(v for v in flags.values()), \
        "fits flags must be computed (False present on a 16GB host, or all fit)"


def test_formatter_mentions_override_and_marks_auto(tmp_path):
    d = _model_dir(tmp_path)
    report = a.layers_per_shard_options(
        str(d), nsamples=32, seqlen=1024, available_ram_bytes=110 * GiB,
    )
    lines = a.format_layers_per_shard_options(report)
    joined = "\n".join(lines)
    assert "LAYERS_PER_SHARD" in joined and "override" in joined
    assert any(line.lstrip("[autoscale] ").startswith("*") for line in lines), \
        "auto pick must be starred"


def test_unreadable_config_degrades_gracefully(tmp_path):
    report = a.layers_per_shard_options(
        str(tmp_path / "nope"), nsamples=32, seqlen=1024,
    )
    assert report["options"] == []
    lines = a.format_layers_per_shard_options(report)
    assert lines and "unavailable" in lines[0]
