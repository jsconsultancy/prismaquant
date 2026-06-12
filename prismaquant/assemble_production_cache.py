"""Assemble a ProductionWeightCache pickle from a streamed render dir.

The cost stage (``incremental_measure_quant_cost --render-path production
--render-save-dir DIR``) persists every non-BF16 rendered Linear as a
per-(qname, fmt) ``.pt`` file plus two sidecars::

    render_manifest.json       {"levers": {...}, "entries": [{file, qname, fmt}]}
    activation_max_abs.json    {qname: float}

This module folds those into the exact pickle format
``build_production_cache`` would have produced — without ever
materializing the model (the full-load path OOM-killed a 72 GB source on
a 121 GB unified-memory host; see memory_preflight).  Downstream
consumers (``validate_assignments_kl``, ``production_recache``,
``export_native_compressed``) read the pickle + ``.pt`` dir unchanged.

Usage:

    python -m prismaquant.assemble_production_cache \\
        --cache-dir /work/artifacts/production_render_stream_cache \\
        --output /work/artifacts/production_weight_cache_frontier_raw.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections.abc import Sequence
from pathlib import Path

from prismaquant.production_weight_cache import ProductionWeightCache


def assemble_production_cache_from_dir(cache_dir: str | Path) -> ProductionWeightCache:
    """Build a path-valued ProductionWeightCache from a render save dir.

    Raises ``FileNotFoundError`` when the manifest or any referenced
    weight file is missing (a partial render must fail loudly here, not
    at validation/export time deep in a long run).
    """
    cache_dir = Path(cache_dir)
    man_path = cache_dir / "render_manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(
            f"render manifest not found: {man_path} — run the cost stage "
            "with --render-path production --render-save-dir first"
        )
    manifest = json.loads(man_path.read_text())
    entries = manifest.get("entries", [])
    if not entries:
        raise FileNotFoundError(f"render manifest has no entries: {man_path}")

    weights: dict[tuple[str, str], object] = {}
    missing: list[str] = []
    formats: set[str] = set()
    for e in entries:
        fname = str(e["file"])
        if not (cache_dir / fname).is_file():
            missing.append(fname)
            continue
        weights[(str(e["qname"]), str(e["fmt"]).upper())] = fname
        formats.add(str(e["fmt"]).upper())
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} rendered weight files referenced by the "
            f"manifest are missing under {cache_dir} (first: {missing[0]}). "
            "The render stage did not finish — re-run the cost stage; "
            "completed .pt files are skipped on resume."
        )

    max_abs: dict[str, float] = {}
    abs_path = cache_dir / "activation_max_abs.json"
    if abs_path.is_file():
        max_abs = {
            str(k): float(v) for k, v in json.loads(abs_path.read_text()).items()
        }

    cache = ProductionWeightCache(
        weights=weights,
        levers={
            k: v for k, v in dict(manifest.get("levers", {})).items()
        },
        activation_max_abs=max_abs or None,
        cache_dir=str(cache_dir),
        metadata={
            "render_scope": "format-menu",
            "source": "incremental-cost-stream",
            "cache_dir": str(cache_dir),
            "requested_formats": sorted(formats),
            "requested_entries": len(weights),
        },
    )
    return cache


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True,
                    help="Directory written by --render-save-dir")
    ap.add_argument("--output", required=True,
                    help="ProductionWeightCache pickle to write")
    args = ap.parse_args(argv)

    cache = assemble_production_cache_from_dir(args.cache_dir)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
    n_abs = len(cache.activation_max_abs or {})
    print(
        f"[assemble-prod-cache] wrote {len(cache.weights)} entries "
        f"({n_abs} max_abs) from {args.cache_dir} to {out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
