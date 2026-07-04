#!/usr/bin/env python3
"""render_dashboard.py — bench-data.json + dashboard-template.html -> index.html
Called by ingest_bench.py after any data change. Idempotent."""
import json, os
from pathlib import Path
from datetime import datetime, timezone

DIR = Path(os.environ.get("BENCH_DASH_DIR", Path(__file__).resolve().parent))
data = json.loads((DIR / "bench-data.json").read_text())
tmpl = (DIR / "dashboard-template.html").read_text()
# stamp a rendered-at note into meta so the page shows freshness
data.setdefault("meta", {})["rendered_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
html = tmpl.replace("__BENCH_DATA__", json.dumps(data, separators=(",", ":")))
(DIR / "index.html").write_text(html, encoding="utf-8")
print(f"rendered index.html ({len(data['models'])} models, {len(html)//1024} KB)")
