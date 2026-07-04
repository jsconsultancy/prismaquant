#!/usr/bin/env python3
"""One-time: split the self-contained dashboard HTML into
   dashboard-template.html  (data blob replaced with __BENCH_DATA__)
 + bench-data.json          (the canonical, updatable data store)
Run locally against the published HTML."""
import json, re, sys, pathlib

src = pathlib.Path(sys.argv[1])
outdir = pathlib.Path(sys.argv[2]); outdir.mkdir(parents=True, exist_ok=True)
html = src.read_text(encoding="utf-8")

m = re.search(r'(<script id="bench-data" type="application/json">)(.*?)(</script>)', html, re.S)
assert m, "bench-data script not found"
data = json.loads(m.group(2))
(outdir / "bench-data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")

template = html[:m.start(2)] + "__BENCH_DATA__" + html[m.end(2):]
(outdir / "dashboard-template.html").write_text(template, encoding="utf-8")
print(f"split OK: {len(data['models'])} models -> bench-data.json + dashboard-template.html")
