#!/usr/bin/env python3
"""ingest_bench.py — the AI-bot maintenance entry point for the bench dashboard.

Add or update ONE model's benchmark data, then re-render the dashboard.
Everything a citable bench needs is required up front (Jason's rule: a bench
without versions is worthless), so ingest REFUSES a result with no provenance
unless --allow-unversioned is passed.

Usage:
  ingest_bench.py --key <model_key> --display "<name>" --family "<group>" \
      --teb teb_a.json [teb_b.json ...] [--tools tools.json] \
      [--provenance prov.json] [--speed conc1=NN,conc4=NN,accept=N.N] \
      [--size "<desc>"] [--notes "<notes>"] [--champion] [--allow-unversioned]
  ingest_bench.py --remove <model_key>
  ingest_bench.py --list

Then it rewrites bench-data.json and calls render_dashboard.py. Data dir is
alongside this script (or $BENCH_DASH_DIR).
"""
import argparse, json, os, subprocess, sys, statistics
from pathlib import Path

DIR = Path(os.environ.get("BENCH_DASH_DIR", Path(__file__).resolve().parent))
DATA = DIR / "bench-data.json"

def load(): return json.loads(DATA.read_text())
def save(d): DATA.write_text(json.dumps(d, indent=1))

def teb_entry(path):
    d = json.load(open(path))
    return d["final_score"], [
        {"category": c["category"], "label": c.get("name", c.get("label", "")),
         "percent": c["percent"], "earned": c.get("points", c.get("earned")),
         "max": c.get("max_points", c.get("max"))}
        for c in d["scores"]["category_scores"]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key"); ap.add_argument("--display"); ap.add_argument("--family", default="Other")
    ap.add_argument("--teb", nargs="*", default=[]); ap.add_argument("--tools")
    ap.add_argument("--provenance"); ap.add_argument("--speed"); ap.add_argument("--size", default="")
    ap.add_argument("--notes", default=""); ap.add_argument("--champion", action="store_true")
    ap.add_argument("--allow-unversioned", action="store_true")
    ap.add_argument("--remove"); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    db = load()

    if a.list:
        for k, v in db["models"].items():
            fin = [r["final_score"] for r in v.get("runs", [])]
            print(f'{k:28} {v.get("family",""):16} teb={fin} prov={"yes" if v.get("embedded_provenance") or k in db.get("prov_files",{}) else "NO"}')
        return
    if a.remove:
        db["models"].pop(a.remove, None); db.get("prov_files", {}).pop(a.remove, None)
        save(db); render(); print(f"removed {a.remove}"); return

    assert a.key and a.teb, "need --key and at least one --teb file"
    prov = json.load(open(a.provenance)) if a.provenance else None
    if not prov and not a.allow_unversioned:
        sys.exit("REFUSED: no --provenance. Re-run the bench with bench_provenance.py, "
                 "or pass --allow-unversioned to record it as unversioned (flagged in the UI).")

    runs, cats, finals = [], None, []
    for t in a.teb:
        fin, c = teb_entry(t); finals.append(fin)
        runs.append({"file": Path(t).stem, "final_score": fin})
        if cats is None: cats = c  # first run's categories as the display set
    # noise floor across runs (the whole point)
    noise = (max(finals) - min(finals)) if len(finals) > 1 else None

    tools = None
    if a.tools:
        td = json.load(open(a.tools))
        tools = {"passed": td.get("passed") or (round(td["pass_rate"]*td["total"]) if td.get("pass_rate") else None),
                 "total": td.get("total"), "pass_rate": td.get("pass_rate"),
                 "p50_ms": td.get("p50_ms"), "p95_ms": td.get("p95_ms")}
    speed = None
    if a.speed:
        speed = {"uncertain": False, "source": "ingest"}
        for kv in a.speed.split(","):
            k, v = kv.split("="); speed[k] = float(v)

    db["models"][a.key] = {
        "display": a.display or a.key, "family": a.family,
        "teb": [Path(t).stem for t in a.teb], "shorts": [],
        "tools": tools, "size": a.size, "notes": a.notes,
        "champion": a.champion, "runs": runs, "categories": cats,
        "noise_range": noise,
        "embedded_provenance": prov, "speed": speed,
        "unversioned": prov is None,
    }
    if a.champion:
        for k, v in db["models"].items():
            if k != a.key: v["champion"] = False
    save(db); render()
    print(f"ingested {a.key}: teb={finals} noise_range={noise} prov={'yes' if prov else 'UNVERSIONED'}")

def render():
    r = subprocess.run([sys.executable, str(DIR / "render_dashboard.py")], capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip())

if __name__ == "__main__":
    main()
