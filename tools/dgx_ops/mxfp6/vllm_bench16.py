"""vllm_bench.py wrapper with a configurable concurrency ladder.

Reuses Jason's bench harness (/home/jason/bench/vllm_bench.py: stream_chat,
run, scrape, MTP acceptance accounting) but takes --conc (default
1,2,4,8,16) instead of the hardcoded (1, 4, 8).

Run from /home/jason/bench:  python3 vllm_bench16.py --base ... --model ...
  --label ... --out results/bench_<label>.json [--conc 1,2,4,8,16]
"""
import argparse
import json
import sys

sys.path.insert(0, "/home/jason/bench")
import vllm_bench as vb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8083/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="run")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--conc", default="1,2,4,8,16")
    a = ap.parse_args()
    concs = [int(c) for c in a.conc.split(",")]

    m0 = vb.scrape(a.base)
    runs = [vb.run(a.base, a.model, c, a.max_tokens, a.reps) for c in concs]
    m1 = vb.scrape(a.base)
    acc = None
    da = m1.get(vb.SPEC_KEYS[0], 0) - m0.get(vb.SPEC_KEYS[0], 0)
    dd = m1.get(vb.SPEC_KEYS[1], 0) - m0.get(vb.SPEC_KEYS[1], 0)
    if dd > 0:
        acc = round(100 * da / dd, 1)
    out = {"label": a.label, "model": a.model, "mtp_acceptance_pct": acc,
           "draft_tokens": dd, "runs": runs}
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
