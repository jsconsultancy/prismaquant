#!/usr/bin/env python3
"""Per-token active-path bytes for MoE checkpoints, from safetensors headers.

Decode on GB10 is memory-bound: tok/s ~ BW / bytes-read-per-token.
bytes/token = always-active stored bytes + expert stored bytes * topk/n_experts.
Stored bytes per tensor come straight from the safetensors data offsets, so
packed fp4 (0.5 B/param), fp8, bf16 and all scale tensors are counted at their
true footprint.

    python3 active_bytes.py <snapshot> [<snapshot> ...]
    python3 active_bytes.py --compare-legacy <snapshot>    # mutation check

2026-08-03: generalised from exactly two hard-coded arms to N, and taught the
classifier about read FREQUENCY rather than storage location. See classify().
"""
import argparse
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path

G = 1 << 30


def headers(snap):
    for f in sorted(Path(snap).glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        h.pop("__metadata__", None)
        for name, meta in h.items():
            a, b = meta["data_offsets"]
            yield name, b - a


def classify(name):
    """Bucket a tensor by HOW OFTEN IT IS READ, not by where it lives.

    Two distinctions cost real accuracy and are easy to get wrong:

    * `embed` vs `lm_head`/`unembed`. An input embedding is a ROW GATHER -- one
      row per token, ~0 bytes -- while the output projection is a full GEMV over
      the vocabulary, streamed EVERY token. Merging them into one
      "embed_lmhead" bucket (as this file did until 2026-08-03) overstates
      per-token traffic by the whole embedding matrix. On Inkling-Small that is
      1.65 GB/token of pure fiction, ~7% of the total.

    * shared/sink experts vs routed experts. Routed experts are read topk/n of
      the time; shared experts are read EVERY token. `.shared_experts.` does not
      contain `.experts.` (the preceding character is `_`, not `.`), so the
      routed test below happens to be safe -- but it is tested explicitly rather
      than relying on that, because a rename would silently discount an
      always-active module by ~40x.
    """
    n = name
    if n.startswith(("mtp.", "model.mtp")) or ".mtp." in n:
        return "mtp"
    if "visual" in n or "vision_tower" in n or "vision_model" in n:
        return "vision"
    if "audio" in n or "speech" in n:
        return "audio"
    # always-active experts (Inkling sink experts, Qwen/DSv4 shared experts)
    if ".shared_experts." in n or ".shared_expert." in n or "sink_experts" in n:
        return "shared_expert"
    if ".experts." in n:
        return "routed_expert"
    # output projection: full GEMV per token. Inkling spells it `unembed`.
    if "unembed" in n or n.startswith("lm_head") or ".lm_head" in n:
        return "lm_head"
    # input embedding: row gather, ~0 bytes/token
    if "embed_tokens" in n or n.endswith("embed.weight") or "word_embeddings" in n:
        return "embed"
    return "always"


def legacy_classify(name):
    """The pre-2026-08-03 classifier, kept ONLY so --compare-legacy can prove the
    fix changes the answer. A test that passes on unpatched code proves nothing."""
    if name.startswith(("mtp.", "model.mtp")) or ".mtp." in name:
        return "mtp"
    if ".experts." in name:
        return "expert"
    if "embed_tokens" in name or name.startswith("lm_head"):
        return "embed_lmhead"
    return "always"


# per-token read weight by class; routed experts get topk/n_experts
ZERO = {"embed", "mtp", "vision", "audio"}


def census(snap):
    cfg = json.load(open(Path(snap) / "config.json"))
    tc = cfg.get("text_config", cfg)
    topk = tc.get("num_experts_per_tok") or tc.get("moe_topk")
    nexp = tc.get("num_experts") or tc.get("n_routed_experts")
    frac = (topk / nexp) if (topk and nexp) else 0.0

    tot, cnt = defaultdict(int), defaultdict(int)
    for name, sz in headers(snap):
        c = classify(name)
        tot[c] += sz
        cnt[c] += 1
    active = sum(sz * (frac if c == "routed_expert" else 0.0 if c in ZERO else 1.0)
                 for c, sz in tot.items())
    return topk, nexp, frac, tot, cnt, active


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshots", nargs="+")
    ap.add_argument("--bw", type=float, default=210.0, help="effective GB/s")
    ap.add_argument("--compare-legacy", action="store_true",
                    help="also run the pre-fix classifier and assert it differs")
    a = ap.parse_args()

    for snap in a.snapshots:
        label = Path(snap).name
        topk, nexp, frac, tot, cnt, active = census(snap)
        print(f"\n== {label} ==  topk={topk}/{nexp}")
        grand = sum(tot.values())
        for c in sorted(tot, key=lambda k: -tot[k]):
            print(f"  {c:<15}{tot[c] / G:8.2f} GiB  ({cnt[c]} tensors)"
                  f"  {100 * tot[c] / grand:5.1f}% of artifact")
        print(f"  {'TOTAL':<15}{grand / G:8.2f} GiB")
        print(f"  ACTIVE/token ~ {active / G:.2f} GiB")
        for c in sorted(tot, key=lambda k: -tot[k]):
            w = frac if c == "routed_expert" else 0.0 if c in ZERO else 1.0
            if w:
                print(f"      {c:<15}{tot[c] * w / G:7.3f} GiB"
                      f"  {100 * tot[c] * w / active:5.1f}% of traffic")
        print(f"  BW-bound ceiling @ {a.bw:.0f} GB/s: "
              f"{a.bw / (active / 1e9):.1f} tok/s (streaming term only, no MTP)")

        if a.compare_legacy:
            lt = defaultdict(int)
            for name, sz in headers(snap):
                lt[legacy_classify(name)] += sz
            la = (lt["always"] + lt["expert"] * frac + lt["embed_lmhead"])
            delta = active - la
            print(f"\n  -- mutation check vs legacy classifier --")
            print(f"     legacy ACTIVE/token {la:15,.0f} B")
            print(f"     fixed  ACTIVE/token {active:15,.0f} B")
            print(f"     delta               {delta:+15,.0f} B "
                  f"({100 * delta / la:+.1f}%)" if la else "")
            if abs(delta) < 1:
                print("     WARNING: identical -- the fix changed nothing on this model, so "
                      "this run does NOT exercise it. Use a model whose embed/unembed or "
                      "shared-expert naming the legacy classifier missed.")
            else:
                print("     OK: the fix changes the answer, so it is doing real work here.")


if __name__ == "__main__":
    sys.exit(main())
