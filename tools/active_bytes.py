#!/usr/bin/env python3
"""Per-token active-path bytes for MoE checkpoints, from safetensors headers.

Decode on GB10 is memory-bound: tok/s ~ BW / bytes-read-per-token.
bytes/token = always-active stored bytes + expert stored bytes * topk/n_experts.
Stored bytes per tensor come straight from the safetensors data offsets, so
packed fp4 (0.5 B/param), fp8, bf16 and all scale tensors are counted at their
true footprint.
"""
import json, struct, sys
from pathlib import Path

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
    if name.startswith(("mtp.", "model.mtp")) or ".mtp." in name:
        return "mtp"
    if ".experts." in name:
        return "expert"
    if "embed_tokens" in name or name.startswith("lm_head"):
        return "embed_lmhead"
    return "always"

for label, snap in [("prod-HybridQuant", sys.argv[1]), ("PrismaQuant-v32", sys.argv[2])]:
    cfg = json.load(open(Path(snap) / "config.json"))
    tc = cfg.get("text_config", cfg)
    topk = tc.get("num_experts_per_tok") or tc.get("moe_topk")
    nexp = tc.get("num_experts") or tc.get("n_routed_experts")
    tot = {"always": 0, "expert": 0, "embed_lmhead": 0, "mtp": 0}
    cnt = dict.fromkeys(tot, 0)
    for name, sz in headers(snap):
        k = classify(name)
        tot[k] += sz
        cnt[k] += 1
    G = 1 << 30
    frac = topk / nexp
    # embed read once (token row) is negligible; lm_head read fully each token
    lm = sum(sz for n, sz in headers(snap) if n.startswith("lm_head"))
    active = tot["always"] + tot["expert"] * frac + lm
    print(f"\n== {label} ==  topk={topk}/{nexp}")
    for k in tot:
        print(f"  {k:<12} {tot[k]/G:7.2f} GiB  ({cnt[k]} tensors)")
    print(f"  ACTIVE/token ~ {active/G:.2f} GiB "
          f"(always {tot['always']/G:.2f} + experts {tot['expert']*frac/G:.2f} + lm_head {lm/G:.2f})")
    print(f"  BW-bound ceiling @210GB/s eff: {210/(active/G):.0f} tok/s (no MTP)")
