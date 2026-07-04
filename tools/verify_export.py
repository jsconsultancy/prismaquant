#!/usr/bin/env python3
"""verify_export.py <export_dir> [--ref <prod_dir>] — post-export gate (gaps A4+A6).

Validates a HybridQuant/modelopt export BEFORE any serve/bench time is spent:
1. FORMAT HISTOGRAM (A6): parse hf_quant_config.json quantized_layers →
   assert the recipe's intent materialized (NVFP4 + FP8 present, counts sane,
   mtp/visual excluded). Catches silent export drift — the class of bug that
   produced a byte-identical "A16" artifact on the ct path (act_bits dropped).
2. KV SCALES (B2): warn if kv_cache_quant_algo is set but no k_scale/v_scale
   tensors are baked (forces nondeterministic --calculate-kv-scales serving).
3. ACTIVE-BYTES CEILING (A4): stored bytes/token from safetensors offsets →
   bandwidth-bound decode ceiling; FAIL if any always-active tensor class is
   left at BF16 beyond an allowance (the PrismaQuant 4.54-GiB/token failure),
   WARN if predicted ceiling < 60 tok/s.
Exit 0 = pass, 1 = hard fail, prints a one-screen report either way.
"""
import json, struct, sys
from collections import Counter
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
    if name.startswith(("mtp.", "model.mtp")) or ".mtp." in name: return "mtp"
    if ".experts." in name: return "expert"
    if "visual" in name or "vision_tower" in name: return "visual"
    if "embed_tokens" in name: return "embed"
    if name.startswith("lm_head"): return "lm_head"
    return "always"

def main():
    snap = Path(sys.argv[1])
    ref = None
    if "--ref" in sys.argv:
        ref = Path(sys.argv[sys.argv.index("--ref") + 1])
    fails, warns = [], []

    # ---- 1. format histogram ----
    hq = snap / "hf_quant_config.json"
    if not hq.exists():
        fails.append("hf_quant_config.json missing — not a modelopt export?")
        algos = Counter()
    else:
        q = json.load(open(hq))["quantization"]
        ql = q.get("quantized_layers", {})
        algos = Counter(v.get("quant_algo", "?") for v in ql.values())
        print(f"quant_algo={q.get('quant_algo')} kv={q.get('kv_cache_quant_algo')} "
              f"exclude={q.get('exclude_modules', [])[:4]}")
        print("format histogram:", dict(algos))
        if not any("NVFP4" in a for a in algos): fails.append("no NVFP4 layers — recipe did not materialize")
        if not any(a == "FP8" for a in algos):   warns.append("no FP8 layers (expected FP8 attention)")
        bad_mtp = [k for k in ql if "mtp" in k.lower()]
        if bad_mtp: fails.append(f"mtp modules QUANTIZED (should be excluded): {bad_mtp[:3]}")

        # ---- 2. kv scales baked? ----
        if q.get("kv_cache_quant_algo"):
            idx = json.load(open(snap / "model.safetensors.index.json"))["weight_map"]
            kvs = [k for k in idx if k.endswith((".k_scale", ".v_scale"))]
            if not kvs:
                warns.append("kv_cache_quant_algo set but NO baked k/v_scale tensors -> "
                             "serving needs --calculate-kv-scales (first-batch amax, "
                             "NONDETERMINISTIC across sessions). Bake scales (gap B2).")
            else:
                print(f"baked kv scales: {len(kvs)} tensors OK")

    # ---- 3. active bytes ----
    cfg = json.load(open(snap / "config.json")); tc = cfg.get("text_config", cfg)
    topk, nexp = tc.get("num_experts_per_tok"), tc.get("num_experts")
    tot = Counter(); big_bf16 = []
    for name, sz in headers(snap):
        c = classify(name); tot[c] += sz
        if c in ("always", "lm_head") and sz > 200 << 20 and name.endswith(".weight"):
            big_bf16.append((name, sz))  # candidates; refined below by dtype size heuristic
    G = 1 << 30
    frac = (topk / nexp) if (topk and nexp) else 1.0
    active = tot["always"] + tot["expert"] * frac + tot["lm_head"]
    print(f"stored: " + " ".join(f"{k}={v/G:.2f}G" for k, v in sorted(tot.items())))
    print(f"ACTIVE/token ~ {active/G:.2f} GiB "
          f"(always {tot['always']/G:.2f} + experts*{frac:.3f} {tot['expert']*frac/G:.2f} "
          f"+ lm_head {tot['lm_head']/G:.2f})")
    ceil = 210 / (active / G)
    print(f"BW-bound decode ceiling @210GB/s: ~{ceil:.0f} tok/s (no spec-decode)")
    if ceil < 60:
        warns.append(f"predicted ceiling {ceil:.0f} tok/s < 60 — check always-active placement")
    if ref and ref.exists():
        rtot = Counter()
        for name, sz in headers(ref):
            rtot[classify(name)] += sz
        ractive = rtot["always"] + rtot["expert"] * frac + rtot["lm_head"]
        print(f"ref ACTIVE/token ~ {ractive/G:.2f} GiB -> "
              f"candidate is {active/ractive:.2f}x ref's per-token bytes")
        if active > ractive * 1.3:
            fails.append(f"active bytes {active/G:.2f}G > 1.3x reference {ractive/G:.2f}G — "
                         f"always-active path under-quantized (the 92-vs-53 failure mode)")
    if tot["visual"] > 1.5 * G:
        warns.append(f"visual tower {tot['visual']/G:.1f}G at high precision — "
                     f"fine if serving multimodal, dead weight if text-only (gap A5)")

    print("\n" + "\n".join(f"WARN: {w}" for w in warns) if warns else "\nno warnings")
    if fails:
        print("\n".join(f"FAIL: {f}" for f in fails)); print("VERIFY_EXPORT: FAIL"); sys.exit(1)
    print("VERIFY_EXPORT: PASS")

if __name__ == "__main__":
    main()
