#!/usr/bin/env python3
"""diverse-v4.2 — the repaired agentic calibration builder, MODEL-AGNOSTIC.

Supersedes `build_dv42_inkling.py`, which was identical except that it hard-coded
Inkling's `reasoning_effort` template kwarg and Inkling's control-token sentinel.
Laguna is the second model through it and uses `enable_thinking` instead, so the
template controls are now generic.

WHY v4.2 EXISTS (see PrismaQuant/docs + the running-prismaquant addendum):
diverse-v4.1 was a SUBSTITUTION, not an addition — 96 of 256 dv4 rows (37.5 %)
were dropped for agentic traces rendered through **Qwen3.6's** template. Four
defects followed: math 81.2 % -> 52.7 %; long-form displaced by traces 5.1x
shorter; instruction-following made MONOTONE (100 % of added rows in one frame);
and 39/256 rows too short to fill CALIB_SEQ=512. v4.2 keeps 4.1's tool-call gain
and fixes all four with a token-length floor, two content floors, a cap on the
agentic share, and rendering through the TARGET's template.

  🛑 A CORPUS CARRYING ONE MODEL'S CONTROL TOKENS DOES NOT TRANSFER TO ANOTHER
  FAMILY. Rendering agentic rows through the target's own template is the right
  method — it just has to be re-done per target. Findings are per-model; only the
  method transfers.

    python3 build_dv42.py --v4 diverse-v4-modelopt.jsonl --sft <agentic sft> \
        --tok <TARGET tokenizer dir> --out <target>-v1.jsonl \
        --agentic-frac 0.15 --tmpl-kwarg enable_thinking=false

Only the tokenizer + chat_template.jinja are needed (~28 MB), not the weights.
"""
import argparse
import hashlib
import json
import random
import re
import sys

MATH = re.compile(r"\$\$|\\frac|\\begin\{|\\sum|\\int|\btheorem\b|\bprove\b|\bequation\b|"
                  r"\d+\s*[+\-*/^=]\s*\d+|\bsolve for\b", re.I)
INSTR = re.compile(r"^\s*(you are|your task|respond (only|with)|do not|must (not )?|"
                   r"follow these)", re.I | re.M)

# Control-token sentinels by family. Any sentinel that is NOT the target's own is
# a foreign token and fails the self-check.
SENTINELS = {
    "qwen":    "<|im_start|>",
    "inkling": "<|message_user|>",
    "laguna":  "〈|EOS|〉",     # full-width angle brackets
    "chatml":  "<|im_end|>",
}


def parse_kwarg(s):
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"--tmpl-kwarg wants k=v, got {s!r}")
    k, v = s.split("=", 1)
    low = v.strip().lower()
    if low in ("true", "false"):
        return k, low == "true"
    if low in ("none", "null"):
        return k, None
    try:
        return k, int(v)
    except ValueError:
        pass
    try:
        return k, float(v)
    except ValueError:
        return k, v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4", required=True, help="diverse-v4-modelopt.jsonl (header-stripped)")
    ap.add_argument("--sft", help="agentic SFT jsonl with .messages / .tools")
    ap.add_argument("--tok", required=True, help="dir with TARGET tokenizer + chat_template.jinja")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-total", type=int, default=256)
    ap.add_argument("--agentic-frac", type=float, default=0.15,
                    help="cap on rendered-SFT share (4.1 used 0.375 -- that was the bug)")
    ap.add_argument("--math-floor", type=float, default=0.75)
    ap.add_argument("--instr-floor", type=float, default=0.31,
                    help="diverse-v4 sits at 0.312")
    ap.add_argument("--calib-seq", type=int, default=512)
    ap.add_argument("--tmpl-kwarg", type=parse_kwarg, action="append", default=[],
                    metavar="K=V",
                    help="passed verbatim into apply_chat_template. Set the target's "
                         "OWN thinking control here -- Inkling: reasoning_effort=none "
                         "(its template defaults to 0.9); Laguna: enable_thinking=false")
    ap.add_argument("--family", default=None,
                    help=f"target family for the control-token check: "
                         f"{'/'.join(SENTINELS)}. Default: infer from --tok path")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    fam = a.family
    if fam is None:
        low = a.tok.lower()
        fam = next((f for f in SENTINELS if f in low), None)
    if fam not in SENTINELS:
        sys.exit(f"FAIL: could not infer --family from {a.tok!r}; pass it explicitly "
                 f"(one of {', '.join(SENTINELS)})")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    tmpl = f"{a.tok.rstrip('/')}/chat_template.jinja"
    try:
        tok.chat_template = open(tmpl, encoding="utf-8").read()
    except FileNotFoundError:
        if not getattr(tok, "chat_template", None):
            sys.exit(f"FAIL: no chat template at {tmpl} and none on the tokenizer")

    tkw = dict(a.tmpl_kwarg)
    rng = random.Random(a.seed)
    base = [json.loads(l)["text"] for l in open(a.v4, encoding="utf-8")
            if l.strip() and "text" in json.loads(l)]

    min_tokens = a.calib_seq

    def ntok(t):
        return len(tok(t, add_special_tokens=False)["input_ids"])

    n_agentic = int(round(a.n_total * a.agentic_frac))
    rendered, skipped_short, skipped_err = [], 0, 0

    if a.sft and n_agentic:
        sft = [json.loads(l) for l in open(a.sft, encoding="utf-8") if l.strip()]
        rng.shuffle(sft)
        for x in sft:
            if len(rendered) >= n_agentic:
                break
            try:
                t = tok.apply_chat_template(
                    x["messages"], tools=x.get("tools") or None, tokenize=False,
                    add_generation_prompt=False, **tkw)
            except Exception:
                skipped_err += 1
                continue
            if ntok(t) < min_tokens:
                skipped_short += 1          # 4.1's real defect: it admitted these
                continue
            rendered.append(t)

    # fill the rest from diverse-v4, honouring BOTH content floors. Greedy: take the
    # candidate satisfying the most still-unmet floors. Two floors because 4.1 weakened
    # math AND made instruction-following monotone -- fixing only math would trade one
    # narrow corpus for another.
    n_base = a.n_total - len(rendered)
    pool = list(base)
    rng.shuffle(pool)
    need = {
        "math": max(0, int(round(a.n_total * a.math_floor))
                    - sum(1 for t in rendered if MATH.search(t))),
        "instr": max(0, int(round(a.n_total * a.instr_floor))
                     - sum(1 for t in rendered if INSTR.search(t))),
    }
    probe = {"math": MATH, "instr": INSTR}

    picked = []
    while pool and len(picked) < n_base:
        unmet = [k for k, v in need.items() if v > 0]
        if unmet:
            pool.sort(key=lambda t: -sum(1 for k in unmet if probe[k].search(t)))
        t = pool.pop(0)
        picked.append(t)
        for k in need:
            if need[k] > 0 and probe[k].search(t):
                need[k] -= 1

    rows = [{"text": t} for t in rendered + picked]
    rng.shuffle(rows)
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    # report + self-check. A builder that does not verify its own output is a
    # generator of silently-wrong corpora.
    texts = [r["text"] for r in rows]
    toks = [ntok(t) for t in texts]
    n_math = sum(1 for t in texts if MATH.search(t))
    n_instr = sum(1 for t in texts if INSTR.search(t))
    short = sum(1 for n in toks if n < min_tokens)
    counts = {f: sum(1 for t in texts if s in t) for f, s in SENTINELS.items()}
    foreign = {f: n for f, n in counts.items() if n and f != fam}
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()

    print(f"wrote {len(rows)} rows -> {a.out}   [target family: {fam}]")
    print(f"  sha256[:16]        {sha[:16]}")
    print(f"  template kwargs    {tkw or '(none)'}")
    print(f"  agentic (rendered) {len(rendered)}  ({100*len(rendered)/len(rows):.1f}%)"
          f"   skipped: {skipped_short} too short, {skipped_err} render errors")
    print(f"  math-bearing       {n_math}  ({100*n_math/len(rows):.1f}%)")
    print(f"  instruction-shaped {n_instr}  ({100*n_instr/len(rows):.1f}%)")
    print(f"  tokens min/med/max {min(toks)}/{sorted(toks)[len(toks)//2]}/{max(toks)}")
    print(f"  rows < CALIB_SEQ   {short}")
    print(f"  control tokens     {counts}")

    bad = []
    if short:
        bad.append(f"{short} rows below CALIB_SEQ={a.calib_seq}")
    if foreign:
        bad.append(f"foreign control tokens: {foreign}")
    if n_math < a.math_floor * len(rows):
        bad.append(f"math floor missed: {n_math}/{len(rows)} < {a.math_floor:.0%}")
    if n_instr < a.instr_floor * len(rows):
        bad.append(f"instruction floor missed: {n_instr}/{len(rows)} < {a.instr_floor:.0%}")
    if bad:
        print("\nSELF-CHECK FAILED: " + "; ".join(bad))
        return 1
    print("\nSELF-CHECK OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
