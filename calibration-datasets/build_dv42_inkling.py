#!/usr/bin/env python3
"""Build `inkling-v1` (aka dv4.2) -- a calibration corpus for Inkling-Small.

WHY, in one paragraph. `diverse-v4.1` was built by dropping 96 of diverse-v4's 256 rows
and substituting 96 agentic-SFT rows rendered through **Qwen3.6's** chat template. Measured
consequences (tools/diff_calib.py, 2026-08-03):

    math-bearing rows      81.2%  ->  52.7%   (-28.5 pp; the ADDED rows are 4.2% math)
    instruction-shaped     31.2%  ->  53.9%   (+22.7 pp, but 100% of added rows -- monotone)
    median row length      16,237 ->  13,224 chars; the SUBSTITUTED rows are 3,244 vs 16,672
    corpus mass            4.99M  ->  3.16M chars  (-36.6%)
    rows too short to fill CALIB_SEQ=512:  0/256  ->  39/256  (15.2%)
    Qwen control tokens         0% ->  37.5% of rows

That is a precise mechanical account of "reasoning/prose, math and instruction-following got
weaker in 4.1": the long-form math and prose was displaced by short, formulaic, single-frame
traces, and over a third of the corpus became another model's control tokens.

This builder keeps what 4.1 got right (more tool-call/schema density) and fixes the rest:

  1. NO row is dropped for being long. Length floor enforced against CALIB_SEQ.
  2. Math floor: preserve at least `--math-floor` fraction of math-bearing rows.
  3. Agentic rows are RENDERED THROUGH INKLING'S OWN TEMPLATE, not Qwen's.
  4. Agentic share is capped (default 25%, vs 4.1's 37.5%) so it supplements rather
     than displaces.
  5. reasoning_effort is passed explicitly. The template DEFAULTS TO 0.9 -- an unset
     kwarg silently bakes "Thinking effort level: 0.9" into every rendered row.

Only needs the 27.9 MB tokenizer, not the 531 GB of weights:
    huggingface-cli download thinkingmachines/Inkling-Small \\
        tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja \\
        --local-dir tok/

    python3 build_dv42_inkling.py --v4 diverse-v4-modelopt.jsonl \\
        --sft qwen36-agentic-sft-v3.jsonl --tok tok/ --out inkling-v1.jsonl
"""
from __future__ import annotations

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4", required=True, help="diverse-v4-modelopt.jsonl (header-stripped)")
    ap.add_argument("--sft", help="agentic SFT jsonl with .messages / .tools")
    ap.add_argument("--tok", required=True, help="dir with Inkling tokenizer + chat_template.jinja")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-total", type=int, default=256)
    ap.add_argument("--agentic-frac", type=float, default=0.25,
                    help="cap on rendered-SFT share (4.1 used 0.375)")
    ap.add_argument("--math-floor", type=float, default=0.75,
                    help="min fraction of output rows that must be math-bearing")
    ap.add_argument("--instr-floor", type=float, default=0.31,
                    help="min fraction instruction-shaped (diverse-v4 sits at 0.312)")
    ap.add_argument("--calib-seq", type=int, default=512, help="target calibration window (tokens)")
    ap.add_argument("--reasoning-effort", default="none",
                    help='template default is 0.9 -- pass "none" unless you mean it')
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    tmpl = f"{a.tok.rstrip('/')}/chat_template.jinja"
    try:
        tok.chat_template = open(tmpl, encoding="utf-8").read()
    except FileNotFoundError:
        if not getattr(tok, "chat_template", None):
            sys.exit(f"FAIL: no chat template at {tmpl} and none on the tokenizer")

    rng = random.Random(a.seed)
    base = [json.loads(l)["text"] for l in open(a.v4, encoding="utf-8")
            if l.strip() and "text" in json.loads(l)]

    # --- length floor: never admit a row that cannot fill the calibration window ---
    min_tokens = a.calib_seq
    def ntok(t: str) -> int:
        return len(tok(t, add_special_tokens=False)["input_ids"])

    n_agentic = int(round(a.n_total * a.agentic_frac))
    rendered: list[str] = []
    skipped_short = skipped_err = 0

    if a.sft and n_agentic:
        sft = [json.loads(l) for l in open(a.sft, encoding="utf-8") if l.strip()]
        rng.shuffle(sft)
        for x in sft:
            if len(rendered) >= n_agentic:
                break
            try:
                t = tok.apply_chat_template(
                    x["messages"], tools=x.get("tools") or None, tokenize=False,
                    add_generation_prompt=False, reasoning_effort=a.reasoning_effort)
            except Exception:
                skipped_err += 1
                continue
            if ntok(t) < min_tokens:
                skipped_short += 1          # 4.1's real defect: it admitted these
                continue
            rendered.append(t)

    # --- fill the rest from diverse-v4, honouring BOTH content floors ---
    # Greedy: repeatedly take the candidate that satisfies the most still-unmet floors.
    # Two floors rather than one because 4.1 weakened math AND made instruction-following
    # monotone; fixing only math would trade one narrow corpus for another.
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

    picked: list[str] = []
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

    # --- report + self-check. A builder that does not verify its own output is a
    #     generator of silently-wrong corpora. ---
    texts = [r["text"] for r in rows]
    toks = [ntok(t) for t in texts]
    n_math = sum(1 for t in texts if MATH.search(t))
    n_instr = sum(1 for t in texts if INSTR.search(t))
    n_qwen = sum(1 for t in texts if "<|im_start|>" in t)
    n_ink = sum(1 for t in texts if "<|message_user|>" in t)
    short = sum(1 for n in toks if n < min_tokens)
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()

    print(f"wrote {len(rows)} rows -> {a.out}")
    print(f"  sha256[:16]        {sha[:16]}")
    print(f"  agentic (rendered) {len(rendered)}  ({100*len(rendered)/len(rows):.1f}%)"
          f"   skipped: {skipped_short} too short, {skipped_err} render errors")
    print(f"  math-bearing       {n_math}  ({100*n_math/len(rows):.1f}%)")
    print(f"  instruction-shaped {n_instr}  ({100*n_instr/len(rows):.1f}%)")
    print(f"  tokens min/med/max {min(toks)}/{sorted(toks)[len(toks)//2]}/{max(toks)}")
    print(f"  rows < CALIB_SEQ   {short}")
    print(f"  inkling-templated  {n_ink}   qwen-templated {n_qwen}")

    bad = []
    if short:
        bad.append(f"{short} rows below CALIB_SEQ={a.calib_seq}")
    if n_qwen:
        bad.append(f"{n_qwen} rows carry Qwen control tokens")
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
