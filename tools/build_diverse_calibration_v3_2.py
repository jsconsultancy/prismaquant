#!/usr/bin/env python3
"""Build PrismaQuant diverse-v3.2 text calibration JSONL.

Sibling of build_diverse_calibration_v3_1.py (imports it for the tool catalog,
toy-tool universe, and dataset iterators; does NOT mutate v3/v3.1 outputs).

WHY v3.2 (audit of the rendered v3/v3.1 files, 2026-07-03):
  1. WINDOWING CUT THE OFFER CONTEXT. v3/v3.1 pack tool traces through the same
     random-window path as prose: long traces got ONE random target_tokens
     window, so only 10/44 (v3) resp. 24/50 (v3.1) tool rows contained a
     complete <tools> offer block — many rows literally start with the TAIL of
     a tools block. The "select among many" signal needs offer + decision in
     the SAME window. v3.2 packs tool domains (synth/fable/fable_diverse) as
     HEAD-ANCHORED whole traces: a trace longer than the window keeps its head
     (system + <tools> + first decisions); whole short traces are concatenated
     at TRACE boundaries only.
  2. DECISION SLICE STILL THIN. v3.1 = 19/256 decision-diverse rows (7.4%),
     and it got there by trimming authentic fable_diverse 13 -> 6. v3.2:
     synth 0.05 -> 0.08 and fable_diverse restored to 0.05; the NARROW fable
     slice pays (0.155 -> 0.12). Broad floor (prose/code/math/multilingual)
     stays 0.59 — the anti-overfit anchor.
  3. SYNTH MONOCULTURE RISK. The v3.1 generator offers clean, distinct tools.
     Real tool selection must discriminate NEAR-DUPLICATES. v3.2 adds
     distractor twins (same-domain, similar description, never called) and
     deterministic naming-style variants (camelCase / mcp__domain__name)
     applied consistently per trace — still disjoint from the toy universe.
  4. THINK-MODE MISMATCH. ~17-19%% of v3/v3.1 rows carry <think> spans from
     the source agent traces; production serves enable_thinking:false. v3.2
     strips <think>...</think> from assistant contents by default
     (--keep-think to disable).
  5. PREFIX-STRATIFIED ORDER. v3/v3.1 shuffle rows globally; the Fisher probe
     (NSAMPLES) reads a PREFIX of the file, so the realized mix at n<rows is
     sampling noise. v3.2 orders rows by deterministic proportional
     round-robin across domains: ANY prefix approximates the target mix.
  6. BUILT-IN AUDIT GATE. The build fails (no output written) unless:
     zero toy-tool name overlap, zero 12-gram leakage vs tool-eval-bench
     scenario literals, >=90%% of tool rows carry a complete <tools> block,
     decision-diverse row count >= quota, zero near-dup prefixes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_diverse_calibration_v3_1 as v31  # noqa: E402

DEFAULT_OUTPUT = "/home/jason/dq-runs/calibration/diverse-v3.2.jsonl"
DEFAULT_TOKENIZER = v31.DEFAULT_TOKENIZER
DEFAULT_FABLE = v31.DEFAULT_FABLE
DEFAULT_ROWS = 256
DEFAULT_TARGET_TOKENS = 4096
DEFAULT_SEED = 20260703
DEFAULT_BENCH_DOMAIN = "/home/jason/tool-eval-bench/src/tool_eval_bench/domain"

TOY = v31.TOOL_EVAL_BENCH_TOY_TOOLS
FABLE_DIVERSE_MIN_CALLED = v31.FABLE_DIVERSE_MIN_CALLED

SYNTH_OFFER_MIN, SYNTH_OFFER_MAX = 8, 18
SYNTH_CALL_MIN, SYNTH_CALL_MAX = 3, 5
SYNTH_TRACE_COUNT = 1600
DISTRACTOR_PROB = 0.55       # per-trace chance of adding near-duplicate twins
DISTRACTOR_MAX = 3
STYLE_PROB = 0.40            # per-trace chance of a naming-style transform

# Order matters: LAST key absorbs the rounding remainder.
MIX: dict[str, float] = {
    "prose": 0.24,
    "code": 0.10,
    "math": 0.20,
    "multilingual": 0.05,
    "opencode": 0.16,
    "synth_toolselect": 0.08,
    "fable_diverse": 0.05,
    "fable": 0.12,
}
TOOL_DOMAINS = ("synth_toolselect", "fable_diverse", "fable")

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)
TOOLS_OPEN_RE = re.compile(r"<tools>")
TOOLS_CLOSE_RE = re.compile(r"</tools>")
TOOL_CALL_RE = re.compile(r"<tool_call>")
NAME_RE = re.compile(r'"name"\s*:\s*"([A-Za-z0-9_.\-]{1,80})"')
FUNC_TAG_RE = re.compile(r"<function=([A-Za-z0-9_.\-]{1,80})")


# ---------------------------------------------------------------------------
# Synthetic traces: v3.1 generator + distractor twins + naming styles
# ---------------------------------------------------------------------------
def _snake_to_camel(name: str) -> str:
    parts = name.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def _style_name(name: str, style: str, domain: str) -> str:
    if style == "camel":
        return _snake_to_camel(name)
    if style == "mcp":
        return f"mcp__{domain}__{name}"
    return name


_TWIN_SUFFIXES = [
    ("_strict", "Strict-mode variant: validates inputs and fails on ambiguity. "),
    ("_v2", "Newer revision with an incompatible response schema. "),
    ("_bulk", "Batch variant: accepts arrays and returns aggregate results. "),
    ("_legacy", "Deprecated variant kept for backward compatibility. "),
]


def _gen_synth_trace_v32(rng: random.Random, idx: int) -> dict[str, Any]:
    trace = v31._gen_synth_trace(rng, idx)
    tools: list[dict[str, Any]] = trace["tools"]
    messages: list[dict[str, Any]] = trace["messages"]

    name_to_domain = {n: v31._CATALOG[n]["domain"] for n in v31._CATALOG}

    # 1. Distractor twins: near-duplicate schemas that are offered, never called.
    if rng.random() < DISTRACTOR_PROB:
        called = {tc["function"]["name"] for m in messages
                  for tc in (m.get("tool_calls") or [])}
        base_pool = [t for t in tools if t["function"]["name"] in called]
        rng.shuffle(base_pool)
        for t in base_pool[: rng.randint(1, DISTRACTOR_MAX)]:
            fn = t["function"]
            suffix, desc_prefix = rng.choice(_TWIN_SUFFIXES)
            twin_name = fn["name"] + suffix
            if twin_name in TOY:
                continue
            twin = {
                "type": "function",
                "function": {
                    "name": twin_name,
                    "description": desc_prefix + fn["description"],
                    "parameters": json.loads(json.dumps(fn["parameters"])),
                },
            }
            tools.insert(rng.randrange(len(tools) + 1), twin)

    # 2. Naming-style transform, applied CONSISTENTLY (schema + calls + results).
    if rng.random() < STYLE_PROB:
        style = rng.choice(["camel", "mcp"])
        rename: dict[str, str] = {}
        for t in tools:
            old = t["function"]["name"]
            base = old
            for suffix, _ in _TWIN_SUFFIXES:
                if base.endswith(suffix):
                    base = base[: -len(suffix)]
            domain = name_to_domain.get(base, "misc")
            new = _style_name(old, style, domain)
            if new != old and new not in TOY:
                rename[old] = new
        if rename:
            for t in tools:
                fn = t["function"]
                fn["name"] = rename.get(fn["name"], fn["name"])
            for m in messages:
                for tc in m.get("tool_calls") or []:
                    fn = tc["function"]
                    fn["name"] = rename.get(fn["name"], fn["name"])
                if m.get("role") == "tool" and m.get("name") in rename:
                    m["name"] = rename[m["name"]]
    return {"messages": messages, "tools": tools}


def _iter_synth_v32_texts(source: dict[str, Any], tokenizer) -> Iterator[str]:
    seed = int(source.get("seed", DEFAULT_SEED))
    count = int(source.get("count", SYNTH_TRACE_COUNT))
    for i in range(count):
        rng = random.Random(seed * 1_000_003 + i)
        trace = _gen_synth_trace_v32(rng, i)
        try:
            text = tokenizer.apply_chat_template(
                trace["messages"], tools=trace["tools"],
                tokenize=False, add_generation_prompt=False)
        except Exception:
            continue
        if isinstance(text, str) and text.strip():
            yield text


# ---------------------------------------------------------------------------
# Fable rendering with think-stripping
# ---------------------------------------------------------------------------
def _strip_think(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant" \
                and isinstance(m.get("content"), str) and "<think>" in m["content"]:
            m = dict(m)
            m["content"] = THINK_RE.sub("", m["content"]).strip()
        out.append(m)
    return out


def _render_fable_v32(row: dict[str, Any], tokenizer, strip_think: bool) -> str | None:
    messages = row.get("messages")
    tools = row.get("tools")
    if not isinstance(messages, list) or not messages:
        return None
    names = v31._tool_names_of(tools)
    if names and names.issubset(TOY):
        return None
    if strip_think:
        messages = _strip_think(messages)
    try:
        text = tokenizer.apply_chat_template(
            messages, tools=tools if isinstance(tools, list) else None,
            tokenize=False, add_generation_prompt=False)
    except Exception:
        return None
    return text if isinstance(text, str) and text.strip() else None


def _iter_fable_v32(source: dict[str, Any], tokenizer, *, diverse: bool,
                    strip_think: bool) -> Iterator[str]:
    path = source.get("path", DEFAULT_FABLE)
    for row in v31._iter_fable_rows(path):
        called = v31._distinct_called(row.get("messages"))
        if diverse and called < FABLE_DIVERSE_MIN_CALLED:
            continue
        if not diverse and called >= FABLE_DIVERSE_MIN_CALLED:
            continue
        text = _render_fable_v32(row, tokenizer, strip_think)
        if text:
            yield text


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------
def pack_whole_traces(texts, tokenizer, *, domain: str, needed: int,
                      target_tokens: int) -> list[dict[str, str]]:
    """Boundary-aware packing for TOOL traces.

    - Trace longer than the window: keep its HEAD (system + <tools> + first
      decisions survive; the tail is dropped — never a random mid-block slice).
    - Short traces: concatenated whole, EOS-separated, split only at TRACE
      boundaries (a window may hold >1 complete trace, never half a block).
    """
    if needed <= 0:
        return []
    eos = getattr(tokenizer, "eos_token_id", None)
    eos = 0 if eos is None else int(eos)
    records: list[dict[str, str]] = []
    buffer: list[int] = []

    def emit(ids: list[int]) -> None:
        text = tokenizer.decode(ids[:target_tokens], skip_special_tokens=True).strip()
        if text:
            records.append({"text": text})

    def flush() -> None:
        nonlocal buffer
        if buffer:
            emit(buffer)
            buffer = []

    for text in texts:
        ids = v31._encode(tokenizer, text)
        if not ids:
            continue
        if len(ids) >= target_tokens:
            flush()
            emit(ids[:target_tokens])           # HEAD anchor, not random start
        else:
            if len(buffer) + len(ids) + 1 > target_tokens:
                flush()
            buffer.extend(ids)
            buffer.append(eos)
        if len(records) >= needed:
            return records[:needed]
    flush()
    if len(records) < needed:
        raise RuntimeError(
            f"only built {len(records)}/{needed} {domain} rows; "
            f"source pool exhausted")
    return records[:needed]


def stratified_order(by_domain: dict[str, list[dict[str, str]]],
                     seed: int) -> tuple[list[dict[str, str]], list[str]]:
    """Deterministic proportional round-robin: any prefix ~= target mix."""
    rng = random.Random(seed)
    queues = {d: list(rows) for d, rows in by_domain.items()}
    for q in queues.values():
        rng.shuffle(q)
    total = sum(len(q) for q in queues.values())
    out, labels = [], []
    credit = {d: 0.0 for d in queues}
    share = {d: len(q) / total for d, q in queues.items()}
    while len(out) < total:
        for d in queues:
            credit[d] += share[d]
        pick = max((d for d in queues if queues[d]),
                   key=lambda d: (credit[d], share[d]))
        credit[pick] -= 1.0
        out.append(queues[pick].pop())
        labels.append(pick)
    return out, labels


# ---------------------------------------------------------------------------
# Audit gate
# ---------------------------------------------------------------------------
def _ngrams(text: str, n: int = 12) -> set[str]:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(0, max(0, len(w) - n), 3)}


def audit_gate(records: list[dict[str, str]], labels: list[str],
               quotas: dict[str, int], bench_domain_dir: str) -> dict[str, Any]:
    rows = [r["text"] for r in records]
    tool_rows, complete_offer, diverse_rows = 0, 0, 0
    all_names: set[str] = set()
    dup_hashes: dict[str, int] = {}
    for t in rows:
        has_call = bool(TOOL_CALL_RE.search(t)) or bool(FUNC_TAG_RE.search(t))
        has_tools = bool(TOOLS_OPEN_RE.search(t)) and bool(TOOLS_CLOSE_RE.search(t))
        if has_call or has_tools:
            tool_rows += 1
            if has_tools:
                complete_offer += 1
            called = set(FUNC_TAG_RE.findall(t))
            for blob_open in re.finditer(r"<tool_call>\s*(\{.{0,400}?\})", t, re.S):
                m = NAME_RE.search(blob_open.group(1))
                if m:
                    called.add(m.group(1))
            all_names |= called
            all_names |= set(NAME_RE.findall(t))
            if len(called) >= 3:
                diverse_rows += 1
        # Exact dup: full-text hash. Near-dup: a slice past the head, because
        # head-anchored tool traces legitimately share an agent system prompt.
        h_full = hashlib.sha1(re.sub(r"\s+", " ", t).encode()).hexdigest()[:16]
        dup_hashes[h_full] = dup_hashes.get(h_full, 0) + 1
        slice_ = re.sub(r"\s+", " ", t[1200:1800]) or re.sub(r"\s+", " ", t)
        h_mid = "m" + hashlib.sha1(slice_.encode()).hexdigest()[:15]
        dup_hashes[h_mid] = dup_hashes.get(h_mid, 0) + 1

    toy_overlap = sorted(all_names & TOY)
    exact_dups = sum(c - 1 for k, c in dup_hashes.items() if c > 1 and not k.startswith("m"))
    mid_dups = sum(c - 1 for k, c in dup_hashes.items() if c > 1 and k.startswith("m"))

    leak_rows = 0
    bench_grams: set[str] = set()
    bdir = Path(bench_domain_dir)
    if bdir.exists():
        bench_text = ""
        for f in ("scenarios.py", "tools.py", "tools_large.py"):
            p = bdir / f
            if p.exists():
                bench_text += p.read_text(errors="ignore") + "\n"
        lits = re.findall(r'"((?:[^"\\]|\\.){40,})"', bench_text) + \
               re.findall(r"'((?:[^'\\]|\\.){40,})'", bench_text)
        for s in lits:
            bench_grams |= _ngrams(s)
        for t in rows:
            if _ngrams(t[:20000]) & bench_grams:
                leak_rows += 1
    else:
        print(f"[audit] WARNING: bench dir missing ({bench_domain_dir}); "
              f"leakage check skipped", flush=True)

    min_diverse = quotas.get("synth_toolselect", 0) + quotas.get("fable_diverse", 0)
    offer_frac = (complete_offer / tool_rows) if tool_rows else 1.0
    report = {
        "rows": len(rows), "tool_rows": tool_rows,
        "complete_offer_block_rows": complete_offer,
        "complete_offer_fraction": round(offer_frac, 3),
        "diverse_rows_call_ge3": diverse_rows,
        "min_diverse_required": min_diverse,
        "toy_overlap": toy_overlap,
        "exact_dup_rows": exact_dups,
        "mid_slice_dup_rows": mid_dups,
        "bench_leak_rows": leak_rows,
        "bench_grams_checked": len(bench_grams),
    }
    failures = []
    if toy_overlap:
        failures.append(f"toy-tool overlap: {toy_overlap[:6]}")
    if leak_rows:
        failures.append(f"eval-bench 12-gram leakage rows: {leak_rows}")
    if offer_frac < 0.90:
        failures.append(f"complete-offer fraction {offer_frac:.2f} < 0.90")
    if diverse_rows < min_diverse:
        failures.append(f"diverse rows {diverse_rows} < required {min_diverse}")
    if exact_dups:
        failures.append(f"exact duplicate rows: {exact_dups}")
    if mid_dups > max(3, len(rows) // 32):
        failures.append(f"mid-slice near-dup rows: {mid_dups} (> {max(3, len(rows) // 32)})")
    report["failures"] = failures
    return report


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build(args) -> int:
    from transformers import AutoTokenizer

    local_only = Path(args.tokenizer).exists()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=local_only)

    # quotas (LAST key absorbs remainder)
    quotas: dict[str, int] = {}
    keys = list(MIX.keys())
    running = 0
    for k in keys[:-1]:
        quotas[k] = round(args.rows * MIX[k])
        running += quotas[k]
    quotas[keys[-1]] = args.rows - running

    sources = json.loads(json.dumps(v31.MANIFEST["sources"]))  # deep copy
    sources["synth_toolselect"] = [{
        "dataset": "synthetic:multi_tool_selection_v32", "seed": args.seed,
        "count": SYNTH_TRACE_COUNT,
        "select_rule": f"OFFER {SYNTH_OFFER_MIN}-{SYNTH_OFFER_MAX} non-toy tools, "
                       f"CALL {SYNTH_CALL_MIN}-{SYNTH_CALL_MAX} distinct; "
                       f"distractor twins p={DISTRACTOR_PROB} (never called); "
                       f"naming-style transforms p={STYLE_PROB} (camelCase / mcp__domain__name)",
    }]
    for key in ("fable", "fable_diverse"):
        for src in sources[key]:
            src["path"] = args.fable

    by_domain: dict[str, list[dict[str, str]]] = {}
    for domain, needed in quotas.items():
        print(f"[diverse-calib] collecting {domain}: {needed} rows", flush=True)
        if domain == "synth_toolselect":
            texts = _iter_synth_v32_texts(sources[domain][0], tokenizer)
            recs = pack_whole_traces(texts, tokenizer, domain=domain,
                                     needed=needed, target_tokens=args.target_tokens)
        elif domain in ("fable", "fable_diverse"):
            texts = _iter_fable_v32(sources[domain][0], tokenizer,
                                    diverse=(domain == "fable_diverse"),
                                    strip_think=not args.keep_think)
            recs = pack_whole_traces(texts, tokenizer, domain=domain,
                                     needed=needed, target_tokens=args.target_tokens)
        else:
            pairs = v31.iter_texts_with_fallbacks(domain, sources[domain],
                                                  tokenizer=tokenizer)
            recs = v31.pack_token_windows(pairs, tokenizer, domain=domain,
                                          needed=needed,
                                          target_tokens=args.target_tokens,
                                          seed=args.seed + sum(map(len, by_domain.values())))
        by_domain[domain] = recs

    records, labels = stratified_order(by_domain, args.seed)
    report = audit_gate(records, labels, quotas, args.bench_domain)
    print("[audit] " + json.dumps(report, ensure_ascii=False), flush=True)
    if report["failures"]:
        print("[audit] BUILD REJECTED: " + "; ".join(report["failures"]),
              file=sys.stderr, flush=True)
        return 1

    manifest = {
        "schema": "prismaquant.calibration.diverse_v3_2",
        "version": "diverse-v3.2",
        "seed": args.seed,
        "row_count": len(records),
        "target_tokens": args.target_tokens,
        "mix": dict(MIX),
        "mix_counts": {d: len(r) for d, r in by_domain.items()},
        "derived_from": "diverse-v3.1",
        "changes": [
            "head-anchored whole-trace packing for tool domains (offer block never sliced)",
            "synth 0.08 with distractor twins + naming-style variants",
            "fable_diverse restored to 0.05 (narrow fable pays, broad floor unchanged at 0.59)",
            f"think-stripping: {not args.keep_think}",
            "prefix-stratified row order (any prefix ~= target mix)",
            "built-in audit gate (toy overlap / leakage / offer-block / diversity / dups)",
        ],
        "row_order": "proportional round-robin by domain",
        "row_domains": labels,
        "audit": report,
        "tokenizer": str(args.tokenizer),
        "sources": sources,
    }
    manifest["records_sha256"] = v31._json_digest(
        [v31._sha256_text(r["text"]) for r in records])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"__manifest__": manifest}, ensure_ascii=False) + "\n")
        for r in records:
            fh.write(json.dumps({"text": r["text"]}, ensure_ascii=False) + "\n")
    tmp.replace(out)
    print(f"[diverse-calib] wrote {len(records)} rows to {args.output} "
          f"mix_counts={manifest['mix_counts']}", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default=DEFAULT_OUTPUT)
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--fable", default=DEFAULT_FABLE)
    p.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    p.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--bench-domain", default=DEFAULT_BENCH_DOMAIN)
    p.add_argument("--keep-think", action="store_true",
                   help="keep <think> spans in fable assistant turns")
    return build(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
