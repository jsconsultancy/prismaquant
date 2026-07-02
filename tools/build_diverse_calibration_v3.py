#!/usr/bin/env python3
"""Build PrismaQuant diverse-v3 text calibration JSONL.

Adapted from build_diverse_calibration_v2.py. The first JSONL row is a
manifest. All following rows are ``{"text": ...}`` records so the existing probe
loader can consume the file unchanged.

WHY v3 (diagnosis of the v2 A/L regression):
  diverse-v2 won overall (tool-eval 92 vs 90) but REGRESSED vs diverse-v1/5.2 on
    * A "Tool Selection": 100 -> 83 (-17)
    * L "Toolset Scale":   88  -> 75 (-13)
  Root cause found by inspecting fable-all.jsonl (2626 traces): the Fable agentic
  slice OFFERS large toolsets (median 12 tools) but each trace CALLS only ~1
  distinct tool (median/p90 = 1; 91.5% offer >=4 but call <=1; only 4.9% call
  >=3 distinct). Median 3 messages/trace. So the calibration activations were
  dominated by trivial *single-tool* invocations and carried almost no
  tool-*selection*/multi-tool *decision* diversity -> the Fisher signal
  mis-estimated sensitivity of the layers that matter for discriminating among
  many tools, and the allocator pushed them to aggressive 4-bit (NVFP4 384 vs
  296 in 5.2). A and L paid for it.

v3 fix (Jason's recipe, made precise):
  * Trim broad Fable 0.20 -> 0.15.
  * Add a 0.05 ``fable_diverse`` slice sampled ONLY from Fable traces that CALL
    >=3 DISTINCT tools (the high-tool-selection-diversity tail) -- the exact
    signal v2 lacked. The regular ``fable`` slice EXCLUDES these (called>=3) so
    the two slices do not overlap.
  * Everything else matches v2: prose 0.25, code 0.10, math 0.20,
    multilingual 0.05, opencode 0.20. Non-fable realized counts are identical to
    v2; the 51 fable-origin rows are re-split 38 (regular) + 13 (diverse).
  * v2's anti-overfit skip (drop rows whose offered tool set is a SUBSET of the
    tool-eval-bench toy-tool universe) is retained on both fable slices.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT = "/home/jason/dq-runs/calibration/diverse-v3.jsonl"
DEFAULT_TOKENIZER = (
    "/home/jason/.cache/huggingface/hub/models--Qwen--Qwen3.6-27B/"
    "snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
)
DEFAULT_FABLE = "/home/jason/ofqwen/data/fable-all.jsonl"
DEFAULT_ROWS = 256
DEFAULT_TARGET_TOKENS = 4096
DEFAULT_SEED = 20260629

# Minimum DISTINCT tools a trace must actually CALL to qualify for the
# fable_diverse slice (and, conversely, to be excluded from the regular fable
# slice). 3 isolates the tool-selection-diverse tail (4.9% of fable-all).
FABLE_DIVERSE_MIN_CALLED = 3

# tool-eval-bench toy-tool universe (domain/tools.py 12 universal +
# domain/tools_large.py 52-tool extended set). A Fable trace whose tool set is a
# subset of this is skipped as anti-overfit insurance against the held-out bench.
TOOL_EVAL_BENCH_TOY_TOOLS: frozenset[str] = frozenset({
    "calculator", "create_calendar_event", "create_channel", "create_dashboard",
    "create_invoice", "create_return", "create_ticket", "deploy_service",
    "draft_blog_post", "export_csv", "generate_financial_report",
    "get_account_balance", "get_contacts", "get_content_calendar",
    "get_customer_profile", "get_employee", "get_invoice", "get_logs",
    "get_meeting_notes", "get_metrics", "get_order_status", "get_org_chart",
    "get_payslip", "get_service_health", "get_shipping_status", "get_stock_price",
    "get_weather", "list_containers", "list_tickets", "post_announcement",
    "process_payment", "publish_page", "query_database", "read_file",
    "request_leave", "resolve_ticket", "restart_service", "rollback_deploy",
    "run_analytics", "run_code", "scale_service", "schedule_meeting",
    "search_files", "send_email", "send_slack_message", "set_reminder",
    "submit_timesheet", "transfer_funds", "translate_text", "update_customer",
    "upload_asset", "web_search",
})

# Order matters: the LAST key absorbs the rounding remainder. fable_diverse is
# computed by round() (0.05 -> 13 at 256); regular fable absorbs the remainder
# (-> 38), so fable-origin rows total 51 -- identical to v2.
MIX: dict[str, float] = {
    "prose": 0.25,
    "code": 0.10,
    "math": 0.20,
    "multilingual": 0.05,
    "opencode": 0.20,
    "fable_diverse": 0.05,
    "fable": 0.15,
}

MANIFEST: dict[str, Any] = {
    "schema": "prismaquant.calibration.diverse_v3",
    "version": "diverse-v3",
    "seed": DEFAULT_SEED,
    "row_count": DEFAULT_ROWS,
    "target_tokens": DEFAULT_TARGET_TOKENS,
    "mix": dict(MIX),
    "derived_from": "diverse-v2",
    "fable_diverse_min_called": FABLE_DIVERSE_MIN_CALLED,
    "sources": {
        "prose": [
            {
                "dataset": "HuggingFaceFW/fineweb-edu",
                "config": "sample-10BT",
                "split": "train",
                "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
                "field": "text",
            },
        ],
        "code": [
            {
                "dataset": "bigcode/starcoderdata",
                "configs": ["python", "c", "cpp"],
                "split": "train",
                "revision": "9fc30b578cedaec69e47302df72cf00feed7c8c4",
                "note": "Primary plan source; currently gated on this host.",
            },
            {
                "dataset": "HSH-Intelligence/github-code-corpus-sample",
                "config": "default",
                "split": "train",
                "revision": "e77fb393858a90005371bdb28e9a5ff4fcd81eb8",
                "field": "code",
                "language_filter": ["python", "c", "cpp", "c++"],
            },
        ],
        "math": [
            {
                "dataset": "EleutherAI/proof-pile-2",
                "config": "algebraic-stack",
                "split": "train",
                "revision": "901a9273a770e9d4138c5ddd91802f9c5c6cdc4b",
                "note": "Primary plan source; installed datasets rejects script datasets.",
            },
            {
                "dataset": "open-web-math/open-web-math",
                "config": "default",
                "split": "train",
                "revision": "fde8ef8de2300f5e778f56261843dab89f230815",
                "field": "text",
            },
        ],
        "multilingual": [
            {
                "dataset": "Muennighoff/flores200",
                "config": "all",
                "split": "dev",
                "revision": "9660f10339cfc46a369a4d95fccb301a739c3fa8",
                "note": "FLORES200 fallback for unavailable Helsinki-NLP/flores200 id; installed datasets rejects script datasets.",
            },
            {
                "dataset": "hlillemark/flores200_8_val_test",
                "split": "val",
                "revision": "4958a03c342fa1bbe9a38fd4bba6e423254f62f5",
                "streaming": False,
                "languages": [
                    "eng_Latn",
                    "dan_Latn",
                    "deu_Latn",
                    "fra_Latn",
                    "spa_Latn",
                    "ita_Latn",
                    "nld_Latn",
                    "por_Latn",
                ],
            },
            {
                "dataset": "facebook/xnli",
                "config": "all_languages",
                "split": "train",
                "revision": "b8dd5d7af51114dbda02c0e3f6133f332186418e",
                "languages": [
                    "ar", "bg", "de", "el", "en", "es", "fr", "hi",
                    "ru", "sw", "th", "tr", "ur", "vi", "zh",
                ],
                "note": "High-volume backstop so the multilingual quota can "
                        "always be met after the small FLORES mirrors exhaust "
                        "(392k rows x 15 languages).",
            },
        ],
        "opencode": [
            {
                "dataset": "nvidia/OpenCodeInstruct",
                "config": "default",
                "split": "train",
                "revision": "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d",
                "fields": ["input", "output"],
                "note": "CC BY 4.0, not gated; text = input + '\\n\\n' + output.",
            },
        ],
        "fable": [
            {
                "dataset": "local:fable-all.jsonl",
                "path": DEFAULT_FABLE,
                "format": "messages+tools rendered via Qwen chat_template",
                "skip_rule": "skip rows whose tool set is a subset of the "
                             "tool-eval-bench toy-tool set (anti-overfit); ALSO "
                             "skip rows that call >=3 distinct tools (reserved "
                             "for fable_diverse).",
                "toy_tool_count": len(TOOL_EVAL_BENCH_TOY_TOOLS),
            },
        ],
        "fable_diverse": [
            {
                "dataset": "local:fable-all.jsonl",
                "path": DEFAULT_FABLE,
                "format": "messages+tools rendered via Qwen chat_template",
                "select_rule": f"keep ONLY rows that CALL >="
                               f"{FABLE_DIVERSE_MIN_CALLED} distinct tools "
                               f"(high tool-selection diversity), minus the "
                               f"anti-overfit toy-subset skip.",
                "rationale": "the tool-selection/toolset-scale signal absent "
                             "from v2's narrow single-call agentic slice.",
            },
        ],
    },
}


def quota_counts(total_rows: int) -> dict[str, int]:
    """Return deterministic row counts for the v3 mix.

    Counts for all domains except the last are rounded; the final domain
    ("fable") absorbs the remainder so the total is exactly ``total_rows``.
    """
    if total_rows < 7:
        raise ValueError("total_rows must be at least 7")
    counts: dict[str, int] = {}
    keys = list(MIX.keys())
    running = 0
    for key in keys[:-1]:
        c = round(total_rows * MIX[key])
        counts[key] = int(c)
        running += int(c)
    counts[keys[-1]] = int(total_rows - running)
    if counts[keys[-1]] < 0:
        raise ValueError(f"negative remainder for {keys[-1]}: {counts}")
    return counts


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_dataset_stream(source: dict[str, Any]):
    from datasets import load_dataset

    kwargs: dict[str, Any] = {
        "split": source.get("split", "train"),
        "streaming": bool(source.get("streaming", True)),
        "revision": source["revision"],
    }
    config = source.get("config")
    if config and config != "default":
        return load_dataset(source["dataset"], config, **kwargs)
    return load_dataset(source["dataset"], **kwargs)


def _field(row: dict[str, Any], name: str) -> str | None:
    value = row.get(name)
    return value if isinstance(value, str) and value.strip() else None


def _first_text(row: dict[str, Any]) -> str | None:
    for key in ("text", "content", "code", "document", "source", "target"):
        value = _field(row, key)
        if value:
            return value
    for value in row.values():
        if isinstance(value, str) and value.strip():
            return value
    return None


def _iter_plain_texts(source: dict[str, Any]) -> Iterator[str]:
    field = source.get("field")
    for row in _load_dataset_stream(source):
        text = _field(row, field) if field else _first_text(row)
        if text:
            yield text


def _iter_code_texts(source: dict[str, Any]) -> Iterator[str]:
    allowed = {
        str(lang).lower().replace("++", "pp")
        for lang in source.get("language_filter", [])
    }
    for row in _load_dataset_stream(source):
        language = str(row.get("language", "")).lower().replace("++", "pp")
        if allowed and language and language not in allowed:
            continue
        text = _field(row, source.get("field", "code")) or _first_text(row)
        if text:
            yield text


def _iter_xnli_texts(source: dict[str, Any]) -> Iterator[str]:
    languages = [str(lang) for lang in source.get("languages", [])]
    for row in _load_dataset_stream(source):
        parts: list[str] = []
        premise = row.get("premise")
        if isinstance(premise, dict):
            for lang in languages:
                value = premise.get(lang)
                if isinstance(value, str) and value.strip():
                    parts.append(f"[{lang}] {value}")
        hypothesis = row.get("hypothesis")
        if isinstance(hypothesis, dict):
            lang_list = hypothesis.get("language")
            translations = hypothesis.get("translation")
            if isinstance(lang_list, list) and isinstance(translations, list):
                by_lang = {
                    str(lang): text
                    for lang, text in zip(lang_list, translations)
                    if isinstance(text, str) and text.strip()
                }
                for lang in languages:
                    value = by_lang.get(lang)
                    if value:
                        parts.append(f"[{lang}] {value}")
        if parts:
            yield "\n".join(parts)


def _iter_parallel_texts(source: dict[str, Any]) -> Iterator[str]:
    languages = {str(lang) for lang in source.get("languages", [])}
    for row in _load_dataset_stream(source):
        src_lang = row.get("source_lang")
        tgt_lang = row.get("target_lang")
        source_text = row.get("source")
        target_text = row.get("target")
        if isinstance(source_text, str) and (
            not languages or str(src_lang) in languages
        ):
            yield source_text
        if isinstance(target_text, str) and (
            not languages or str(tgt_lang) in languages
        ):
            yield target_text


def _iter_opencode_texts(source: dict[str, Any]) -> Iterator[str]:
    """Stream nvidia/OpenCodeInstruct: ``text = input + '\\n\\n' + output``."""
    for row in _load_dataset_stream(source):
        inp = _field(row, "input")
        out = _field(row, "output")
        if inp and out:
            yield f"{inp}\n\n{out}"
        elif out:
            yield out
        elif inp:
            yield inp


def _tool_names_of(tools: Any) -> set[str]:
    names: set[str] = set()
    if not isinstance(tools, list):
        return names
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function")
        name = None
        if isinstance(fn, dict):
            name = fn.get("name")
        if name is None:
            name = t.get("name")
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _distinct_called(messages: Any) -> int:
    """Count DISTINCT tools actually invoked across assistant ``tool_calls``."""
    called: set[str] = set()
    if not isinstance(messages, list):
        return 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        tcs = m.get("tool_calls")
        if not isinstance(tcs, list):
            continue
        for tc in tcs:
            fn = tc.get("function") if isinstance(tc, dict) else None
            name = fn.get("name") if isinstance(fn, dict) else None
            if isinstance(name, str) and name:
                called.add(name)
    return len(called)


def _render_fable_row(row: dict[str, Any], tokenizer) -> str | None:
    """Shared validate+render for a single Fable row; None if unusable/skipped.

    Applies the anti-overfit toy-subset skip. Returns the chat-template-rendered
    text or None.
    """
    messages = row.get("messages")
    tools = row.get("tools")
    if not isinstance(messages, list) or not messages:
        return None
    names = _tool_names_of(tools)
    # Anti-overfit: skip if the row's tools are all toy bench tools.
    if names and names.issubset(TOOL_EVAL_BENCH_TOY_TOOLS):
        return None
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tools=tools if isinstance(tools, list) else None,
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:
        return None
    if isinstance(text, str) and text.strip():
        return text
    return None


def _iter_fable_rows(path: str) -> Iterator[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            yield row


def _iter_fable_texts(source: dict[str, Any], tokenizer) -> Iterator[str]:
    """Regular fable slice: narrow single-/few-call agentic traces.

    EXCLUDES traces that call >= FABLE_DIVERSE_MIN_CALLED distinct tools (those
    are reserved for the fable_diverse slice) plus the anti-overfit toy skip.
    """
    path = source.get("path", DEFAULT_FABLE)
    for row in _iter_fable_rows(path):
        if _distinct_called(row.get("messages")) >= FABLE_DIVERSE_MIN_CALLED:
            continue
        text = _render_fable_row(row, tokenizer)
        if text:
            yield text


def _iter_fable_diverse_texts(source: dict[str, Any], tokenizer) -> Iterator[str]:
    """fable_diverse slice: ONLY traces that call >= MIN_CALLED distinct tools.

    This is the high-tool-selection-diversity tail (~4.9% of fable-all) that
    diverse-v2 lacked -- the direct lever on tool-eval A (Tool Selection) and
    L (Toolset Scale).
    """
    path = source.get("path", DEFAULT_FABLE)
    for row in _iter_fable_rows(path):
        if _distinct_called(row.get("messages")) < FABLE_DIVERSE_MIN_CALLED:
            continue
        text = _render_fable_row(row, tokenizer)
        if text:
            yield text


def iter_texts_with_fallbacks(
    domain: str,
    sources: list[dict[str, Any]],
    tokenizer=None,
) -> Iterator[tuple[str, str]]:
    """Yield ``(text, dataset_id)`` from each source in order.

    Sources are consumed sequentially: the primary source first, then each
    fallback once the previous one is exhausted or fails.  Callers stop
    consuming as soon as their quota is met.
    """
    errors: list[str] = []
    yielded_any = False
    for source in sources:
        dataset_id = str(source["dataset"])
        try:
            if domain == "code":
                iterator = _iter_code_texts(source)
            elif domain == "opencode":
                iterator = _iter_opencode_texts(source)
            elif domain == "fable":
                iterator = _iter_fable_texts(source, tokenizer)
            elif domain == "fable_diverse":
                iterator = _iter_fable_diverse_texts(source, tokenizer)
            elif domain == "multilingual" and dataset_id == "facebook/xnli":
                iterator = _iter_xnli_texts(source)
            elif domain == "multilingual" and "flores" in dataset_id.lower():
                iterator = _iter_parallel_texts(source)
            else:
                iterator = _iter_plain_texts(source)
            for text in iterator:
                yielded_any = True
                yield text, dataset_id
        except Exception as exc:
            errors.append(f"{dataset_id}: {type(exc).__name__}: {exc}")
    if not yielded_any:
        joined = "; ".join(errors) if errors else "no rows yielded"
        raise RuntimeError(f"no usable source for {domain}: {joined}")


def _encode(tokenizer, text: str) -> list[int]:
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]


def pack_token_windows(
    texts: Iterable[tuple[str, str]],
    tokenizer,
    *,
    domain: str,
    needed: int,
    target_tokens: int,
    seed: int,
    min_tokens: int | None = None,
) -> list[dict[str, str]]:
    """Pack or window source texts into approximately target-token rows."""
    if needed <= 0:
        return []
    min_tokens = int(min_tokens or max(32, target_tokens // 8))
    rng = random.Random(seed)
    eos = getattr(tokenizer, "eos_token_id", None)
    eos = 0 if eos is None else int(eos)
    records: list[dict[str, str]] = []
    buffer: list[int] = []

    def emit(ids: list[int]) -> None:
        text = tokenizer.decode(ids[:target_tokens], skip_special_tokens=True).strip()
        if text:
            records.append({"text": text})

    for text, _source in texts:
        ids = _encode(tokenizer, text)
        if not ids:
            continue
        if len(ids) >= target_tokens:
            start = rng.randint(0, len(ids) - target_tokens)
            emit(ids[start:start + target_tokens])
        else:
            buffer.extend(ids)
            buffer.append(eos)
        while len(buffer) >= target_tokens:
            emit(buffer[:target_tokens])
            buffer = buffer[target_tokens:]
        if len(records) >= needed:
            return records[:needed]
    if len(records) < needed and len(buffer) >= min_tokens:
        emit(buffer)
    if len(records) < needed:
        raise RuntimeError(
            f"only built {len(records)}/{needed} {domain} rows after exhausting "
            f"all configured sources; add a higher-volume fallback to "
            f"MANIFEST['sources']['{domain}'] or lower --rows"
        )
    return records[:needed]


def build_records(tokenizer, *, rows: int, target_tokens: int, seed: int) -> tuple[list[dict[str, str]], dict[str, int]]:
    out: list[dict[str, str]] = []
    realized: dict[str, int] = {}
    for domain, needed in quota_counts(rows).items():
        print(f"[diverse-calib] collecting {domain}: {needed} rows", flush=True)
        texts = iter_texts_with_fallbacks(
            domain, MANIFEST["sources"][domain], tokenizer=tokenizer
        )
        recs = pack_token_windows(
            texts,
            tokenizer,
            domain=domain,
            needed=needed,
            target_tokens=target_tokens,
            seed=seed + len(out),
        )
        realized[domain] = len(recs)
        out.extend(recs)
    random.Random(seed).shuffle(out)
    return out, realized


def write_jsonl(
    path: Path,
    records: list[dict[str, str]],
    *,
    tokenizer_path: str,
    realized: dict[str, int],
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    seed: int = DEFAULT_SEED,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(MANIFEST)
    manifest["row_count"] = len(records)
    manifest["target_tokens"] = int(target_tokens)
    manifest["seed"] = int(seed)
    manifest["tokenizer"] = tokenizer_path
    manifest["mix_counts"] = {k: int(v) for k, v in realized.items()}
    manifest["records_sha256"] = _json_digest([
        _sha256_text(str(record.get("text", "")))
        for record in records
    ])
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"__manifest__": manifest}, ensure_ascii=False) + "\n")
        for record in records:
            fh.write(json.dumps({"text": record["text"]}, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--fable", default=DEFAULT_FABLE)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    # Wire the fable path through both fable source manifests.
    for key in ("fable", "fable_diverse"):
        for src in MANIFEST["sources"][key]:
            src["path"] = args.fable

    from transformers import AutoTokenizer

    local_only = Path(args.tokenizer).exists()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=True,
        local_files_only=local_only,
    )
    records, realized = build_records(
        tokenizer,
        rows=int(args.rows),
        target_tokens=int(args.target_tokens),
        seed=int(args.seed),
    )
    write_jsonl(
        Path(args.output),
        records,
        tokenizer_path=str(args.tokenizer),
        realized=realized,
        target_tokens=int(args.target_tokens),
        seed=int(args.seed),
    )
    print(
        f"[diverse-calib] wrote {len(records)} rows to {args.output} "
        f"mix_counts={realized}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    # Some HF streaming datasets keep HTTP worker state alive past the final
    # yielded row. After the JSONL is closed and the status line is flushed,
    # skip interpreter teardown so those background retries cannot convert a
    # successful build into a fatal finalization error.
    import os

    os._exit(main())
