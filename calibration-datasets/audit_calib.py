#!/usr/bin/env python3
"""Audit PrismaQuant diverse-v* calibration files (rendered {"text"} rows).

Per file: row stats, tool-offer/call distributions parsed from the rendered
Qwen chat-template markup, slice-inventory of tool names, toy-tool
contamination, near-dup detection, and 12-gram leakage vs tool-eval-bench
scenario prompts (held-out eval)."""
import json, re, hashlib, sys, statistics
from pathlib import Path

CAL = Path("/home/jason/dq-runs/calibration")
FILES = ["diverse-v1.jsonl", "diverse-v2.jsonl", "diverse-v3.jsonl", "diverse-v3.1.jsonl"]
BENCH = Path("/home/jason/tool-eval-bench/src/tool_eval_bench/domain")

TOY = frozenset({"calculator","create_calendar_event","create_channel","create_dashboard","create_invoice","create_return","create_ticket","deploy_service","draft_blog_post","export_csv","generate_financial_report","get_account_balance","get_contacts","get_content_calendar","get_customer_profile","get_employee","get_invoice","get_logs","get_meeting_notes","get_metrics","get_order_status","get_org_chart","get_payslip","get_service_health","get_shipping_status","get_stock_price","get_weather","list_containers","list_tickets","post_announcement","process_payment","publish_page","query_database","read_file","request_leave","resolve_ticket","restart_service","rollback_deploy","run_analytics","run_code","scale_service","schedule_meeting","search_files","send_email","send_slack_message","set_reminder","submit_timesheet","transfer_funds","translate_text","update_customer","upload_asset","web_search"})

TOOLS_BLOCK = re.compile(r"<tools>(.*?)</tools>", re.S)
NAME_IN_SPEC = re.compile(r'"name"\s*:\s*"([A-Za-z0-9_.\-]{1,80})"')
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
FUNC_TAG = re.compile(r"<function=([A-Za-z0-9_.\-]{1,80})")

def ngrams(text, n=12):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i+n]) for i in range(0, max(0, len(w)-n), 3)}

# --- collect eval-bench scenario text (user prompts / descriptions) ---
bench_text = ""
for f in ["scenarios.py", "tools.py", "tools_large.py"]:
    p = BENCH / f
    if p.exists():
        bench_text += p.read_text(errors="ignore") + "\n"
# pull string literals >= 8 words as candidate prompt text
lits = re.findall(r'"((?:[^"\\]|\\.){40,})"', bench_text) + re.findall(r"'((?:[^'\\]|\\.){40,})'", bench_text)
bench_grams = set()
for s in lits:
    bench_grams |= ngrams(s)
print(f"[bench] scenario string literals: {len(lits)}, 12-grams: {len(bench_grams)}")

for fname in FILES:
    p = CAL / fname
    if not p.exists():
        print(f"\n== {fname}: MISSING =="); continue
    rows = []
    manifest = None
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line: continue
            r = json.loads(line)
            if "text" not in r:
                manifest = r; continue
            rows.append(r["text"])
    offered, called, toolless, narrow, diverse = [], [], 0, 0, 0
    all_offered, all_called = set(), set()
    toy_hits_rows = 0
    dup_hashes = {}
    leak_rows = 0
    for t in rows:
        m = TOOLS_BLOCK.search(t)
        off = set(NAME_IN_SPEC.findall(m.group(1))) if m else set()
        calls = set()
        for blob in TOOL_CALL.findall(t):
            mm = NAME_IN_SPEC.search(blob)
            if mm: calls.add(mm.group(1))
        calls |= set(FUNC_TAG.findall(t))
        if off or calls:
            offered.append(len(off)); called.append(len(calls))
            all_offered |= off; all_called |= calls
            if off and off.issubset(TOY): toy_hits_rows += 1
            if len(off) >= 4 and len(calls) <= 1: narrow += 1
            if len(calls) >= 3: diverse += 1
        else:
            toolless += 1
        h = hashlib.sha1(re.sub(r"\s+", " ", t[:400]).encode()).hexdigest()[:12]
        dup_hashes[h] = dup_hashes.get(h, 0) + 1
        if bench_grams and (ngrams(t[:20000]) & bench_grams):
            leak_rows += 1
    dups = sum(c - 1 for c in dup_hashes.values() if c > 1)
    toy_overlap = (all_offered | all_called) & TOY
    def dist(a):
        if not a: return "n/a"
        a = sorted(a); n = len(a)
        return (f"med={a[n//2]} p90={a[int(0.9*n)] if n>1 else a[0]} max={a[-1]} "
                f"mean={statistics.mean(a):.1f}")
    print(f"\n== {fname} ==")
    if manifest:
        print(f"  manifest: version={manifest.get('version')} seed={manifest.get('seed')} "
              f"rows={manifest.get('row_count')} mix_counts={manifest.get('mix_counts')}")
    print(f"  rows={len(rows)} tool_rows={len(offered)} toolless={toolless}")
    print(f"  OFFERED/row: {dist(offered)}   CALLED/row: {dist(called)}")
    print(f"  NARROW rows (off>=4, call<=1): {narrow}   DIVERSE rows (call>=3): {diverse}")
    print(f"  distinct tools offered={len(all_offered)} called={len(all_called)}")
    print(f"  TOY-subset rows: {toy_hits_rows}   toy-name overlap: {sorted(toy_overlap)[:8]} ({len(toy_overlap)})")
    print(f"  near-dup rows (400-char prefix): {dups}")
    print(f"  eval-bench 12-gram leakage rows: {leak_rows}")
