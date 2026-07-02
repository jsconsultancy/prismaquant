#!/usr/bin/env python3
"""Build PrismaQuant diverse-v3.1 text calibration JSONL.

Sibling of build_diverse_calibration_v3.py (does NOT mutate v3). Same text
pipeline (first row = manifest, rest = {"text": ...} packed to ~target tokens),
but the tool-selection-diverse content is BROADENED.

WHY v3.1 (broaden the thin tool-selection slice):
  diverse-v3 fixed the v2 A/L regression by adding a 0.05 ``fable_diverse`` slice
  drawn ONLY from the 129 Fable traces that CALL >=3 distinct tools. That pool is
  too THIN (129 traces) to source a robust slice. Per Jason: in ADDITION to
  Fable 5, add SYNTHETIC multi-tool-selection data -- traces that OFFER many (10-
  15) distinct tools and CALL >=3 distinct ones, so the calibration activations
  carry genuine select-among-many decisions (the lever on tool-eval A "Tool
  Selection" and L "Toolset Scale"), sourced from an unbounded generator rather
  than 129 rows.

v3.1 recipe (vs v3):
  * NEW ``synth_toolselect`` slice (0.05): CPU-synthesized agentic traces, each
    offering 10-15 DISTINCT non-toy tools across >=4 domains and calling K in
    [3,5] distinct tools (one select-among-many decision per user turn),
    rendered via the SAME Qwen chat_template as the Fable slices.
  * Keep ``fable_diverse`` (trimmed 0.05 -> 0.025) so the real-data tail is still
    represented; combined tool-selection-diverse content (synth + fable_diverse)
    ~= 7% of rows, but now deep (synth) + authentic (fable).
  * Trim prose 0.25 -> 0.24 and opencode 0.20 -> 0.18 to make room (proportional,
    least-on-axis slices). math/code/multilingual unchanged. ``fable`` absorbs the
    remainder (regular narrow slice).
  * The synthetic tools deliberately AVOID the tool-eval-bench toy-tool universe
    (anti-overfit) and are not subsets of it.

Synthesis is fully CPU, deterministic (seeded), and uses NO model inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT = "/home/jason/dq-runs/calibration/diverse-v3.1.jsonl"
DEFAULT_TOKENIZER = (
    "/home/jason/.cache/huggingface/hub/models--Qwen--Qwen3.6-27B/"
    "snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
)
DEFAULT_FABLE = "/home/jason/ofqwen/data/fable-all.jsonl"
DEFAULT_ROWS = 256
DEFAULT_TARGET_TOKENS = 4096
DEFAULT_SEED = 20260629

FABLE_DIVERSE_MIN_CALLED = 3

# Number of synthetic agentic traces to generate before packing. Generous so the
# packer never starves the synth_toolselect quota at any plausible --rows.
SYNTH_TRACE_COUNT = 1200
# Distinct tools OFFERED per synthetic trace (high toolset scale).
SYNTH_OFFER_MIN, SYNTH_OFFER_MAX = 10, 15
# Distinct tools CALLED per synthetic trace (>= FABLE_DIVERSE_MIN_CALLED).
SYNTH_CALL_MIN, SYNTH_CALL_MAX = 3, 5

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

# Order matters: the LAST key absorbs the rounding remainder.
MIX: dict[str, float] = {
    "prose": 0.24,
    "code": 0.10,
    "math": 0.20,
    "multilingual": 0.05,
    "opencode": 0.18,
    "synth_toolselect": 0.05,
    "fable_diverse": 0.025,
    "fable": 0.155,
}

# ---------------------------------------------------------------------------
# Synthetic multi-tool-selection catalog. All names are NON-toy (disjoint from
# TOOL_EVAL_BENCH_TOY_TOOLS). Each entry: domain, description, parameter schema,
# an `ask` template (the user turn), a `reply` template (the tool result), and
# `samples` providing values for every {placeholder} used in ask/reply.
# ---------------------------------------------------------------------------
# entry = (name, domain, desc, params, ask, reply, samples)
_CATALOG_RAW: list[tuple] = [
    # geo
    ("get_elevation", "geo", "Ground elevation in meters at a coordinate.",
     {"lat": "number", "lon": "number"},
     "How high above sea level is latitude {lat}, longitude {lon}?",
     "Elevation at ({lat}, {lon}) is {res} m.",
     {"lat": [27.99, 46.85, -13.16, 35.36, 64.13], "lon": [86.92, 9.85, -72.55, 138.73, -21.94], "res": [8849, 1207, 412, 3776, 61]}),
    ("reverse_geocode", "geo", "Nearest street address for a coordinate.",
     {"lat": "number", "lon": "number"},
     "What address is at {lat}, {lon}?",
     "Closest address to ({lat}, {lon}): {res}.",
     {"lat": [40.74, 48.86, 51.50], "lon": [-73.98, 2.35, -0.12], "res": ["350 5th Ave, New York", "Champ de Mars, Paris", "Westminster, London"]}),
    ("route_distance", "geo", "Driving distance in km between two named places.",
     {"origin": "string", "destination": "string"},
     "How far is it to drive from {origin} to {destination}?",
     "Driving distance {origin} -> {destination}: {res} km.",
     {"origin": ["Denver", "Lyon", "Osaka"], "destination": ["Santa Fe", "Geneva", "Nagoya"], "res": [620, 150, 137]}),
    ("timezone_at", "geo", "IANA timezone for a coordinate.",
     {"lat": "number", "lon": "number"},
     "Which timezone covers {lat}, {lon}?",
     "Timezone at ({lat}, {lon}): {res}.",
     {"lat": [35.68, -33.86, 19.43], "lon": [139.69, 151.21, -99.13], "res": ["Asia/Tokyo", "Australia/Sydney", "America/Mexico_City"]}),
    # media
    ("transcode_video", "media", "Re-encode a video to a target codec/resolution.",
     {"path": "string", "codec": "string", "height": "integer"},
     "Re-encode {path} to {codec} at {height}p.",
     "Transcoded {path} -> {codec} {height}p ({res}).",
     {"path": ["intro.mov", "demo.mkv", "lecture.avi"], "codec": ["h265", "av1", "vp9"], "height": [1080, 720, 2160], "res": ["41 MB", "88 MB", "12 MB"]}),
    ("extract_audio", "media", "Extract the audio track from a video file.",
     {"path": "string", "format": "string"},
     "Pull the audio out of {path} as {format}.",
     "Extracted {res} of {format} audio from {path}.",
     {"path": ["talk.mp4", "song.webm"], "format": ["flac", "mp3", "wav"], "res": ["3m12s", "5m40s"]}),
    ("generate_thumbnail", "media", "Grab a thumbnail frame from a video.",
     {"path": "string", "at_seconds": "integer"},
     "Make a thumbnail from {path} at {at_seconds}s.",
     "Saved thumbnail of {path} at {at_seconds}s -> {res}.",
     {"path": ["clip.mp4", "trailer.mov"], "at_seconds": [5, 30, 90], "res": ["thumb_05.jpg", "thumb_30.jpg"]}),
    ("detect_scenes", "media", "Detect scene-change timestamps in a video.",
     {"path": "string"},
     "Find the scene cuts in {path}.",
     "{path}: {res} scene changes detected.",
     {"path": ["movie.mkv", "ad.mp4"], "res": [37, 4, 112]}),
    # units / science
    ("convert_units", "units", "Convert a quantity between measurement units.",
     {"value": "number", "from_unit": "string", "to_unit": "string"},
     "Convert {value} {from_unit} to {to_unit}.",
     "{value} {from_unit} = {res} {to_unit}.",
     {"value": [12.0, 5.5, 100.0], "from_unit": ["miles", "feet", "psi"], "to_unit": ["km", "meters", "kPa"], "res": [19.31, 1.68, 689.5]}),
    ("molar_mass", "units", "Molar mass (g/mol) of a chemical formula.",
     {"formula": "string"},
     "What's the molar mass of {formula}?",
     "Molar mass of {formula}: {res} g/mol.",
     {"formula": ["C6H12O6", "H2SO4", "NaCl"], "res": [180.16, 98.08, 58.44]}),
    ("balance_equation", "units", "Balance a chemical reaction equation.",
     {"equation": "string"},
     "Balance this reaction: {equation}.",
     "Balanced: {res}.",
     {"equation": ["H2 + O2 -> H2O", "Fe + O2 -> Fe2O3"], "res": ["2H2 + O2 -> 2H2O", "4Fe + 3O2 -> 2Fe2O3"]}),
    ("periodic_lookup", "units", "Look up a property of a chemical element.",
     {"element": "string", "property": "string"},
     "What is the {property} of {element}?",
     "{element} {property}: {res}.",
     {"element": ["tungsten", "argon", "carbon"], "property": ["melting point", "atomic number"], "res": ["3422 C", "18", "6"]}),
    # finance (non-toy)
    ("amortize_loan", "fin", "Monthly payment for an amortized loan.",
     {"principal": "number", "annual_rate": "number", "years": "integer"},
     "What's the monthly payment on a {principal} loan at {annual_rate}% over {years} years?",
     "Monthly payment: {res}.",
     {"principal": [250000, 18000, 5000], "annual_rate": [6.5, 4.9, 12.0], "years": [30, 5, 2], "res": ["$1580.17", "$338.62", "$235.37"]}),
    ("convert_currency", "fin", "Convert an amount between currencies.",
     {"amount": "number", "from_ccy": "string", "to_ccy": "string"},
     "Convert {amount} {from_ccy} to {to_ccy}.",
     "{amount} {from_ccy} = {res} {to_ccy}.",
     {"amount": [100, 2500, 49.99], "from_ccy": ["USD", "EUR", "GBP"], "to_ccy": ["JPY", "USD", "CHF"], "res": [15720, 2710, 56.3]}),
    ("estimate_tax", "fin", "Estimate income tax for a bracket.",
     {"income": "number", "country": "string"},
     "Roughly how much income tax on {income} in {country}?",
     "Estimated tax on {income} ({country}): {res}.",
     {"income": [85000, 42000, 150000], "country": ["US", "UK", "DE"], "res": ["$13,900", "£6,486", "€51,200"]}),
    ("compound_interest", "fin", "Future value with compound interest.",
     {"principal": "number", "rate": "number", "years": "integer"},
     "What does {principal} grow to at {rate}% compounded annually for {years} years?",
     "Future value: {res}.",
     {"principal": [10000, 500, 30000], "rate": [7.0, 3.5, 5.0], "years": [10, 20, 8], "res": ["$19,671", "$995", "$44,320"]}),
    # travel
    ("search_flights", "travel", "Find flights between two airports on a date.",
     {"origin": "string", "destination": "string", "date": "string"},
     "Find flights from {origin} to {destination} on {date}.",
     "{res} flights found {origin}->{destination} on {date}.",
     {"origin": ["SFO", "LHR", "NRT"], "destination": ["JFK", "CDG", "SIN"], "date": ["2026-08-12", "2026-09-03"], "res": [14, 6, 22]}),
    ("hotel_availability", "travel", "Check hotel room availability.",
     {"city": "string", "checkin": "string", "nights": "integer"},
     "Any hotels in {city} from {checkin} for {nights} nights?",
     "{res} hotels available in {city} from {checkin}.",
     {"city": ["Kyoto", "Porto", "Reykjavik"], "checkin": ["2026-07-20", "2026-10-01"], "nights": [3, 5, 2], "res": [48, 12, 7]}),
    ("visa_requirements", "travel", "Visa requirements between two countries.",
     {"passport": "string", "destination": "string"},
     "Does a {passport} passport need a visa for {destination}?",
     "{passport} -> {destination}: {res}.",
     {"passport": ["Canadian", "Indian", "Brazilian"], "destination": ["Japan", "Schengen", "Australia"], "res": ["visa-free 90 days", "visa required", "eVisitor required"]}),
    ("seat_map", "travel", "Show available seats on a flight.",
     {"flight": "string"},
     "Which seats are open on flight {flight}?",
     "Flight {flight}: {res} seats open.",
     {"flight": ["UA512", "AF1180", "SQ24"], "res": [31, 8, 64]}),
    # iot / smart home
    ("set_thermostat", "iot", "Set a thermostat target temperature.",
     {"room": "string", "celsius": "number"},
     "Set the {room} thermostat to {celsius} C.",
     "{room} thermostat now targeting {celsius} C ({res}).",
     {"room": ["living room", "nursery", "office"], "celsius": [21.5, 19.0, 23.0], "res": ["heating", "idle", "cooling"]}),
    ("lock_door", "iot", "Lock or unlock a smart door.",
     {"door": "string", "lock": "boolean"},
     "Please lock the {door} door.",
     "{door} door is now {res}.",
     {"door": ["front", "garage", "back"], "lock": [True, False], "res": ["locked", "unlocked"]}),
    ("camera_snapshot", "iot", "Capture a still from a security camera.",
     {"camera": "string"},
     "Grab a snapshot from the {camera} camera.",
     "Snapshot from {camera}: {res}.",
     {"camera": ["driveway", "porch", "backyard"], "res": ["no motion", "1 person detected", "package present"]}),
    ("energy_usage", "iot", "Report energy usage for a circuit.",
     {"circuit": "string", "period": "string"},
     "How much energy did {circuit} use {period}?",
     "{circuit} used {res} {period}.",
     {"circuit": ["HVAC", "kitchen", "EV charger"], "period": ["today", "this week"], "res": ["12.4 kWh", "88 kWh", "31 kWh"]}),
    # nlp (non-toy)
    ("summarize_document", "nlp", "Summarize a document to N sentences.",
     {"path": "string", "sentences": "integer"},
     "Summarize {path} in {sentences} sentences.",
     "Summary of {path} ({sentences} sentences): {res}.",
     {"path": ["report.pdf", "thesis.txt"], "sentences": [3, 5], "res": ["covers Q3 revenue and risks", "argues for the new method"]}),
    ("detect_language", "nlp", "Detect the language of a text snippet.",
     {"text": "string"},
     "What language is this: \"{text}\"?",
     "Detected language: {res}.",
     {"text": ["Wo ist der Bahnhof?", "Onde fica a praia?", "どこですか"], "res": ["German", "Portuguese", "Japanese"]}),
    ("extract_entities", "nlp", "Extract named entities from text.",
     {"text": "string"},
     "Pull the named entities from: \"{text}\".",
     "Entities: {res}.",
     {"text": ["Acme hired Dr. Lee in Berlin", "Pay $40 to Globex by Friday"], "res": ["Acme, Dr. Lee, Berlin", "$40, Globex, Friday"]}),
    ("sentiment_score", "nlp", "Score sentiment of a text from -1 to 1.",
     {"text": "string"},
     "How positive is this review: \"{text}\"?",
     "Sentiment score: {res}.",
     {"text": ["Loved every minute", "It was fine", "Total waste of money"], "res": [0.92, 0.05, -0.81]}),
    # data analytics
    ("pivot_table", "data", "Build a pivot table from a dataset.",
     {"dataset": "string", "index": "string", "value": "string"},
     "Pivot {dataset} by {index}, summing {value}.",
     "Pivoted {dataset}: {res} groups.",
     {"dataset": ["sales.csv", "events.parquet"], "index": ["region", "month"], "value": ["revenue", "count"], "res": [5, 12]}),
    ("join_datasets", "data", "Join two datasets on a key.",
     {"left": "string", "right": "string", "key": "string"},
     "Join {left} and {right} on {key}.",
     "Joined {left}+{right} on {key}: {res} rows.",
     {"left": ["orders", "users"], "right": ["customers", "sessions"], "key": ["customer_id", "user_id"], "res": [10432, 88210]}),
    ("detect_outliers", "data", "Detect outliers in a numeric column.",
     {"dataset": "string", "column": "string"},
     "Are there outliers in the {column} column of {dataset}?",
     "{dataset}.{column}: {res} outliers.",
     {"dataset": ["latency.csv", "prices.csv"], "column": ["ms", "usd"], "res": [3, 0, 17]}),
    ("forecast_series", "data", "Forecast a time series N steps ahead.",
     {"series": "string", "steps": "integer"},
     "Forecast {series} {steps} steps ahead.",
     "{series} forecast (+{steps}): {res}.",
     {"series": ["daily_signups", "weekly_churn"], "steps": [7, 4], "res": ["rising ~3%/wk", "flat", "declining"]}),
    # bio
    ("align_sequence", "bio", "Align two biological sequences.",
     {"seq_a": "string", "seq_b": "string"},
     "Align sequences {seq_a} and {seq_b}.",
     "Alignment score: {res}.",
     {"seq_a": ["ACGTAC", "MKTAYIA"], "seq_b": ["ACGTTC", "MKTAYLA"], "res": [28, 41]}),
    ("blast_search", "bio", "Search a sequence database for matches.",
     {"sequence": "string"},
     "Find database matches for {sequence}.",
     "{res} significant hits for {sequence}.",
     {"sequence": ["ATGGCGT", "MVLSPADK"], "res": [12, 3, 47]}),
    ("codon_translate", "bio", "Translate a DNA codon string to amino acids.",
     {"dna": "string"},
     "Translate the DNA {dna} to protein.",
     "{dna} -> {res}.",
     {"dna": ["ATGGCC", "TTTAAA"], "res": ["Met-Ala", "Phe-Lys"]}),
    ("gc_content", "bio", "Compute GC content percentage of a sequence.",
     {"sequence": "string"},
     "What's the GC content of {sequence}?",
     "GC content of {sequence}: {res}%.",
     {"sequence": ["ATGCGC", "AATTAA"], "res": [66.7, 0.0, 50.0]}),
    # music
    ("transpose_chords", "music", "Transpose a chord progression by semitones.",
     {"chords": "string", "semitones": "integer"},
     "Transpose {chords} up {semitones} semitones.",
     "{chords} +{semitones}: {res}.",
     {"chords": ["C G Am F", "Dm A7"], "semitones": [2, 5], "res": ["D A Bm G", "Gm D7"]}),
    ("detect_bpm", "music", "Detect tempo (BPM) of an audio file.",
     {"path": "string"},
     "What's the BPM of {path}?",
     "{path}: {res} BPM.",
     {"path": ["loop.wav", "track.mp3"], "res": [128, 92, 174]}),
    ("key_signature", "music", "Detect the musical key of an audio file.",
     {"path": "string"},
     "What key is {path} in?",
     "{path} is in {res}.",
     {"path": ["song.flac", "demo.wav"], "res": ["A minor", "G major", "E-flat major"]}),
    ("generate_scale", "music", "Generate notes of a scale.",
     {"root": "string", "mode": "string"},
     "Give me the {root} {mode} scale.",
     "{root} {mode}: {res}.",
     {"root": ["D", "F#"], "mode": ["dorian", "major"], "res": ["D E F G A B C", "F# G# A# B C# D# F"]}),
    # astronomy
    ("planet_position", "astro", "Right ascension/declination of a planet.",
     {"planet": "string", "date": "string"},
     "Where is {planet} on {date}?",
     "{planet} on {date}: {res}.",
     {"planet": ["Mars", "Jupiter", "Venus"], "date": ["2026-08-01", "2026-12-25"], "res": ["RA 5h12m, Dec +22", "RA 1h40m, Dec +9"]}),
    ("moon_phase", "astro", "Moon phase on a given date.",
     {"date": "string"},
     "What's the moon phase on {date}?",
     "Moon phase {date}: {res}.",
     {"date": ["2026-07-04", "2026-11-15"], "res": ["waxing gibbous", "new moon", "full moon"]}),
    ("star_rise_set", "astro", "Rise/set times of a star at a location.",
     {"star": "string", "city": "string"},
     "When does {star} rise over {city}?",
     "{star} over {city}: rises {res}.",
     {"star": ["Sirius", "Vega"], "city": ["Cairo", "Oslo"], "res": ["03:14", "21:50"]}),
    ("satellite_pass", "astro", "Next visible pass of a satellite.",
     {"satellite": "string", "city": "string"},
     "When is the next {satellite} pass over {city}?",
     "Next {satellite} pass over {city}: {res}.",
     {"satellite": ["ISS", "Hubble"], "city": ["Lima", "Tokyo"], "res": ["tonight 19:42", "tomorrow 05:08"]}),
    # networking
    ("ping_host", "net", "Measure round-trip latency to a host.",
     {"host": "string"},
     "What's the latency to {host}?",
     "{host}: {res} ms round-trip.",
     {"host": ["api.example.com", "db-1.internal"], "res": [23, 1, 88]}),
    ("dns_lookup", "net", "Resolve a hostname to IP records.",
     {"host": "string", "record": "string"},
     "Resolve the {record} record for {host}.",
     "{host} {record}: {res}.",
     {"host": ["example.com", "mail.corp"], "record": ["A", "MX"], "res": ["93.184.216.34", "10 mail.corp"]}),
    ("traceroute", "net", "Trace the network path to a host.",
     {"host": "string"},
     "Trace the route to {host}.",
     "Route to {host}: {res} hops.",
     {"host": ["8.8.8.8", "cdn.edge.net"], "res": [11, 7, 18]}),
    ("ssl_expiry", "net", "Days until a TLS certificate expires.",
     {"host": "string"},
     "When does the TLS cert for {host} expire?",
     "{host} certificate expires in {res} days.",
     {"host": ["example.com", "shop.internal"], "res": [62, 5, 311]}),
]

_TYPE_DEFAULTS = {"string": "", "number": 0, "integer": 0, "boolean": False}


def _build_catalog() -> dict[str, dict[str, Any]]:
    cat: dict[str, dict[str, Any]] = {}
    for name, domain, desc, params, ask, reply, samples in _CATALOG_RAW:
        cat[name] = {
            "domain": domain,
            "desc": desc,
            "params": params,
            "ask": ask,
            "reply": reply,
            "samples": samples,
        }
    return cat


_CATALOG = _build_catalog()
_DOMAINS: dict[str, list[str]] = {}
for _n, _e in _CATALOG.items():
    _DOMAINS.setdefault(_e["domain"], []).append(_n)


def _tool_schema(name: str) -> dict[str, Any]:
    e = _CATALOG[name]
    props = {p: {"type": t} for p, t in e["params"].items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": e["desc"],
            "parameters": {
                "type": "object",
                "properties": props,
                "required": list(e["params"].keys()),
            },
        },
    }


def _sample_args(name: str, rng: random.Random) -> dict[str, Any]:
    e = _CATALOG[name]
    args: dict[str, Any] = {}
    for p in e["params"]:
        choices = e["samples"].get(p)
        if choices:
            args[p] = rng.choice(choices)
        else:
            args[p] = _TYPE_DEFAULTS.get(e["params"][p], "")
    return args


def _fill(template: str, name: str, args: dict[str, Any], rng: random.Random) -> str:
    e = _CATALOG[name]
    ctx = dict(args)
    # supply any extra placeholders (e.g. {res}) from samples
    for key, choices in e["samples"].items():
        if key not in ctx:
            ctx[key] = rng.choice(choices)
    try:
        return template.format(**ctx)
    except Exception:
        return template


def _gen_synth_trace(rng: random.Random, idx: int) -> dict[str, Any]:
    """Build one synthetic agentic trace: offer many tools, call >=3 distinct."""
    all_names = list(_CATALOG.keys())
    offer_n = rng.randint(SYNTH_OFFER_MIN, min(SYNTH_OFFER_MAX, len(all_names)))
    # Spread offered tools across >=4 domains for genuine select-among-many.
    domains = list(_DOMAINS.keys())
    rng.shuffle(domains)
    offered: list[str] = []
    for d in domains:
        if len(offered) >= offer_n:
            break
        pick = rng.choice(_DOMAINS[d])
        if pick not in offered:
            offered.append(pick)
    # top up to offer_n from anywhere
    while len(offered) < offer_n:
        cand = rng.choice(all_names)
        if cand not in offered:
            offered.append(cand)
    rng.shuffle(offered)

    call_n = rng.randint(SYNTH_CALL_MIN, min(SYNTH_CALL_MAX, len(offered)))
    targets = rng.sample(offered, call_n)

    persona = rng.choice([
        "You are a capable assistant with access to many tools. Choose the single best tool for each request and call it with correct arguments.",
        "You are an automation agent. A broad toolset is available; select precisely the right tool per task.",
        "You are a tool-using assistant. Many tools are provided; pick the appropriate one for each user request.",
    ])
    messages: list[dict[str, Any]] = [{"role": "system", "content": persona}]
    for j, name in enumerate(targets):
        args = _sample_args(name, rng)
        user_q = _fill(_CATALOG[name]["ask"], name, args, rng)
        call_id = f"call_{idx}_{j}"
        messages.append({"role": "user", "content": user_q})
        lead = rng.choice([
            "I'll use the right tool for that.",
            "Let me handle that.",
            "On it.",
            "I'll look that up.",
        ])
        messages.append({
            "role": "assistant",
            "content": lead,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args},
            }],
        })
        result = _fill(_CATALOG[name]["reply"], name, args, rng)
        messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": result,
        })
    messages.append({
        "role": "assistant",
        "content": "Done — all " + str(call_n) + " requests handled with the appropriate tools.",
    })
    tools = [_tool_schema(n) for n in offered]
    return {"messages": messages, "tools": tools}


def _iter_synth_toolselect_texts(source: dict[str, Any], tokenizer) -> Iterator[str]:
    seed = int(source.get("seed", DEFAULT_SEED))
    count = int(source.get("count", SYNTH_TRACE_COUNT))
    for i in range(count):
        rng = random.Random(seed * 1_000_003 + i)
        trace = _gen_synth_trace(rng, i)
        try:
            text = tokenizer.apply_chat_template(
                trace["messages"],
                tools=trace["tools"],
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            continue
        if isinstance(text, str) and text.strip():
            yield text


MANIFEST: dict[str, Any] = {
    "schema": "prismaquant.calibration.diverse_v3_1",
    "version": "diverse-v3.1",
    "seed": DEFAULT_SEED,
    "row_count": DEFAULT_ROWS,
    "target_tokens": DEFAULT_TARGET_TOKENS,
    "mix": dict(MIX),
    "derived_from": "diverse-v3",
    "fable_diverse_min_called": FABLE_DIVERSE_MIN_CALLED,
    "synth_toolselect": {
        "method": "CPU templated agentic-trace synthesis (no model inference)",
        "offer_per_trace": [SYNTH_OFFER_MIN, SYNTH_OFFER_MAX],
        "call_per_trace": [SYNTH_CALL_MIN, SYNTH_CALL_MAX],
        "catalog_tools": len(_CATALOG),
        "catalog_domains": len(_DOMAINS),
        "rendered_via": "Qwen chat_template (messages+tools+tool_calls)",
        "note": "names disjoint from tool-eval-bench toy-tool universe (anti-overfit)",
    },
    "sources": {
        "prose": [
            {"dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train",
             "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "field": "text"},
        ],
        "code": [
            {"dataset": "bigcode/starcoderdata", "configs": ["python", "c", "cpp"], "split": "train",
             "revision": "9fc30b578cedaec69e47302df72cf00feed7c8c4", "note": "Primary; gated on this host."},
            {"dataset": "HSH-Intelligence/github-code-corpus-sample", "config": "default", "split": "train",
             "revision": "e77fb393858a90005371bdb28e9a5ff4fcd81eb8", "field": "code",
             "language_filter": ["python", "c", "cpp", "c++"]},
        ],
        "math": [
            {"dataset": "EleutherAI/proof-pile-2", "config": "algebraic-stack", "split": "train",
             "revision": "901a9273a770e9d4138c5ddd91802f9c5c6cdc4b", "note": "Primary; script datasets rejected."},
            {"dataset": "open-web-math/open-web-math", "config": "default", "split": "train",
             "revision": "fde8ef8de2300f5e778f56261843dab89f230815", "field": "text"},
        ],
        "multilingual": [
            {"dataset": "Muennighoff/flores200", "config": "all", "split": "dev",
             "revision": "9660f10339cfc46a369a4d95fccb301a739c3fa8", "note": "FLORES200 fallback."},
            {"dataset": "hlillemark/flores200_8_val_test", "split": "val",
             "revision": "4958a03c342fa1bbe9a38fd4bba6e423254f62f5", "streaming": False,
             "languages": ["eng_Latn", "dan_Latn", "deu_Latn", "fra_Latn", "spa_Latn", "ita_Latn", "nld_Latn", "por_Latn"]},
            {"dataset": "facebook/xnli", "config": "all_languages", "split": "train",
             "revision": "b8dd5d7af51114dbda02c0e3f6133f332186418e",
             "languages": ["ar", "bg", "de", "el", "en", "es", "fr", "hi", "ru", "sw", "th", "tr", "ur", "vi", "zh"],
             "note": "High-volume multilingual backstop."},
        ],
        "opencode": [
            {"dataset": "nvidia/OpenCodeInstruct", "config": "default", "split": "train",
             "revision": "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d", "fields": ["input", "output"],
             "note": "CC BY 4.0; text = input + '\\n\\n' + output."},
        ],
        "synth_toolselect": [
            {"dataset": "synthetic:multi_tool_selection", "seed": DEFAULT_SEED, "count": SYNTH_TRACE_COUNT,
             "format": "templated messages+tools rendered via Qwen chat_template",
             "select_rule": f"each trace OFFERS {SYNTH_OFFER_MIN}-{SYNTH_OFFER_MAX} distinct non-toy tools "
                            f"and CALLS {SYNTH_CALL_MIN}-{SYNTH_CALL_MAX} distinct tools.",
             "rationale": "deep, unbounded select-among-many signal beyond the 129 Fable called>=3 traces."},
        ],
        "fable": [
            {"dataset": "local:fable-all.jsonl", "path": DEFAULT_FABLE,
             "format": "messages+tools rendered via Qwen chat_template",
             "skip_rule": "skip toy-subset rows (anti-overfit); skip rows calling >=3 distinct (reserved for fable_diverse).",
             "toy_tool_count": len(TOOL_EVAL_BENCH_TOY_TOOLS)},
        ],
        "fable_diverse": [
            {"dataset": "local:fable-all.jsonl", "path": DEFAULT_FABLE,
             "format": "messages+tools rendered via Qwen chat_template",
             "select_rule": f"keep ONLY rows calling >={FABLE_DIVERSE_MIN_CALLED} distinct tools, minus toy-subset skip.",
             "rationale": "authentic high-tool-selection-diversity tail (~4.9% of fable-all)."},
        ],
    },
}


def quota_counts(total_rows: int) -> dict[str, int]:
    if total_rows < len(MIX):
        raise ValueError(f"total_rows must be at least {len(MIX)}")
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
    allowed = {str(lang).lower().replace("++", "pp") for lang in source.get("language_filter", [])}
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
                by_lang = {str(lang): text for lang, text in zip(lang_list, translations)
                           if isinstance(text, str) and text.strip()}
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
        if isinstance(source_text, str) and (not languages or str(src_lang) in languages):
            yield source_text
        if isinstance(target_text, str) and (not languages or str(tgt_lang) in languages):
            yield target_text


def _iter_opencode_texts(source: dict[str, Any]) -> Iterator[str]:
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
        name = fn.get("name") if isinstance(fn, dict) else None
        if name is None:
            name = t.get("name")
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _distinct_called(messages: Any) -> int:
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
    messages = row.get("messages")
    tools = row.get("tools")
    if not isinstance(messages, list) or not messages:
        return None
    names = _tool_names_of(tools)
    if names and names.issubset(TOOL_EVAL_BENCH_TOY_TOOLS):
        return None
    try:
        text = tokenizer.apply_chat_template(
            messages, tools=tools if isinstance(tools, list) else None,
            tokenize=False, add_generation_prompt=False,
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
    path = source.get("path", DEFAULT_FABLE)
    for row in _iter_fable_rows(path):
        if _distinct_called(row.get("messages")) >= FABLE_DIVERSE_MIN_CALLED:
            continue
        text = _render_fable_row(row, tokenizer)
        if text:
            yield text


def _iter_fable_diverse_texts(source: dict[str, Any], tokenizer) -> Iterator[str]:
    path = source.get("path", DEFAULT_FABLE)
    for row in _iter_fable_rows(path):
        if _distinct_called(row.get("messages")) < FABLE_DIVERSE_MIN_CALLED:
            continue
        text = _render_fable_row(row, tokenizer)
        if text:
            yield text


def iter_texts_with_fallbacks(domain: str, sources: list[dict[str, Any]], tokenizer=None) -> Iterator[tuple[str, str]]:
    errors: list[str] = []
    yielded_any = False
    for source in sources:
        dataset_id = str(source["dataset"])
        try:
            if domain == "code":
                iterator = _iter_code_texts(source)
            elif domain == "opencode":
                iterator = _iter_opencode_texts(source)
            elif domain == "synth_toolselect":
                iterator = _iter_synth_toolselect_texts(source, tokenizer)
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


def pack_token_windows(texts: Iterable[tuple[str, str]], tokenizer, *, domain: str,
                       needed: int, target_tokens: int, seed: int,
                       min_tokens: int | None = None) -> list[dict[str, str]]:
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
            f"only built {len(records)}/{needed} {domain} rows after exhausting all "
            f"configured sources; add a higher-volume fallback or lower --rows"
        )
    return records[:needed]


def build_records(tokenizer, *, rows: int, target_tokens: int, seed: int) -> tuple[list[dict[str, str]], dict[str, int]]:
    out: list[dict[str, str]] = []
    realized: dict[str, int] = {}
    for domain, needed in quota_counts(rows).items():
        print(f"[diverse-calib] collecting {domain}: {needed} rows", flush=True)
        texts = iter_texts_with_fallbacks(domain, MANIFEST["sources"][domain], tokenizer=tokenizer)
        recs = pack_token_windows(texts, tokenizer, domain=domain, needed=needed,
                                  target_tokens=target_tokens, seed=seed + len(out))
        realized[domain] = len(recs)
        out.extend(recs)
    random.Random(seed).shuffle(out)
    return out, realized


def write_jsonl(path: Path, records: list[dict[str, str]], *, tokenizer_path: str,
                realized: dict[str, int], target_tokens: int = DEFAULT_TARGET_TOKENS,
                seed: int = DEFAULT_SEED) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(MANIFEST)
    manifest["row_count"] = len(records)
    manifest["target_tokens"] = int(target_tokens)
    manifest["seed"] = int(seed)
    manifest["tokenizer"] = tokenizer_path
    manifest["mix_counts"] = {k: int(v) for k, v in realized.items()}
    manifest["records_sha256"] = _json_digest([_sha256_text(str(r.get("text", ""))) for r in records])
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

    for key in ("fable", "fable_diverse"):
        for src in MANIFEST["sources"][key]:
            src["path"] = args.fable

    from transformers import AutoTokenizer

    local_only = Path(args.tokenizer).exists()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=local_only)
    records, realized = build_records(tokenizer, rows=int(args.rows),
                                      target_tokens=int(args.target_tokens), seed=int(args.seed))
    write_jsonl(Path(args.output), records, tokenizer_path=str(args.tokenizer),
                realized=realized, target_tokens=int(args.target_tokens), seed=int(args.seed))
    print(f"[diverse-calib] wrote {len(records)} rows to {args.output} mix_counts={realized}", flush=True)
    return 0


if __name__ == "__main__":
    import os

    os._exit(main())
