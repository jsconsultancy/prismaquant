#!/usr/bin/env python3
"""build_dv41.py — diverse-v4.1 calibration corpus = diverse-v4 blended with FT-v2 (sft-v3)
rows rendered through the model's OWN chat template (tools in context), so the calib text
matches exactly what the serve path sees. Jason's idea 2026-07-16: calibrate the BASE quant
on the behaviors the fine-tune targeted (many-tool selection, proactive multistep, coding).

Blend: 160 diverse-v4 rows + 96 rendered sft-v3 rows = 256 total (identical calib cost to dv4).
Deterministic sampling; strips any __manifest__ header. Run in eugr-ft container:
  python3 /b.py --v4 /calib/diverse-v4-modelopt.jsonl --sft /data/qwen36-agentic-sft-v3.jsonl \
      --tok /base --out /out/diverse-v4.1-modelopt.jsonl
"""
import argparse, json, random
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument('--v4', required=True); ap.add_argument('--sft', required=True)
ap.add_argument('--tok', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--n_v4', type=int, default=160); ap.add_argument('--n_sft', type=int, default=96)
ap.add_argument('--seed', type=int, default=13)
a = ap.parse_args()
r = random.Random(a.seed)

v4 = [json.loads(l) for l in open(a.v4)]
v4 = [x for x in v4 if 'text' in x]              # drop __manifest__ header if present
sft = [json.loads(l) for l in open(a.sft)]
tok = AutoTokenizer.from_pretrained(a.tok, trust_remote_code=True)

r.shuffle(v4); r.shuffle(sft)
rows = [{'text': x['text']} for x in v4[:a.n_v4]]
rendered = skipped = 0
for x in sft:
    if rendered >= a.n_sft: break
    try:
        t = tok.apply_chat_template(x['messages'], tools=x.get('tools') or None,
                                    tokenize=False, add_generation_prompt=False)
        rows.append({'text': t}); rendered += 1
    except Exception:
        skipped += 1
r.shuffle(rows)
with open(a.out, 'w') as f:
    for row in rows: f.write(json.dumps(row) + '\n')
lens = sorted(len(x['text']) for x in rows)
print(f'wrote {len(rows)} rows ({a.n_v4} dv4 + {rendered} sft-rendered, {skipped} skipped) -> {a.out}')
print(f'text chars min/med/max: {lens[0]}/{lens[len(lens)//2]}/{lens[-1]}')
