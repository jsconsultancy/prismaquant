#!/usr/bin/env python3
"""P0 keyhole fix: env-gated calibration-window controls in load_calibration.

PRISMAQUANT_CALIB_WINDOW_ANCHOR=head  -> windows anchor at token 0 (a
    system+<tools> prefix is never sliced off).
PRISMAQUANT_CALIB_PAD_SHORT=1         -> rows shorter than seqlen become
    EOS-padded standalone samples instead of falling into the cross-row
    packing path (which destroys trace boundaries).
Defaults preserve the historical byte-stable behavior exactly.
Idempotent."""
import pathlib
import sys

P = pathlib.Path("/home/jason/prismaquant-fork/prismaquant/sensitivity_probe.py")
s = P.read_text()

MARK = "PRISMAQUANT_CALIB_WINDOW_ANCHOR"
if MARK in s:
    print("calib-window patch already applied — skipping")
    sys.exit(0)

old = """    random.seed(calib_seed)
    samples = []
    for t in texts:
        ids = tokenizer(t, return_tensors="pt", truncation=False).input_ids
        if ids.size(1) < seqlen:
            continue
        start = random.randint(0, ids.size(1) - seqlen)
        samples.append(ids[0, start:start + seqlen])
        if len(samples) >= n_samples:
            break
"""

new = """    random.seed(calib_seed)
    # Keyhole fix (2026-07-03): calibration rows are curated ~target-token
    # windows; a RANDOM window start slices through system+<tools> blocks and
    # a hard `< seqlen` skip drops curated rows into cross-row packing.
    # Both behaviors are env-gated; defaults are byte-identical to history.
    import os as _os
    _anchor_head = _os.environ.get("PRISMAQUANT_CALIB_WINDOW_ANCHOR", "random") == "head"
    _pad_short = _os.environ.get("PRISMAQUANT_CALIB_PAD_SHORT", "0") == "1"
    _eos_pad = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    samples = []
    for t in texts:
        ids = tokenizer(t, return_tensors="pt", truncation=False).input_ids
        if ids.size(1) < seqlen:
            if _pad_short and ids.size(1) >= seqlen // 2:
                _row = ids[0].tolist() + [_eos_pad] * (seqlen - ids.size(1))
                samples.append(torch.tensor(_row, dtype=torch.long))
                if len(samples) >= n_samples:
                    break
            continue
        start = 0 if _anchor_head else random.randint(0, ids.size(1) - seqlen)
        samples.append(ids[0, start:start + seqlen])
        if len(samples) >= n_samples:
            break
"""

n = s.count(old)
if n != 1:
    print(f"ERROR: expected exactly 1 anchor, found {n}", file=sys.stderr)
    sys.exit(1)
P.write_text(s.replace(old, new))
print("calib-window keyhole patch applied to load_calibration")
