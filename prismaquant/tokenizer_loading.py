"""Shared tokenizer loading with the transformers>=5 Mistral-regex fix.

transformers 5.x warns when certain tokenizers (Qwen3.x among them) load
with an incorrect pre-tokenization regex::

    The tokenizer you are loading ... with an incorrect regex pattern ...
    This will lead to incorrect tokenization. You should set the
    `fix_mistral_regex=True` flag when loading this tokenizer ...

Every PrismaQuant stage tokenizes calibration text, so a wrong regex
skews probe/cost/KL measurements and the calibrated activation scales
baked into exports.  All tokenizer loads route through
:func:`load_tokenizer` so the fix applies uniformly, with a graceful
fallback for transformers versions / tokenizer classes that do not
accept the kwarg.
"""
from __future__ import annotations

_WARNED = False


def load_tokenizer(path, **kwargs):
    """``AutoTokenizer.from_pretrained`` with ``fix_mistral_regex=True``.

    Falls back to a plain load when the installed transformers (or the
    specific tokenizer class) rejects the kwarg, so older environments
    keep working unchanged.
    """
    global _WARNED
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(path, fix_mistral_regex=True, **kwargs)
    except TypeError as exc:
        if "fix_mistral_regex" not in str(exc):
            raise
        if not _WARNED:
            print(
                "[tokenizer] installed transformers does not accept "
                "fix_mistral_regex; loading without it",
                flush=True,
            )
            _WARNED = True
        return AutoTokenizer.from_pretrained(path, **kwargs)
