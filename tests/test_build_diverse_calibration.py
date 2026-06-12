"""Tests for tools/build_diverse_calibration.py source fallback semantics.

Regression context: in production a small FLORES mirror yielded a handful of
multilingual rows and then exhausted; the old iter_texts_with_fallbacks
stopped after the first source that yielded anything, so the configured
fallback never fired and the build died at 20/52 rows.  The contract under
test: sources are consumed sequentially until the caller's quota is met, a
later source is only touched when earlier ones exhaust or fail, and the
builder raises only when every source is exhausted.
"""
from __future__ import annotations

import pytest

from tools import build_diverse_calibration as bdc


class FakeTokenizer:
    """One token per whitespace-separated word; decode joins them back."""

    eos_token_id = 0

    def __init__(self):
        self.vocab: dict[int, str] = {0: "<eos>"}
        self.ids: dict[str, int] = {"<eos>": 0}

    def encode(self, text, add_special_tokens=False):
        out = []
        for word in str(text).split():
            if word not in self.ids:
                idx = len(self.ids)
                self.ids[word] = idx
                self.vocab[idx] = word
            out.append(self.ids[word])
        return out

    def decode(self, ids, skip_special_tokens=True):
        words = [self.vocab.get(int(i), "") for i in ids]
        if skip_special_tokens:
            words = [w for w in words if w != "<eos>"]
        return " ".join(w for w in words if w)


def _sources(*names):
    return [{"dataset": n, "revision": "r0"} for n in names]


def _patch_streams(monkeypatch, streams: dict[str, object], calls: list[str]):
    """Replace _load_dataset_stream with an in-memory fake.

    streams maps dataset id -> list of rows | Exception to raise.
    calls records the order dataset loaders were actually invoked.
    """

    def fake_load(source):
        name = str(source["dataset"])
        calls.append(name)
        value = streams[name]
        if isinstance(value, Exception):
            raise value
        return iter(value)

    monkeypatch.setattr(bdc, "_load_dataset_stream", fake_load)


def test_fallback_continues_after_partial_primary(monkeypatch):
    calls: list[str] = []
    _patch_streams(monkeypatch, {
        "small/primary": [{"text": "alpha one"}, {"text": "alpha two"}],
        "big/fallback": [{"text": f"beta {i}"} for i in range(50)],
    }, calls)
    got = list(bdc.iter_texts_with_fallbacks("prose", _sources("small/primary", "big/fallback")))
    assert [t for t, _ in got[:2]] == ["alpha one", "alpha two"]
    assert len(got) == 52
    assert {src for _, src in got} == {"small/primary", "big/fallback"}
    assert calls == ["small/primary", "big/fallback"]


def test_sufficient_primary_never_touches_fallback(monkeypatch):
    calls: list[str] = []
    _patch_streams(monkeypatch, {
        "big/primary": [{"text": f"row {i} pad pad pad"} for i in range(100)],
        "never/used": RuntimeError("must not be loaded"),
    }, calls)
    stream = bdc.iter_texts_with_fallbacks("prose", _sources("big/primary", "never/used"))
    tok = FakeTokenizer()
    records = bdc.pack_token_windows(
        stream, tok, domain="prose", needed=4, target_tokens=8, seed=1,
    )
    assert len(records) == 4
    assert calls == ["big/primary"], "quota met from primary; fallback loader must not fire"


def test_failing_primary_falls_through_to_next(monkeypatch):
    calls: list[str] = []
    _patch_streams(monkeypatch, {
        "broken/primary": RuntimeError("gated dataset"),
        "good/fallback": [{"text": "hello world"}],
    }, calls)
    got = list(bdc.iter_texts_with_fallbacks("prose", _sources("broken/primary", "good/fallback")))
    assert got == [("hello world", "good/fallback")]


def test_all_sources_dead_raises_with_causes(monkeypatch):
    calls: list[str] = []
    _patch_streams(monkeypatch, {
        "a/x": RuntimeError("boom-a"),
        "b/y": RuntimeError("boom-b"),
    }, calls)
    with pytest.raises(RuntimeError) as exc:
        list(bdc.iter_texts_with_fallbacks("prose", _sources("a/x", "b/y")))
    assert "boom-a" in str(exc.value) and "boom-b" in str(exc.value)


def test_pack_shortfall_message_names_domain_and_remedy(monkeypatch):
    calls: list[str] = []
    _patch_streams(monkeypatch, {"only/source": [{"text": "tiny corpus here"}]}, calls)
    stream = bdc.iter_texts_with_fallbacks("multilingual", _sources("only/source"))
    tok = FakeTokenizer()
    with pytest.raises(RuntimeError) as exc:
        bdc.pack_token_windows(
            stream, tok, domain="multilingual", needed=10, target_tokens=64, seed=1,
        )
    msg = str(exc.value)
    assert "multilingual" in msg and "exhausting" in msg and "MANIFEST" in msg


def test_manifest_multilingual_has_high_volume_backstop():
    sources = bdc.MANIFEST["sources"]["multilingual"]
    assert sources[-1]["dataset"] == "facebook/xnli"
    assert sources[-1]["revision"]
    assert len(sources[-1]["languages"]) >= 8
    # Upstream order preserved: FLORES mirrors stay primary.
    assert "flores" in sources[0]["dataset"].lower()
