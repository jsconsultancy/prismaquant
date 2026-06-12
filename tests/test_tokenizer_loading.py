"""Tests for the shared fix_mistral_regex tokenizer loader."""
from __future__ import annotations

import pytest

import transformers

from prismaquant import tokenizer_loading as tl


class _Recorder:
    def __init__(self, accept_flag: bool):
        self.accept_flag = accept_flag
        self.calls: list[dict] = []

    def __call__(self, path, **kwargs):
        self.calls.append(dict(kwargs))
        if "fix_mistral_regex" in kwargs and not self.accept_flag:
            raise TypeError(
                "from_pretrained() got an unexpected keyword argument "
                "'fix_mistral_regex'"
            )
        return ("tok", path, kwargs)


def test_flag_passed_when_supported(monkeypatch):
    rec = _Recorder(accept_flag=True)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", rec)
    tok, path, kwargs = tl.load_tokenizer("/m", trust_remote_code=True)
    assert kwargs["fix_mistral_regex"] is True
    assert kwargs["trust_remote_code"] is True
    assert len(rec.calls) == 1


def test_falls_back_when_flag_rejected(monkeypatch):
    rec = _Recorder(accept_flag=False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", rec)
    tok, path, kwargs = tl.load_tokenizer("/m", trust_remote_code=True)
    assert "fix_mistral_regex" not in kwargs
    assert len(rec.calls) == 2, "one rejected attempt, one clean retry"


def test_unrelated_typeerror_propagates(monkeypatch):
    def boom(path, **kwargs):
        raise TypeError("something else entirely")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", boom)
    with pytest.raises(TypeError, match="something else"):
        tl.load_tokenizer("/m")
