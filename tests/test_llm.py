from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from evalkit import llm


class Answer(BaseModel):
    ok: bool


def fake_client(monkeypatch, text, version=llm.MODEL):
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text=text, model_version=version)

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(llm, "_client", lambda: client)
    return calls


def test_structured_output_at_temperature_zero(monkeypatch):
    calls = fake_client(monkeypatch, '{"ok": true}')
    assert llm.complete("sys", "user", Answer) == Answer(ok=True)
    assert calls[0]["model"] == llm.MODEL
    config = calls[0]["config"]
    assert config.temperature == 0
    assert config.response_mime_type == "application/json"
    assert config.response_schema is Answer


@pytest.mark.parametrize("text", [None, "", "not json", '{"wrong": 1}'])
def test_malformed_output_raises(monkeypatch, text):
    fake_client(monkeypatch, text)
    with pytest.raises(ValueError, match="invalid structured output"):
        llm.complete("s", "u", Answer)


def test_rerouted_model_raises(monkeypatch):
    fake_client(monkeypatch, '{"ok": true}', version=llm.MODEL + "-lite")
    with pytest.raises(ValueError, match="answered by"):
        llm.complete("s", "u", Answer)


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm._client.cache_clear()
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        llm.complete("s", "u", Answer)
