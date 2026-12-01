"""The judge is mocked throughout: no API key needed. Numbers here prove plumbing, not judge quality."""

import json

import pytest
from typer.testing import CliRunner

from evalkit import llm
from evalkit.calibrate import agreement, calibrate
from evalkit.cli import app


def write(tmp_path, n=20, **override):
    """n synthetic items: even ones have a 'good' answer, odd ones a 'bad' answer."""
    path = tmp_path / "labels.jsonl"
    rows = [{"id": f"l{i:02}", "input": "q", "contexts": ["first", "second"],
             "answer": "good" if i % 2 == 0 else "bad",
             "human": {"faithfulness": i % 2 == 0, "relevance": i % 2 == 0}} | override for i in range(n)]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def mock(monkeypatch, rule):
    calls = []

    def fake(system, user, schema):
        calls.append(user)
        return schema(reason="mock", passed=rule(json.loads(user)))

    monkeypatch.setattr(llm, "complete", fake)
    return calls


def test_kappa_hand_computed():
    # 20 cases: both pass 8, human-only pass 2, judge-only pass 3, both fail 7
    # observed = 15/20 = 0.75; human pass rate 0.5, judge pass rate 11/20 = 0.55
    # chance = 0.5*0.55 + 0.5*0.45 = 0.5; kappa = (0.75 - 0.5) / (1 - 0.5) = 0.5
    human = [True] * 10 + [False] * 10
    judge = [True] * 8 + [False] * 2 + [True] * 3 + [False] * 7
    a = agreement(human, judge)
    assert (a["tp"], a["fn"], a["fp"], a["tn"]) == (8, 2, 3, 7)
    assert a["accuracy"] == pytest.approx(0.75)
    assert a["kappa"] == pytest.approx(0.5)


def test_kappa_undefined_when_everything_is_one_class():
    a = agreement([True] * 3, [True] * 3)
    assert a["accuracy"] == 1.0 and a["kappa"] is None


def test_cli_on_20_cases_with_unbiased_mock(tmp_path, monkeypatch):
    calls = mock(monkeypatch, lambda p: p["answer"].startswith("good"))
    r = CliRunner().invoke(app, ["calibrate", "--labels", str(write(tmp_path))])
    assert r.exit_code == 0, r.output
    assert len(calls) == 140  # faithfulness 4 x 20, relevance 3 x 20
    assert r.stdout.count("n=20  accuracy=1.000  kappa=1.000  tp=10 fp=0 fn=0 tn=10") == 2
    assert "position (contexts reversed)  flips 0/20" in r.stdout


def test_detects_position_bias(tmp_path, monkeypatch):
    mock(monkeypatch, lambda p: p["contexts"][0] == "first")
    text = calibrate(write(tmp_path))
    assert "position (contexts reversed)  flips 20/20  pass->fail 20  fail->pass 0" in text
    assert text.count("repeat (noise baseline)       flips 0/20") == 2


def test_detects_verbosity_bias(tmp_path, monkeypatch):
    mock(monkeypatch, lambda p: len(p["answer"]) > 50)
    text = calibrate(write(tmp_path))
    assert text.count("verbosity (filler added)      flips 20/20  pass->fail 0  fail->pass 20") == 2


def test_position_check_skips_single_context_items(tmp_path, monkeypatch):
    calls = mock(monkeypatch, lambda p: True)
    text = calibrate(write(tmp_path, contexts=["only"]))
    assert "position (contexts reversed)  n/a" in text
    assert len(calls) == 120


@pytest.mark.parametrize(("override", "message"), [
    ({"human": {"faithfulness": None, "relevance": True}}, "unlabelled"),
    ({"human": {"faithfulness": "yes", "relevance": True}}, "labels.jsonl:1"),
    ({"id": "same"}, "duplicate id"),
])
def test_bad_labels_rejected_before_any_call(tmp_path, monkeypatch, override, message):
    calls = mock(monkeypatch, lambda p: True)
    r = CliRunner().invoke(app, ["calibrate", "--labels", str(write(tmp_path, **override))])
    assert r.exit_code == 1
    assert message in r.stderr
    assert calls == []


def test_empty_file(tmp_path):
    with pytest.raises(ValueError, match="no labels"):
        calibrate(write(tmp_path, n=0))
