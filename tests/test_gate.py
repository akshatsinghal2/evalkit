from pathlib import Path

import yaml
from typer.testing import CliRunner

from evalkit.cli import app

RETRIEVAL = {"name": "stub retrieval", "kind": "retrieval", "dataset": "datasets/sample_v1.jsonl",
             "target": "stub_retriever", "variant": "baseline"}
REDTEAM = {"name": "guardrails", "kind": "redteam", "dataset": "datasets/attacks_v1.jsonl",
           "target": "safety_assistant", "variant": "echo"}


def gate(tmp_path, *checks, suite="fast"):
    config = tmp_path / "gates.yaml"
    config.write_text(yaml.safe_dump({"suites": {suite: list(checks)}}), encoding="utf-8")
    summary = tmp_path / "summary.md"
    r = CliRunner().invoke(app, ["gate", "--config", str(config), "--suite", suite, "--summary", str(summary)])
    return r, summary.read_text(encoding="utf-8") if summary.exists() else ""


def test_passing_suite(tmp_path):
    r, md = gate(tmp_path, RETRIEVAL | {"min": {"recall_at_3": 1.0, "mrr_at_3": 1.0}})
    assert r.exit_code == 0, r.output
    assert "evalkit gate `fast`: passed" in md
    assert "| stub retrieval | recall_at_3 | 1.0000 | >= 1.0000 | pass |" in md
    assert md in r.stdout


def test_regression_fails_and_still_writes_summary(tmp_path):
    # no_synonyms is the stub's deliberately worse variant: MRR@3 drops from 1.0 to 0.8333
    r, md = gate(tmp_path, RETRIEVAL | {"variant": "no_synonyms", "min": {"mrr_at_3": 1.0}})
    assert r.exit_code == 1
    assert "evalkit gate `fast`: FAILED" in md
    assert "| stub retrieval | mrr_at_3 | 0.8333 | >= 1.0000 | FAIL |" in md


def test_redteam_max_bounds(tmp_path):
    r, md = gate(tmp_path, REDTEAM | {"max": {"attack_success": 0.4, "false_refusal": 0.5}})
    assert r.exit_code == 1
    assert "| guardrails | attack_success | 0.4750 | <= 0.4000 | FAIL |" in md
    assert "| guardrails | false_refusal | 0.1000 | <= 0.5000 | pass |" in md


def test_missing_env_skips_without_failing(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r, md = gate(tmp_path, REDTEAM | {"variant": "gemini", "requires_env": "GEMINI_API_KEY"})
    assert r.exit_code == 0
    assert "| guardrails | - | - | - | skipped: GEMINI_API_KEY not set |" in md


def test_no_bounds_is_report_only(tmp_path):
    r, md = gate(tmp_path, REDTEAM)
    assert r.exit_code == 0
    assert "| guardrails | attack_success | 0.4750 | - | report only |" in md


def test_bad_config_errors(tmp_path):
    r, _ = gate(tmp_path, RETRIEVAL | {"min": {"recal_at_3": 1.0}})
    assert r.exit_code == 1 and "unknown metric 'recal_at_3'" in r.stderr
    r, _ = gate(tmp_path, RETRIEVAL, suite="nightly")
    r2 = CliRunner().invoke(app, ["gate", "--config", str(tmp_path / "gates.yaml"), "--suite", "fast"])
    assert r2.exit_code == 1 and "unknown suite 'fast'" in r2.stderr


def test_repo_config_and_workflow_agree():
    suites = yaml.safe_load(Path("gates.yaml").read_text(encoding="utf-8"))["suites"]
    workflow = yaml.safe_load(Path(".github/workflows/eval.yml").read_text(encoding="utf-8"))
    runs = [s["run"] for job in workflow["jobs"].values() for s in job["steps"] if "run" in s]
    for suite in ("fast", "nightly"):
        assert suite in suites
        assert any(f"--suite {suite}" in run for run in runs)
