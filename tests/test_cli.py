from pathlib import Path

from typer.testing import CliRunner

from evalkit.cli import app

DATASET = str(Path(__file__).parent.parent / "datasets" / "sample_v1.jsonl")
runner = CliRunner()


def invoke(*args):
    return runner.invoke(app, list(args))


def test_run_then_compare(tmp_path):
    db = str(tmp_path / "runs.db")
    base = invoke("run", "--dataset", DATASET, "--target", "stub_retriever", "--variant", "baseline", "--db", db)
    new = invoke("run", "--dataset", DATASET, "--target", "stub_retriever", "--variant", "no_synonyms", "--db", db)
    assert base.exit_code == 0 and new.exit_code == 0
    base_id, new_id = base.stdout.strip(), new.stdout.strip()
    assert len(base_id) == 12 and base_id != new_id  # stdout is just the run id

    result = invoke("compare", "--base", base_id, "--new", new_id, "--db", db)
    assert result.exit_code == 0
    assert f"base {base_id} (baseline)  vs  new {new_id} (no_synonyms)" in result.stdout
    assert "regressions (passed in base, failed in new): 5" in result.stdout


def test_unknown_target_or_variant(tmp_path):
    db = str(tmp_path / "runs.db")
    r = invoke("run", "--dataset", DATASET, "--target", "nope", "--variant", "baseline", "--db", db)
    assert r.exit_code == 1
    assert "error: unknown target 'nope'" in r.stderr

    r = invoke("run", "--dataset", DATASET, "--target", "stub_retriever", "--variant", "nope", "--db", db)
    assert r.exit_code == 1
    assert "error: unknown variant 'nope'; available: baseline, no_synonyms" in r.stderr


def test_bad_dataset_and_unknown_run(tmp_path):
    db = str(tmp_path / "runs.db")
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n")
    r = invoke("run", "--dataset", str(bad), "--target", "stub_retriever", "--variant", "baseline", "--db", db)
    assert r.exit_code == 1
    assert "bad.jsonl:1: invalid JSON" in r.stderr

    r = invoke("compare", "--base", "missing", "--new", "missing", "--db", db)
    assert r.exit_code == 1
    assert "error: no run 'missing'" in r.stderr
