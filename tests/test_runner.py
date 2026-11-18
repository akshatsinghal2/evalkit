import json

from evalkit import store
from evalkit.datasets import content_hash, load
from evalkit.evaluators.deterministic import exact_match
from evalkit.runner import run
from evalkit.schemas import Output


def test_run_stores_outputs_scores_and_tags(tmp_path):
    ds = tmp_path / "ds.jsonl"
    ds.write_text("\n".join(json.dumps(c) for c in [
        {"id": "a", "input": "q1", "reference": "yes", "tags": {"lang": "en"}},
        {"id": "b", "input": "q2", "reference": "yes", "tags": {"lang": "hinglish"}},
    ]))
    seen = []

    def target(query):
        seen.append(query)
        return Output(text="yes" if query == "q1" else "no")

    conn = store.connect(tmp_path / "runs.db")
    run_id = run(ds, target, "v1", {"exact": exact_match}, conn)

    assert seen == ["q1", "q2"]  # target gets the input only, never the reference
    meta, results = store.load_run(conn, run_id)
    assert meta["variant"] == "v1"
    assert meta["dataset_hash"] == content_hash(load(ds))
    assert results["a"].scores["exact"].passed and not results["b"].scores["exact"].passed
    assert results["b"].tags == {"lang": "hinglish"}
    assert results["a"].output.latency_ms >= 0  # measured by the runner


def test_run_keeps_target_reported_latency(tmp_path):
    ds = tmp_path / "ds.jsonl"
    ds.write_text(json.dumps({"id": "a", "input": "q", "reference": "x"}))
    conn = store.connect(tmp_path / "runs.db")
    run_id = run(ds, lambda q: Output(text="x", latency_ms=42.0), "v", {}, conn)
    assert store.load_run(conn, run_id)[1]["a"].output.latency_ms == 42.0
