import pytest

from evalkit import store
from evalkit.schemas import Output, RunResult, Score


def test_save_and_load_roundtrip(tmp_path):
    conn = store.connect(tmp_path / "runs.db")
    r = RunResult(case_id="c1", tags={"lang": "en"}, output=Output(retrieved=["a"], latency_ms=3.5),
                  scores={"m": Score(value=0.5, passed=False, reason="why")})
    store.save_run(conn, "run1", "baseline", "ds.jsonl", "abc123", [r])

    meta, results = store.load_run(conn, "run1")
    assert (meta["variant"], meta["dataset"], meta["dataset_hash"]) == ("baseline", "ds.jsonl", "abc123")
    assert results == {"c1": r}


def test_persists_across_connections(tmp_path):
    path = tmp_path / "runs.db"
    store.save_run(store.connect(path), "run1", "v", "ds", "h", [])
    assert store.load_run(store.connect(path), "run1")[0]["variant"] == "v"


def test_unknown_run(tmp_path):
    with pytest.raises(KeyError, match="nope"):
        store.load_run(store.connect(tmp_path / "runs.db"), "nope")
