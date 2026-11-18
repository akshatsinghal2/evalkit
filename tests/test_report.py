from functools import partial

import pytest

from evalkit import store
from evalkit.evaluators.retrieval import mrr, ndcg, recall_at_k
from evalkit.report import compare, regressions
from evalkit.runner import run
from evalkit.schemas import Output, RunResult, Score
from targets.stub_retriever import VARIANTS


def rr(case_id, lang, value, passed):
    return RunResult(case_id=case_id, tags={"lang": lang}, output=Output(),
                     scores={"m": Score(value=value, passed=passed)})


def test_compare_hand_built_runs(tmp_path):
    conn = store.connect(tmp_path / "runs.db")
    store.save_run(conn, "base", "v1", "ds", "h", [rr("a", "en", 1.0, True), rr("b", "hi", 0.5, False)])
    store.save_run(conn, "new", "v2", "ds", "h", [rr("a", "en", 0.0, False), rr("b", "hi", 1.0, True)])

    _, base = store.load_run(conn, "base")
    _, new = store.load_run(conn, "new")
    assert regressions(base, new) == [("a", "m")]  # b improved, not a regression

    text = compare(conn, "base", "new")
    lines = text.splitlines()
    # overall mean: base (1 + 0.5)/2 = 0.75, new (0 + 1)/2 = 0.5, delta -0.25; passes 1/2 each
    assert any(ln.split() == ["m", "0.7500", "0.5000", "-0.2500", "1/2", "1/2"] for ln in lines)
    # slices: en 1 -> 0, hi 0.5 -> 1
    assert any(ln.split() == ["lang=en", "m", "1", "1.0000", "0.0000", "-1.0000"] for ln in lines)
    assert any(ln.split() == ["lang=hi", "m", "1", "0.5000", "1.0000", "+0.5000"] for ln in lines)
    assert "regressions (passed in base, failed in new): 1" in text
    assert "WARNING" not in text


def test_compare_warns_on_different_datasets(tmp_path):
    conn = store.connect(tmp_path / "runs.db")
    store.save_run(conn, "base", "v1", "ds", "h1", [rr("a", "en", 1.0, True), rr("x", "en", 1.0, True)])
    store.save_run(conn, "new", "v2", "ds", "h2", [rr("a", "en", 1.0, True)])
    text = compare(conn, "base", "new")
    assert "WARNING: runs used different dataset contents" in text
    assert "cases only in base: 1, only in new: 0" in text


def test_compare_no_shared_cases(tmp_path):
    conn = store.connect(tmp_path / "runs.db")
    store.save_run(conn, "base", "v1", "ds", "h", [rr("a", "en", 1.0, True)])
    store.save_run(conn, "new", "v2", "ds", "h", [rr("b", "en", 1.0, True)])
    with pytest.raises(ValueError, match="no case ids"):
        compare(conn, "base", "new")


EVALUATORS = {
    "recall_at_3": partial(recall_at_k, k=3, threshold=1.0),
    "mrr_at_3": partial(mrr, k=3, threshold=1.0),
    "ndcg_at_3": partial(ndcg, k=3, threshold=0.8),
}


def test_stub_variants_end_to_end(tmp_path):
    # Baseline ranks every relevant doc first. no_synonyms drops Hinglish expansion:
    #   c07 "razorpay pe paisa wapas ..." only "razorpay" matches -> 4-way tie, by id the
    #       refunds doc lands at rank 3: recall@3 = 1 (pass), RR = 1/3, nDCG = 1/log2(4) = 0.5
    #   c09 "customer ko paisa wapas ..." nothing matches -> empty -> all 0
    #   c08, c10 still contain English words that rank the right doc first.
    conn = store.connect(tmp_path / "runs.db")
    base_id = run("datasets/sample_v1.jsonl", VARIANTS["baseline"], "baseline", EVALUATORS, conn)
    new_id = run("datasets/sample_v1.jsonl", VARIANTS["no_synonyms"], "no_synonyms", EVALUATORS, conn)
    _, base = store.load_run(conn, base_id)
    _, new = store.load_run(conn, new_id)

    assert all(s.passed for r in base.values() for s in r.scores.values())
    assert regressions(base, new) == [
        ("c07", "mrr_at_3"), ("c07", "ndcg_at_3"),
        ("c09", "mrr_at_3"), ("c09", "ndcg_at_3"), ("c09", "recall_at_3"),
    ]
    lines = compare(conn, base_id, new_id).splitlines()
    # new means over 10 cases: recall 9/10; MRR (8 + 1/3)/10; nDCG (8 + 0.5)/10
    assert any(ln.split() == ["recall_at_3", "1.0000", "0.9000", "-0.1000", "10/10", "9/10"] for ln in lines)
    assert any(ln.split() == ["mrr_at_3", "1.0000", "0.8333", "-0.1667", "10/10", "8/10"] for ln in lines)
    assert any(ln.split() == ["ndcg_at_3", "1.0000", "0.8500", "-0.1500", "10/10", "8/10"] for ln in lines)
    # English slice untouched; Hinglish MRR (1 + 1/3 + 0 + 1)/4 = 0.5833
    assert any(ln.split() == ["lang=en", "mrr_at_3", "6", "1.0000", "1.0000", "+0.0000"] for ln in lines)
    assert any(ln.split() == ["lang=hinglish", "mrr_at_3", "4", "1.0000", "0.5833", "-0.4167"] for ln in lines)
