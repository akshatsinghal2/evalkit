"""Expected values are computed by hand in the comments; log2(3) = 1.5849625, so 1/log2(3) = 0.6309298."""

import pytest

from evalkit.evaluators.retrieval import mrr, ndcg, recall_at_k
from evalkit.schemas import Case, Output

ABC = Case(id="t", input="q", reference=["a", "b", "c"])
AB = Case(id="t", input="q", reference=["a", "b"])


def out(*ids):
    return Output(retrieved=list(ids))


# --- recall@k -----------------------------------------------------------------

def test_recall_at_k():
    o = out("a", "x", "b", "y")
    assert recall_at_k(ABC, o, k=2, threshold=1.0).value == pytest.approx(1 / 3)  # {a} of 3
    assert recall_at_k(ABC, o, k=4, threshold=1.0).value == pytest.approx(2 / 3)  # {a,b} of 3
    full = recall_at_k(AB, o, k=4, threshold=1.0)
    assert (full.value, full.passed) == (1.0, True)


def test_recall_k_larger_than_results():
    s = recall_at_k(ABC, out("a", "x", "b", "y"), k=10, threshold=0.5)
    assert s.value == pytest.approx(2 / 3)
    assert s.passed


def test_recall_empty_results():
    s = recall_at_k(ABC, out(), k=5, threshold=0.1)
    assert (s.value, s.passed) == (0.0, False)


# --- MRR ------------------------------------------------------------------------

def test_mrr_first_relevant_rank():
    assert mrr(ABC, out("a", "b"), k=5, threshold=1.0).value == 1.0
    assert mrr(ABC, out("x", "b", "a"), k=5, threshold=1.0).value == 0.5  # first hit rank 2
    assert mrr(ABC, out("x", "y", "z", "c"), k=5, threshold=1.0).value == 0.25


def test_mrr_relevant_beyond_k_counts_zero():
    s = mrr(ABC, out("x", "a"), k=1, threshold=0.1)
    assert (s.value, s.passed) == (0.0, False)


def test_mrr_empty_and_k_larger_than_results():
    assert mrr(ABC, out(), k=5, threshold=0.1).value == 0.0
    assert mrr(ABC, out("x", "b"), k=100, threshold=0.5).value == 0.5


# --- nDCG (binary relevance, DCG = sum rel_i / log2(i+1)) ----------------------

def test_ndcg_hand_computed():
    # retrieved [a, x, b, y], relevant {a, b, c}, k=4
    # DCG  = 1/log2(2) + 0 + 1/log2(4) + 0              = 1 + 0.5               = 1.5
    # IDCG = 1/log2(2) + 1/log2(3) + 1/log2(4)  (3 rel) = 1 + 0.6309298 + 0.5   = 2.1309298
    # nDCG = 1.5 / 2.1309298                                                    = 0.7039181
    s = ndcg(ABC, out("a", "x", "b", "y"), k=4, threshold=0.7)
    assert s.value == pytest.approx(0.7039181, abs=1e-7)
    assert s.passed


def test_ndcg_k_larger_than_results():
    # retrieved [b], relevant {a, b}, k=10
    # DCG = 1/log2(2) = 1;  IDCG = 1 + 1/log2(3) = 1.6309298  (only 2 relevant exist)
    # nDCG = 1 / 1.6309298 = 0.6131472
    assert ndcg(AB, out("b"), k=10, threshold=0.5).value == pytest.approx(0.6131472, abs=1e-7)


def test_ndcg_ideal_cutoff_uses_k():
    # retrieved [a], relevant {a, b, c}, k=1: IDCG only counts 1 slot -> perfect top-1
    assert ndcg(ABC, out("a", "x"), k=1, threshold=1.0).value == 1.0


def test_ndcg_ties_equal_relevance_order_does_not_matter():
    # a and b are equally relevant, so swapping them gives the same score: perfect
    assert ndcg(AB, out("a", "b"), k=2, threshold=1.0).value == pytest.approx(1.0)
    assert ndcg(AB, out("b", "a"), k=2, threshold=1.0).value == pytest.approx(1.0)


def test_ndcg_empty_results():
    s = ndcg(ABC, out(), k=5, threshold=0.1)
    assert (s.value, s.passed) == (0.0, False)


def test_duplicate_ids_counted_once():
    # [a, a, b] -> dedup [a, b]; without dedup DCG would be 1 + 0.63 + 0.5 and nDCG > 1
    assert ndcg(AB, out("a", "a", "b"), k=3, threshold=1.0).value == pytest.approx(1.0)
    assert mrr(AB, out("x", "x", "a"), k=2, threshold=0.5).value == 0.5  # dedup [x, a]


# --- input validation -----------------------------------------------------------

@pytest.mark.parametrize("fn", [recall_at_k, mrr, ndcg])
def test_rejects_bad_inputs(fn):
    with pytest.raises(ValueError, match="k must be"):
        fn(ABC, out("a"), k=0, threshold=0.5)
    with pytest.raises(ValueError, match="no relevant"):
        fn(Case(id="t", input="q", reference=[]), out("a"), k=1, threshold=0.5)
    with pytest.raises(TypeError, match="list of doc ids"):
        fn(Case(id="t", input="q", reference="answer text"), out("a"), k=1, threshold=0.5)
