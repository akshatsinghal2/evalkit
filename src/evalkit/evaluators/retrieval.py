"""Retrieval evaluators with binary relevance: case.reference is the list of relevant doc ids.

Each returns a per-case value in [0, 1]; the report averages them (mean of reciprocal rank = MRR).
passed = value >= threshold. Duplicate ids in output.retrieved count once, at their first rank.
"""

import math

from evalkit.schemas import Case, Output, Score


def _prep(case: Case, output: Output, k: int) -> tuple[set[str], list[str]]:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not isinstance(case.reference, list):
        raise TypeError(f"case {case.id}: reference must be a list of doc ids")
    if not case.reference:
        raise ValueError(f"case {case.id}: no relevant doc ids")
    top_k = list(dict.fromkeys(output.retrieved))[:k]
    return set(case.reference), top_k


def _score(value: float, threshold: float, detail: str) -> Score:
    return Score(value=value, passed=value >= threshold, reason=detail)


def recall_at_k(case: Case, output: Output, *, k: int, threshold: float) -> Score:
    relevant, top_k = _prep(case, output, k)
    hits = relevant.intersection(top_k)
    return _score(len(hits) / len(relevant), threshold, f"{len(hits)}/{len(relevant)} relevant in top {k}")


def mrr(case: Case, output: Output, *, k: int, threshold: float) -> Score:
    """Reciprocal rank of the first relevant doc in the top k (0 if none)."""
    relevant, top_k = _prep(case, output, k)
    for rank, doc in enumerate(top_k, start=1):
        if doc in relevant:
            return _score(1 / rank, threshold, f"first relevant at rank {rank}")
    return _score(0.0, threshold, f"no relevant doc in top {k}")


def ndcg(case: Case, output: Output, *, k: int, threshold: float) -> Score:
    relevant, top_k = _prep(case, output, k)
    dcg = sum(1 / math.log2(i + 1) for i, doc in enumerate(top_k, start=1) if doc in relevant)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    value = dcg / idcg
    return _score(value, threshold, f"DCG {dcg:.4f} / IDCG {idcg:.4f}")
