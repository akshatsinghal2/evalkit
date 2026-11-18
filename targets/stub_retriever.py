"""Keyword-overlap retriever over a tiny fake fintech corpus, for tests and dev.

Variants: "baseline" maps a few Hinglish words to English before matching; "no_synonyms"
doesn't, so some Hinglish queries get worse. That gives compare a known regression to find.
"""

import re
from functools import partial

from evalkit.evaluators.retrieval import mrr, ndcg, recall_at_k
from evalkit.schemas import Output

CORPUS = {
    "rzp-orders": "razorpay create order api amount currency receipt",
    "rzp-refunds": "razorpay refund payment api create refund amount",
    "rzp-payments-capture": "razorpay capture payment authorized amount",
    "rzp-webhooks": "razorpay webhook signature verify event",
    "cf-payouts": "cashfree payout transfer beneficiary bank account",
    "cf-payout-status": "cashfree payout transfer status check",
    "cf-pg-orders": "cashfree payment gateway create order",
    "setu-upi-deeplink": "setu upi payment link deeplink collect",
    "setu-bbps": "setu bill payment bbps fetch bill",
    "setu-aa": "setu account aggregator consent data fetch",
}
HINGLISH = {"paisa": "payment", "wapas": "refund", "bhejo": "transfer", "bharna": "payment"}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


DOC_TOKENS = {doc: _tokens(text) for doc, text in CORPUS.items()}


def search(query: str, synonyms: bool = True, top_k: int = 5) -> Output:
    q = _tokens(query)
    if synonyms:
        q |= {HINGLISH[t] for t in q if t in HINGLISH}
    scored = sorted((-len(q & toks), doc) for doc, toks in DOC_TOKENS.items())  # ties: by doc id
    return Output(retrieved=[doc for neg, doc in scored if neg < 0][:top_k])


VARIANTS = {"baseline": search, "no_synonyms": partial(search, synonyms=False)}
EVALUATORS = {
    "recall_at_3": partial(recall_at_k, k=3, threshold=1.0),
    "mrr_at_3": partial(mrr, k=3, threshold=1.0),
    "ndcg_at_3": partial(ndcg, k=3, threshold=0.8),
}
