"""Adapter for the bilingual fintech docs search, called over its HTTP API.

Start the API first, from that repo:  uvicorn api.main:app --port 8000
Doc id = result URL. Results are chunks, so one page can appear several times;
the retrieval evaluators count it once, like the project's own eval does.
"""

import json
import urllib.parse
import urllib.request
from functools import partial

from evalkit.evaluators.retrieval import mrr, ndcg, recall_at_k
from evalkit.schemas import Output

API = "http://127.0.0.1:8000/search"
N_CHUNKS = 40  # chunks collapse to fewer unique URLs; same pull size as the project's eval


def search(query: str, rerank: bool = True) -> Output:
    params = {"q": query, "k": N_CHUNKS, "top_n": N_CHUNKS, "rerank": str(rerank).lower()}
    with urllib.request.urlopen(f"{API}?{urllib.parse.urlencode(params)}", timeout=60) as resp:
        body = json.load(resp)
    return Output(retrieved=[hit["url"] for hit in body["results"]])


VARIANTS = {"baseline": search, "no_rerank": partial(search, rerank=False)}
# ponytail: pass thresholds are placeholders until calibrated; compare deltas use the values.
# mrr_at_5 >= 0.2 passes iff a relevant doc is in the top 5, i.e. the project's Hit@5.
EVALUATORS = {
    "recall_at_5": partial(recall_at_k, k=5, threshold=0.5),
    "ndcg_at_10": partial(ndcg, k=10, threshold=0.5),
    "mrr_at_5": partial(mrr, k=5, threshold=0.2),
}
