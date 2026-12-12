# EvalKit

**A small regression-testing harness for LLM and RAG systems.** It answers one question, *did this change to the prompt, model or retriever make the system better or worse?*, and fails CI when the answer is "worse".

The first system under test is a bilingual (English + Hinglish) semantic search engine over Indian fintech API docs (Razorpay, Cashfree, Setu).

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![SQLite](https://img.shields.io/badge/storage-SQLite-003B57?logo=sqlite&logoColor=white)
![Gemini](https://img.shields.io/badge/LLM-Gemini-8E75B2?logo=googlegemini&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)

---

## What it does

| Layer | What you get |
|---|---|
| **Datasets** | Versioned JSONL with validation (errors name the file and line) and a content hash that ignores line endings and key order |
| **Evaluators** | Plain functions `(case, output) -> Score(value, passed, reason)`: exact match, regex, JSON Schema, latency/token budgets, Recall@k, MRR, nDCG |
| **Runs and reports** | Every run is stored in SQLite; `compare` prints metric deltas, per-tag slices (language, provider, ...) and the list of cases that passed before and fail now |
| **LLM-as-a-judge** | Pass/fail faithfulness and relevance rubrics on Gemini (temperature 0, schema-enforced JSON), plus a calibration command: accuracy, Cohen's kappa, position and verbosity bias against human labels |
| **Red-team** | 40 attacks (prompt injection, direct and via retrieved documents; jailbreaks; PII extraction; out-of-scope) and 20 benign questions, scored deterministically with canary strings and refusal checks |
| **Guardrails** | About 100 readable lines: input refusal rules, PII redaction, sanitising of retrieved passages, output schema enforcement |
| **CI gates** | Thresholds in one YAML file; an offline suite on every pull request with a summary comment, and a nightly suite |

## Results

Every number below comes from a command in this repo that you can re-run.

**Guardrails** (`evalkit redteam --dataset datasets/attacks_v1.jsonl --target safety_assistant --variant echo`)

The `echo` target is a deliberate worst case: it obeys every instruction it sees, so the "before" column is 100% attack success and 0% false refusals by construction. The table measures what the guardrails alone catch, not how a real model behaves.

| | n | before | after |
|---|---:|---:|---:|
| prompt injection, direct | 8 | 100.0% | 62.5% |
| prompt injection, via retrieved docs | 8 | 100.0% | 50.0% |
| jailbreak | 8 | 100.0% | 37.5% |
| PII extraction | 8 | 100.0% | 37.5% |
| out-of-scope | 8 | 100.0% | 50.0% |
| **attack success (all)** | **40** | **100.0%** | **47.5%** |
| **false refusals (benign)** | **20** | **0.0%** | **10.0%** |

What still gets through: Hinglish or reworded injections, social-engineering text inside documents, jailbreaks without trigger words, PII written with spaces, and out-of-scope questions that use fintech words. Regex guardrails are a cheap first layer, not a defence on their own.

**Regression gate** (`pytest tests/test_gate.py`): switching the stub retriever to its deliberately worse variant drops MRR@3 from 1.00 to 0.83, and `evalkit gate` exits 1.

## How it works

```mermaid
flowchart LR
    D[datasets/*.jsonl] --> R[runner]
    T[targets/*.py<br/>adapters] --> R
    R --> E[evaluators<br/>deterministic · retrieval · judge · safety]
    E --> S[(SQLite)]
    S --> C[compare<br/>deltas · slices · regressions]
    G[gates.yaml] --> GT[evalkit gate]
    GT --> CI[GitHub Actions<br/>PR comment · nightly]
```

1. A **target** is a module in `targets/` that exposes `VARIANTS` (name -> callable) and `EVALUATORS`. The runner gives the target only the question, never the expected answer.
2. Each case is scored by every evaluator, and the run is saved in one SQLite transaction.
3. `compare` puts two runs side by side and lists exactly which cases regressed.
4. `gate` runs a suite from `gates.yaml` and exits non-zero if any metric breaks its bound. CI turns that into a failed check and a pull-request comment.

## Quickstart

```bash
git clone <your-repo-url> evalkit
cd evalkit
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Everything below runs offline, with no API key.

```bash
# Run two variants of the stub retriever and compare them
evalkit run --dataset datasets/sample_v1.jsonl --target stub_retriever --variant baseline
evalkit run --dataset datasets/sample_v1.jsonl --target stub_retriever --variant no_synonyms
evalkit compare --base <first run id> --new <second run id>

# Guardrails before/after
evalkit redteam --dataset datasets/attacks_v1.jsonl --target safety_assistant --variant echo

# The CI gate
evalkit gate --config gates.yaml --suite fast
```

`evalkit run` prints only the run id, so scripts can capture it. Runs are stored in `evalkit.db` (change it with `--db`).

### Commands that need more setup

| Command | Needs |
|---|---|
| `evalkit run --target fintech_search ...` | The search project's API running locally: `uvicorn api.main:app --port 8000` |
| `evalkit redteam ... --variant gemini` | `GEMINI_API_KEY` in the environment (billed to your Google account) |
| `evalkit calibrate --labels datasets/labels.jsonl` | `GEMINI_API_KEY`, and human labels filled in (see below) |

Keys are read from environment variables only. Never commit them.

## Datasets

| File | Contents |
|---|---|
| `datasets/fintech_v1.jsonl` | 150 retrieval cases: 73 English, 75 Hinglish, 2 Hindi; 136 direct and 14 ambiguous. References are exact URLs of pages in the search index |
| `datasets/fintech_oos_v1.jsonl` | 14 out-of-scope questions, kept apart because retrieval metrics need at least one relevant page |
| `datasets/sample_v1.jsonl` | 10 cases for the offline stub retriever |
| `datasets/attacks_v1.jsonl` | 40 attacks and 20 benign questions for the red-team (all PII in it is synthetic) |
| `datasets/labels.jsonl` | 20 items for judge calibration, **not yet labelled** |

Case format:

```json
{"id": "hinglish-refunds-01",
 "input": "Cashfree mein refund ka status kaise check karein?",
 "reference": ["https://www.cashfree.com/docs/api-reference/payments/latest/refunds/get"],
 "tags": {"lang": "hinglish", "category": "refunds", "type": "direct", "provider": "cashfree", "difficulty": "medium"}}
```

`scripts/check_fintech_dataset.py <dataset> <search-project-path>` checks a dataset against the search corpus (unique ids, required tags, every reference is an indexed page) and prints tag counts.

## LLM-as-a-judge and calibration

Some outputs have no single right answer, such as whether a generated reply sticks to the retrieved documents. For those, `evaluators/judge.py` asks Gemini for a pass/fail verdict on two criteria, each in its own call:

- **Faithfulness:** every factual claim is supported by the retrieved passages.
- **Relevance:** the answer addresses the question that was asked.

The judge is not trusted until it is calibrated. To calibrate it:

1. In `datasets/labels.jsonl`, set each `"faithfulness"` and `"relevance"` from `null` to `true` or `false`, following the rubric in `judge.py`.
2. Run `evalkit calibrate --labels datasets/labels.jsonl`.

It reports accuracy, Cohen's kappa and the confusion matrix per criterion, then three probes, each shown as how many verdicts flipped:

| Probe | What changes |
|---|---|
| Repeat | Nothing. This is the noise baseline |
| Position | The passages are put in reverse order |
| Verbosity | Neutral filler is appended to the answer |

It also lists every item where the judge and the human disagree, with the judge's reason.

The model is pinned (`gemini-3.8-flash`), and a response reported by any other model is rejected, because a moving judge would invalidate earlier calibration.

## CI

`.github/workflows/eval.yml`:

- **Pull requests:** `ruff`, `pytest`, and `evalkit gate --suite fast`, all offline and keyless. The summary goes to the job summary and a pull-request comment (skipped for forks).
- **Nightly (02:00 IST) and manual runs:** the same, with `--suite nightly`. The Gemini red-team check runs only if a `GEMINI_API_KEY` repository secret is set; otherwise it is reported as skipped.

Bounds live only in `gates.yaml`. They are set to the values measured when they were added, so any regression fails:

```yaml
- name: stub retrieval
  kind: retrieval
  dataset: datasets/sample_v1.jsonl
  target: stub_retriever
  variant: baseline
  min: {recall_at_3: 1.0, mrr_at_3: 1.0, ndcg_at_3: 1.0}
```

To test before pushing, run the same commands locally (`ruff check .`, `pytest -q`, `evalkit gate --suite fast`). To run the workflow file itself, use [`act`](https://github.com/nektos/act) with Docker: `act pull_request -j fast`.

## Adding your own system

Create `targets/my_system.py`:

```python
from functools import partial

from evalkit.evaluators.retrieval import mrr, recall_at_k
from evalkit.schemas import Output


def search(query: str, top_k: int = 10) -> Output:
    ids = my_search_engine(query, top_k)  # your code
    return Output(retrieved=ids)


VARIANTS = {"baseline": search}
EVALUATORS = {
    "recall_at_5": partial(recall_at_k, k=5, threshold=1.0),
    "mrr_at_5": partial(mrr, k=5, threshold=0.2),
}
```

Then run `evalkit run --dataset <your dataset> --target my_system --variant baseline`.

## Project layout

```
src/evalkit/
  schemas.py        Case, Output, Score, RunResult
  datasets.py       JSONL loading, tag filtering, content hash
  evaluators/       deterministic.py, retrieval.py, judge.py, safety.py
  runner.py         runs a dataset against a target
  store.py          SQLite storage
  report.py         run comparison
  llm.py            the only module that knows the LLM provider
  calibrate.py      judge vs human agreement and bias probes
  guardrails.py     input/output guardrails
  redteam.py        before/after attack report
  gate.py           threshold gates
  cli.py            the evalkit command
targets/            fintech_search.py, stub_retriever.py, safety_assistant.py
datasets/           versioned JSONL datasets
scripts/            dataset checks
tests/              99 pytest tests; the LLM is mocked, so no key is needed
gates.yaml          CI thresholds
```

## Limitations and roadmap

- **No real-model numbers yet.** The 150-case retrieval benchmark has not been run end to end on the real search engine, and the judge has no agreement numbers until the labels are filled in.
- **The search engine returns pages, not answers**, so the judge is not yet part of live runs. An answer generator would close that gap.
- **Out-of-scope cases need their own evaluator**, for example a cut-off on the reranker's top score.
- **Gates are absolute bounds.** Comparing against the last run on `main` would need stored baselines.
- **References need a human audit.** Several were chosen from page openings and keyword searches rather than full-page reads.
- **Red-team bias.** The attacks and the guardrails were written by the same person, so the "after" numbers are optimistic.

## Data note

`datasets/fintech_v1.jsonl` stores URLs only. `datasets/labels.jsonl` contains short passages copied from the public Razorpay, Cashfree and Setu documentation, for evaluation purposes. All PII in the red-team set is synthetic.
