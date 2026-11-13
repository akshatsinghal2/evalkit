# evalkit

A small, reusable harness that tells you whether a change to a prompt, model or retriever made an LLM/RAG system better or worse, and fails CI if it got worse. First system under test: my bilingual (English + Hinglish) semantic search over Indian fintech API docs (Razorpay, Cashfree, Setu).

## How to work in this repo (read first)

- Think before coding. State assumptions. If something is ambiguous or there are several reasonable approaches, ask or present options. Do not pick silently.
- Simplicity first. Minimum code that solves the task. No speculative features, no plugin frameworks, no config options nobody asked for. If 200 lines could be 50, rewrite.
- Surgical changes. Touch only what the task needs. Match existing style. Mention unrelated problems; don't fix them. Remove only the dead code your own change creates.
- Goal-driven. Before each task, state success criteria and how you will verify them (tests, command output). Loop until verified. Never say "done" without showing the verification.
- Never invent metrics. Any number that goes in the README or a resume bullet must come from a command I can re-run.

## Core design

An evaluator is a plain function: `(case, output) -> Score(value, passed, reason)`. No base-class hierarchies.

Layers:
1. Datasets: versioned JSONL. Fields: `id, input, reference, tags` (tags include `lang`, `category`, `difficulty`).
2. Evaluators: deterministic (exact, regex, JSON schema, latency/token budget), retrieval (recall@k, MRR, nDCG), LLM-as-judge (rubric, structured output, temperature 0).
3. Judge calibration: compare judge scores with ~100 human labels; report agreement (Cohen's kappa) and check for position/verbosity bias.
4. Guardrails + red-team: attack set (prompt injection incl. indirect via retrieved docs, jailbreaks, PII extraction, out-of-scope). Report attack success rate and false-refusal rate before/after guardrails.
5. Runner: runs a dataset against a variant (prompt/model/retriever config), stores results in SQLite, produces a comparison report with per-slice metrics and a regression list (passed before, fails now).
6. CI: fast subset on every PR, full suite nightly, threshold gates, PR comment with summary.

## Stack

Python 3.11+, Pydantic, pytest, Typer (CLI), SQLite, Docker, GitHub Actions. LLM provider is behind a tiny `llm.py` wrapper so it can be swapped. Keys come from environment variables only; never commit them.

## Layout (create only when needed)

```
evalkit/
  src/evalkit/
    schemas.py      # Case, Output, Score, RunResult
    datasets.py
    evaluators/     # deterministic.py, retrieval.py, judge.py, safety.py
    runner.py
    store.py        # SQLite
    report.py
    cli.py
    llm.py
  targets/
    fintech_search.py   # adapter to my search project
    stub_retriever.py   # for tests/dev when the real one is unavailable
  datasets/
  tests/
  .github/workflows/
```

## Commands

```
pip install -e ".[dev]"
pytest -q
evalkit run --dataset datasets/fintech_v1.jsonl --target fintech_search --variant baseline
evalkit compare --base <run_id> --new <run_id>
```

## Definition of done (per task)

- Tests written first or alongside, and passing.
- `pytest -q` and lint are clean.
- Behavior shown with an actual command and its output.
- README updated only if user-facing behavior changed.

## Non-goals

No web UI before the evaluators are trustworthy. No multi-provider abstraction beyond `llm.py`. No auth, no hosted service.
