import sqlite3
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from evalkit import store
from evalkit.datasets import content_hash, load
from evalkit.schemas import Case, Output, RunResult, Score


def run(dataset: str | Path, target: Callable[[str], Output], variant: str,
        evaluators: dict[str, Callable[[Case, Output], Score]], conn: sqlite3.Connection) -> str:
    """Run every case through target, score it, store the run, return its id."""
    cases = load(dataset)
    results = []
    for case in cases:
        start = time.perf_counter()
        output = target(case.input)  # input only: the target must never see the reference
        if output.latency_ms is None:
            output.latency_ms = (time.perf_counter() - start) * 1000
        scores = {name: ev(case, output) for name, ev in evaluators.items()}
        results.append(RunResult(case_id=case.id, tags=case.tags, output=output, scores=scores))
    run_id = uuid.uuid4().hex[:12]
    store.save_run(conn, run_id, variant, str(dataset), content_hash(cases), results)
    return run_id
