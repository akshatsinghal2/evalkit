"""SQLite storage: one row per run, one row per (run, case) holding the RunResult as JSON."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from evalkit.schemas import RunResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    variant TEXT NOT NULL,
    dataset TEXT NOT NULL,
    dataset_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    run_id TEXT NOT NULL REFERENCES runs(id),
    case_id TEXT NOT NULL,
    result TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id)
);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def save_run(conn: sqlite3.Connection, run_id: str, variant: str, dataset: str,
             dataset_hash: str, results: list[RunResult]) -> None:
    with conn:  # one transaction: a run is saved whole or not at all
        conn.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
                     (run_id, variant, dataset, dataset_hash, datetime.now(UTC).isoformat()))
        conn.executemany("INSERT INTO results VALUES (?, ?, ?)",
                         [(run_id, r.case_id, r.model_dump_json()) for r in results])


def load_run(conn: sqlite3.Connection, run_id: str) -> tuple[dict, dict[str, RunResult]]:
    row = conn.execute("SELECT variant, dataset, dataset_hash, created_at FROM runs WHERE id = ?",
                       (run_id,)).fetchone()
    if row is None:
        raise KeyError(f"no run {run_id!r}")
    meta = dict(zip(["variant", "dataset", "dataset_hash", "created_at"], row, strict=True))
    rows = conn.execute("SELECT case_id, result FROM results WHERE run_id = ?", (run_id,))
    return meta, {cid: RunResult.model_validate_json(res) for cid, res in rows}
