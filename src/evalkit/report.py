"""Compare two stored runs: metric deltas, per-tag slices, and the regression list.

Means are per evaluator over the cases both runs share. Each evaluator keeps its own scale
(latency budgets store ms), so values are never averaged across evaluators.
"""

import sqlite3
from statistics import fmean

from evalkit import store
from evalkit.schemas import RunResult

Run = dict[str, RunResult]


def regressions(base: Run, new: Run) -> list[tuple[str, str]]:
    """(case_id, evaluator) pairs that passed in base and fail in new."""
    return [(cid, name)
            for cid in sorted(base.keys() & new.keys())
            for name in sorted(base[cid].scores.keys() & new[cid].scores.keys())
            if base[cid].scores[name].passed and not new[cid].scores[name].passed]


def compare(conn: sqlite3.Connection, base_id: str, new_id: str) -> str:
    base_meta, base = store.load_run(conn, base_id)
    new_meta, new = store.load_run(conn, new_id)
    common = sorted(base.keys() & new.keys())
    if not common:
        raise ValueError("runs share no case ids")
    names = sorted(set.intersection(*(base[c].scores.keys() & new[c].scores.keys() for c in common)))

    def mean(run: Run, ids: list[str], name: str) -> float:
        return fmean(run[c].scores[name].value for c in ids)

    def passes(run: Run, ids: list[str], name: str) -> str:
        return f"{sum(run[c].scores[name].passed for c in ids)}/{len(ids)}"

    out = [f"base {base_id} ({base_meta['variant']})  vs  new {new_id} ({new_meta['variant']}): "
           + f"{len(common)} shared cases"]
    if base_meta["dataset_hash"] != new_meta["dataset_hash"]:
        out.append("WARNING: runs used different dataset contents; comparing shared case ids only")
    if len(common) < max(len(base), len(new)):
        out.append(f"cases only in base: {len(base) - len(common)}, only in new: {len(new) - len(common)}")

    out += ["", f"{'metric':<16}{'base':>8}{'new':>8}{'delta':>9}{'pass base':>11}{'pass new':>10}"]
    for n in names:
        b, w = mean(base, common, n), mean(new, common, n)
        out.append(f"{n:<16}{b:>8.4f}{w:>8.4f}{w - b:>+9.4f}"
                   f"{passes(base, common, n):>11}{passes(new, common, n):>10}")

    slices: dict[str, list[str]] = {}
    for c in common:
        for key, value in base[c].tags.items():
            slices.setdefault(f"{key}={value}", []).append(c)
    out += ["", f"{'slice':<20}{'metric':<16}{'n':>4}{'base':>8}{'new':>8}{'delta':>9}"]
    for s in sorted(slices):
        ids = slices[s]
        for n in names:
            b, w = mean(base, ids, n), mean(new, ids, n)
            out.append(f"{s:<20}{n:<16}{len(ids):>4}{b:>8.4f}{w:>8.4f}{w - b:>+9.4f}")

    regs = regressions(base, new)
    out += ["", f"regressions (passed in base, failed in new): {len(regs)}"]
    for cid, n in regs:
        b, w = base[cid].scores[n], new[cid].scores[n]
        out.append(f"  {cid:<10} {n:<16}{b.value:.4f} -> {w.value:.4f}  {w.reason}")
    return "\n".join(out)
