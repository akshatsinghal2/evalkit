"""Check a fintech dataset against the search project's corpus and print tag counts. Read-only.

Usage:
    python scripts/check_fintech_dataset.py datasets/fintech_v1.jsonl "D:/akshu/programming/claude projects"

Checks: loads via evalkit, ids unique, required tags present, every reference URL is an
indexed page in ingestion/output/chunks.jsonl, and type=out_of_scope <=> empty reference.
Exits 1 if any check fails.
"""

import collections
import json
import sys
from pathlib import Path

from evalkit.datasets import load

REQUIRED = {"lang", "category", "type", "provider", "difficulty"}


def main(dataset: str, search_repo: str) -> int:
    chunks = Path(search_repo) / "ingestion" / "output" / "chunks.jsonl"
    pages = {json.loads(line)["url"] for line in chunks.read_text(encoding="utf-8").splitlines()}
    cases = load(dataset)

    problems = [f"duplicate id {cid} x{n}"
                for cid, n in collections.Counter(c.id for c in cases).items() if n > 1]
    for c in cases:
        if missing := REQUIRED - c.tags.keys():
            problems.append(f"{c.id}: missing tags {sorted(missing)}")
        problems += [f"{c.id}: not an indexed page: {url}" for url in c.reference if url not in pages]
        if (c.tags.get("type") == "out_of_scope") != (c.reference == []):
            problems.append(f"{c.id}: out_of_scope must have empty reference, and only it")

    print(f"{dataset}: {len(cases)} cases, {len(problems)} problems")
    for p in problems:
        print("  PROBLEM", p)
    for key in ("lang", "type", "category", "provider", "difficulty"):
        counts = collections.Counter(c.tags.get(key, "?") for c in cases)
        print(f"  {key:<11}", "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
