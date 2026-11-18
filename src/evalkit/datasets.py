import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from evalkit.schemas import Case


def load(path: str | Path) -> list[Case]:
    """Read a JSONL dataset. Blank lines are skipped; errors name the file and line."""
    cases = []
    with open(path, encoding="utf-8-sig") as f:  # -sig: tolerate BOM from Windows editors
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                cases.append(Case.model_validate(json.loads(line)))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e.msg}") from e
            except ValidationError as e:
                raise ValueError(f"{path}:{lineno}: invalid case: {e}") from e
    return cases


def filter_tags(cases: list[Case], **tags: str) -> list[Case]:
    """Keep cases whose tags match every given key=value."""
    return [c for c in cases if all(c.tags.get(k) == v for k, v in tags.items())]


def content_hash(cases: list[Case]) -> str:
    """sha256 over canonical case JSON, so line endings and key order don't change it."""
    h = hashlib.sha256()
    for c in cases:
        h.update(json.dumps(c.model_dump(), sort_keys=True, ensure_ascii=False).encode())
        h.update(b"\n")
    return h.hexdigest()
