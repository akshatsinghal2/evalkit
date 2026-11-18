"""Deterministic evaluators: (case, output, **config) -> Score.

Bind config with functools.partial, e.g. partial(latency_within, max_ms=800).
"""

import json
import re

import jsonschema

from evalkit.schemas import Case, Output, Score


def _bool(passed: bool, reason: str) -> Score:
    return Score(value=float(passed), passed=passed, reason=reason)


def exact_match(case: Case, output: Output) -> Score:
    """Equal after stripping surrounding whitespace; case-sensitive."""
    ok = output.text.strip() == case.reference
    return _bool(ok, "" if ok else f"expected {case.reference!r}, got {output.text.strip()!r}")


def regex_match(case: Case, output: Output, pattern: str | None = None) -> Score:
    """re.search anywhere in the text. Pattern defaults to case.reference."""
    pattern = pattern if pattern is not None else case.reference
    ok = re.search(pattern, output.text) is not None
    return _bool(ok, "" if ok else f"no match for {pattern!r}")


def json_schema_valid(case: Case, output: Output, schema: dict) -> Score:
    try:
        data = json.loads(output.text)
    except json.JSONDecodeError as e:
        return _bool(False, f"invalid JSON: {e.msg}")
    try:
        jsonschema.validate(data, schema)
    except jsonschema.ValidationError as e:
        return _bool(False, e.message)
    return _bool(True, "")


def _within(measured: float | None, budget: float, name: str) -> Score:
    if measured is None:
        return Score(value=0.0, passed=False, reason=f"no {name} recorded")
    ok = measured <= budget
    return Score(value=measured, passed=ok, reason="" if ok else f"{name} {measured} > {budget}")


def latency_within(case: Case, output: Output, max_ms: float) -> Score:
    """value is the measured latency in ms; passes if <= max_ms."""
    return _within(output.latency_ms, max_ms, "latency")


def tokens_within(case: Case, output: Output, max_tokens: int) -> Score:
    """value is the measured token count; passes if <= max_tokens."""
    return _within(output.tokens, max_tokens, "tokens")
