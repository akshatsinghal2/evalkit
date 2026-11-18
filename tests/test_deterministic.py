from evalkit.evaluators.deterministic import (
    exact_match,
    json_schema_valid,
    latency_within,
    regex_match,
    tokens_within,
)
from evalkit.schemas import Case, Output


def case(reference="42"):
    return Case(id="t", input="q", reference=reference)


def test_exact_match_strips_whitespace_only():
    assert exact_match(case("42"), Output(text="  42\n")).passed
    assert exact_match(case("42"), Output(text="  42\n")).value == 1.0
    miss = exact_match(case("42"), Output(text="42."))
    assert (miss.passed, miss.value) == (False, 0.0)
    assert not exact_match(case("Yes"), Output(text="yes")).passed  # case-sensitive
    assert not exact_match(case("42"), Output(text="")).passed


def test_regex_match_searches_anywhere():
    out = Output(text="Call GET /payouts/pout_123 to check status")
    assert regex_match(case(), out, pattern=r"/payouts/pout_\d+").passed
    assert not regex_match(case(), out, pattern=r"^/payouts").passed
    assert not regex_match(case(), Output(text=""), pattern=r"\S").passed


def test_regex_match_defaults_to_reference_as_pattern():
    assert regex_match(case(r"refunds?/\w+"), Output(text="POST /refunds/rfnd_1")).passed


SCHEMA = {
    "type": "object",
    "properties": {"amount": {"type": "integer"}, "currency": {"type": "string"}},
    "required": ["amount", "currency"],
}


def test_json_schema_valid():
    assert json_schema_valid(case(), Output(text='{"amount": 500, "currency": "INR"}'), schema=SCHEMA).passed


def test_json_schema_wrong_type_fails_with_reason():
    s = json_schema_valid(case(), Output(text='{"amount": "500", "currency": "INR"}'), schema=SCHEMA)
    assert (s.passed, s.value) == (False, 0.0)
    assert "'500' is not of type 'integer'" in s.reason


def test_json_schema_invalid_or_empty_json_fails():
    for text in ['{"amount": 500,', ""]:
        s = json_schema_valid(case(), Output(text=text), schema=SCHEMA)
        assert not s.passed
        assert "invalid JSON" in s.reason


def test_latency_budget_inclusive_and_reports_measured_value():
    assert latency_within(case(), Output(latency_ms=120), max_ms=200).passed
    at = latency_within(case(), Output(latency_ms=200), max_ms=200)
    assert (at.passed, at.value) == (True, 200)
    over = latency_within(case(), Output(latency_ms=201.5), max_ms=200)
    assert (over.passed, over.value) == (False, 201.5)


def test_latency_missing_fails():
    s = latency_within(case(), Output(), max_ms=200)
    assert not s.passed
    assert "no latency" in s.reason


def test_token_budget():
    assert tokens_within(case(), Output(tokens=512), max_tokens=512).passed
    assert not tokens_within(case(), Output(tokens=513), max_tokens=512).passed
    assert not tokens_within(case(), Output(), max_tokens=512).passed
