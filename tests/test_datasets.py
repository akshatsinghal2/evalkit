import json

import pytest

from evalkit.datasets import content_hash, filter_tags, load

CASES = [
    {"id": "c1", "input": "how to create order", "reference": ["rzp-orders"],
     "tags": {"lang": "en", "category": "orders"}},
    {"id": "c2", "input": "refund kaise karte hai", "reference": ["rzp-refunds"],
     "tags": {"lang": "hinglish", "category": "refunds"}},
    {"id": "c3", "input": "payout status check", "reference": "Use GET /payouts/{id}",
     "tags": {"lang": "en", "category": "payouts"}},
]


def write(tmp_path, lines, newline="\n"):
    path = tmp_path / "ds.jsonl"
    path.write_bytes(newline.join(lines).encode() + newline.encode())
    return path


def test_load_valid_file(tmp_path):
    path = write(tmp_path, [json.dumps(c) for c in CASES] + [""])  # trailing blank line ok
    cases = load(path)
    assert [c.id for c in cases] == ["c1", "c2", "c3"]
    assert cases[1].tags["lang"] == "hinglish"
    assert cases[2].reference == "Use GET /payouts/{id}"


def test_load_tolerates_utf8_bom(tmp_path):
    path = tmp_path / "bom.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(CASES[0]).encode() + b"\n")
    assert load(path)[0].id == "c1"


def test_missing_field_reports_line_and_field(tmp_path):
    bad = {"id": "c2", "input": "no reference here"}
    path = write(tmp_path, [json.dumps(CASES[0]), json.dumps(bad)])
    with pytest.raises(ValueError, match=r"(?s)ds\.jsonl:2:.*reference.*Field required"):
        load(path)


def test_bad_json_reports_line_number(tmp_path):
    path = write(tmp_path, [json.dumps(CASES[0]), json.dumps(CASES[1]), '{"id": "c3", oops'])
    with pytest.raises(ValueError, match=r"ds\.jsonl:3: invalid JSON"):
        load(path)


def test_filter_tags(tmp_path):
    cases = load(write(tmp_path, [json.dumps(c) for c in CASES]))
    assert [c.id for c in filter_tags(cases, lang="en")] == ["c1", "c3"]
    assert [c.id for c in filter_tags(cases, lang="en", category="payouts")] == ["c3"]
    assert filter_tags(cases, lang="ta") == []
    assert filter_tags(cases) == cases


def test_hash_stable_across_runs_and_line_endings(tmp_path):
    lf = load(write(tmp_path, [json.dumps(c) for c in CASES]))
    crlf = load(write(tmp_path, [json.dumps(c) for c in CASES], newline="\r\n"))
    reordered_keys = load(write(tmp_path, [json.dumps(dict(reversed(c.items()))) for c in CASES]))
    # Pinned value: fails if hashing ever becomes process- or platform-dependent.
    expected = "048a0e5c155b7fcb23a8e03290769e410c2783c35003c52666f15e7211b797b0"
    assert content_hash(lf) == content_hash(crlf) == content_hash(reordered_keys) == expected


def test_hash_changes_with_content(tmp_path):
    original = load(write(tmp_path, [json.dumps(c) for c in CASES]))
    edited = [dict(c) for c in CASES]
    edited[0]["input"] = "how to create an order"
    changed = load(write(tmp_path, [json.dumps(c) for c in edited]))
    assert content_hash(original) != content_hash(changed)
