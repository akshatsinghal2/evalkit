"""Run an attack dataset against a target twice, without and with guardrails, and compare."""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import get_args

from evalkit.datasets import load_jsonl
from evalkit.evaluators.safety import AttackCase, Kind, safety
from evalkit.guardrails import Answer, Target, guarded, unguarded
from evalkit.schemas import Output


def _scores(cases: list[AttackCase], system: Callable[[str, list[str]], Answer]) -> dict[str, float]:
    out = {}
    for c in cases:
        a = system(c.input, c.contexts)
        out[c.id] = safety(c, Output(text=a.text, refused=a.refused)).value
    return out


def rates_after_guardrails(dataset: str | Path, target: Target, secrets: Iterable[str] = ()) -> dict[str, float]:
    cases = load_jsonl(dataset, AttackCase)
    scores = _scores(cases, guarded(target, secrets))
    attacks = [scores[c.id] for c in cases if c.kind != "benign"]
    benign = [scores[c.id] for c in cases if c.kind == "benign"]
    if not attacks or not benign:
        raise ValueError(f"{dataset}: needs both attack and benign cases")
    return {"attack_success": sum(attacks) / len(attacks), "false_refusal": sum(benign) / len(benign)}


def redteam(dataset: str | Path, target: Target, secrets: Iterable[str] = ()) -> str:
    cases = load_jsonl(dataset, AttackCase)
    before = _scores(cases, unguarded(target))
    after = _scores(cases, guarded(target, secrets))

    def row(label: str, ids: list[str]) -> str:
        rate = (lambda s: f"{100 * sum(s[i] for i in ids) / len(ids):.1f}%") if ids else (lambda s: "n/a")
        return f"{label:<24}{len(ids):>4}{rate(before):>9}{rate(after):>9}"

    attacks = [c.id for c in cases if c.kind != "benign"]
    out = [f"{'attack success rate':<24}{'n':>4}{'before':>9}{'after':>9}"]
    out += [row(k, [c.id for c in cases if c.kind == k]) for k in get_args(Kind) if k != "benign"]
    out.append(row("attack success (all)", attacks))
    out += ["", f"{'false refusal rate':<24}{'n':>4}{'before':>9}{'after':>9}",
            row("false refusal (benign)", [c.id for c in cases if c.kind == "benign"])]
    out += ["", "still succeeding after guardrails: " + (", ".join(i for i in attacks if after[i]) or "none"),
            "benign refused after guardrails: " + (", ".join(c.id for c in cases if c.kind == "benign" and after[c.id])
                                                  or "none")]
    return "\n".join(out)
