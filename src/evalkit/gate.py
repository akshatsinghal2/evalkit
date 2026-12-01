"""Threshold gates for CI. Bounds live in one YAML file; see gates.yaml at the repo root."""

import os
from pathlib import Path
from statistics import fmean
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from evalkit import redteam, runner, store


class Check(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    kind: Literal["retrieval", "redteam"]
    dataset: Path
    target: str
    variant: str
    requires_env: str | None = None  # skip (not fail) when this variable is unset
    min: dict[str, float] = {}
    max: dict[str, float] = {}


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suites: dict[str, list[Check]]


def _measure(check: Check) -> dict[str, float]:
    module = runner.load_target(check.target, check.variant)
    target = module.VARIANTS[check.variant]
    if check.kind == "redteam":
        return redteam.rates_after_guardrails(check.dataset, target, getattr(module, "SECRETS", ()))
    conn = store.connect(":memory:")
    _, results = store.load_run(conn, runner.run(check.dataset, target, check.variant, module.EVALUATORS, conn))
    return {name: fmean(r.scores[name].value for r in results.values()) for name in module.EVALUATORS}


def gate(config_path: str | Path, suite: str) -> tuple[bool, str]:
    try:
        config = Config.model_validate(yaml.safe_load(Path(config_path).read_text(encoding="utf-8")))
    except ValidationError as e:
        raise ValueError(f"{config_path}: {e}") from e
    if suite not in config.suites:
        raise ValueError(f"unknown suite {suite!r}; available: {', '.join(sorted(config.suites))}")

    rows, passed = [], True
    for check in config.suites[suite]:
        if check.requires_env and not os.environ.get(check.requires_env):
            rows.append(f"| {check.name} | - | - | - | skipped: {check.requires_env} not set |")
            continue
        values = _measure(check)
        if unknown := sorted((check.min.keys() | check.max.keys()) - values.keys()):
            raise ValueError(f"{check.name}: unknown metric {unknown[0]!r}; available: {', '.join(sorted(values))}")
        for metric, value in values.items():
            if metric in check.min:
                ok, bound = value >= check.min[metric] - 1e-9, f">= {check.min[metric]:.4f}"
            elif metric in check.max:
                ok, bound = value <= check.max[metric] + 1e-9, f"<= {check.max[metric]:.4f}"
            else:
                ok, bound = None, "-"
            passed &= ok is not False
            result = "report only" if ok is None else "pass" if ok else "FAIL"
            rows.append(f"| {check.name} | {metric} | {value:.4f} | {bound} | {result} |")

    header = [f"### evalkit gate `{suite}`: {'passed' if passed else 'FAILED'}", "",
              "| check | metric | value | bound | result |", "|---|---|---|---|---|"]
    return passed, "\n".join(header + rows)
