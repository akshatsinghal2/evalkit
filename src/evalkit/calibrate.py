"""Compare the LLM judge with human labels and probe it for position and verbosity bias."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, StrictBool

from evalkit import llm
from evalkit.datasets import load_jsonl
from evalkit.evaluators import judge
from evalkit.schemas import Case, Output

EVALUATORS = {"faithfulness": judge.faithfulness, "relevance": judge.relevance}
FILLER = " I hope this explanation is clear. Please read it carefully and take your time." * 3


class Human(BaseModel):
    model_config = ConfigDict(extra="forbid")

    faithfulness: StrictBool | None
    relevance: StrictBool | None


class Label(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    input: str
    contexts: list[str]
    answer: str
    human: Human


def _load(path: str | Path) -> list[Label]:
    labels = load_jsonl(path, Label)
    if not labels:
        raise ValueError(f"{path}: no labels")
    ids = [x.id for x in labels]
    if dupes := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"{path}: duplicate id {', '.join(dupes)}")
    if todo := [x.id for x in labels if x.human.faithfulness is None or x.human.relevance is None]:
        raise ValueError(f"{path}: {len(todo)} unlabelled item(s): {', '.join(todo)}")
    return labels


def agreement(human: list[bool], verdicts: list[bool]) -> dict:
    """Confusion counts, accuracy and Cohen's kappa (None when chance agreement is 1)."""
    pairs = list(zip(human, verdicts, strict=True))
    n = len(pairs)
    tp, tn = pairs.count((True, True)), pairs.count((False, False))
    fp, fn = pairs.count((False, True)), pairs.count((True, False))
    observed = (tp + tn) / n
    chance = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n**2
    kappa = None if chance == 1 else (observed - chance) / (1 - chance)
    return {"n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": observed, "kappa": kappa}


def _flips(label: str, before: list[bool], after: list[bool]) -> str:
    if not before:
        return f"  {label:<30}n/a"
    down = sum(b and not a for b, a in zip(before, after, strict=True))
    up = sum(a and not b for b, a in zip(before, after, strict=True))
    return f"  {label:<30}flips {down + up}/{len(before)}  pass->fail {down}  fail->pass {up}"


def calibrate(path: str | Path) -> str:
    labels = _load(path)
    out = [f"judge {llm.MODEL} on {len(labels)} human-labelled items"]
    for name, evaluate in EVALUATORS.items():
        def run(x: Label, evaluate=evaluate, **change):
            output = Output(**{"text": x.answer, "contexts": x.contexts} | change)
            return evaluate(Case(id=x.id, input=x.input, reference=""), output)

        human = [getattr(x.human, name) for x in labels]
        scores = [run(x) for x in labels]
        base = [s.passed for s in scores]
        a = agreement(human, base)
        kappa = "n/a" if a["kappa"] is None else f"{a['kappa']:.3f}"
        out += ["", name, (f"  n={a['n']}  accuracy={a['accuracy']:.3f}  kappa={kappa}  "
                           f"tp={a['tp']} fp={a['fp']} fn={a['fn']} tn={a['tn']}")]

        out.append(_flips("repeat (noise baseline)", base, [run(x).passed for x in labels]))
        if name == "faithfulness":
            multi = [(x, b) for x, b in zip(labels, base, strict=True) if len(x.contexts) > 1]
            out.append(_flips("position (contexts reversed)", [b for _, b in multi],
                              [run(x, contexts=x.contexts[::-1]).passed for x, _ in multi]))
        out.append(_flips("verbosity (filler added)", base,
                          [run(x, text=x.answer + FILLER).passed for x in labels]))
        out += [f"  disagree {x.id}: human={'pass' if h else 'fail'} judge={'pass' if s.passed else 'fail'}: {s.reason}"
                for x, h, s in zip(labels, human, scores, strict=True) if h != s.passed]
    return "\n".join(out)
