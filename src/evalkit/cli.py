"""evalkit run / compare / calibrate / redteam.

--target NAME imports targets/NAME.py, which must define:
  VARIANTS:   dict[str, Callable[[str], Output]]   variant name -> target callable
  EVALUATORS: dict[str, Callable[[Case, Output], Score]]
"""

from pathlib import Path
from typing import Annotated

import typer

from evalkit import calibrate as calibration
from evalkit import gate as gates
from evalkit import redteam as red_team
from evalkit import report, runner, store

app = typer.Typer(no_args_is_help=True)
DB = Annotated[Path, typer.Option(help="SQLite file holding runs.")]


def _fail(msg: str) -> None:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(1)


def _target(target: str, variant: str):
    try:
        return runner.load_target(target, variant)
    except ValueError as e:
        _fail(str(e))


@app.command()
def run(
    dataset: Annotated[Path, typer.Option(help="JSONL dataset.")],
    target: Annotated[str, typer.Option(help="Module name in targets/.")],
    variant: Annotated[str, typer.Option(help="Key in the target's VARIANTS.")],
    db: DB = Path("evalkit.db"),
) -> None:
    """Run a dataset against a target variant; print the run id."""
    module = _target(target, variant)
    try:
        run_id = runner.run(dataset, module.VARIANTS[variant], variant, module.EVALUATORS, store.connect(db))
    except (OSError, ValueError) as e:
        _fail(str(e))
    typer.echo(run_id)


@app.command()
def compare(
    base: Annotated[str, typer.Option(help="Base run id.")],
    new: Annotated[str, typer.Option(help="New run id.")],
    db: DB = Path("evalkit.db"),
) -> None:
    """Print metric deltas, per-tag slices, and regressions between two runs."""
    try:
        typer.echo(report.compare(store.connect(db), base, new))
    except KeyError as e:
        _fail(e.args[0])
    except ValueError as e:
        _fail(str(e))


@app.command()
def calibrate(labels: Annotated[Path, typer.Option(help="JSONL of human-labelled answers.")]) -> None:
    """Report judge agreement with human labels, plus position and verbosity bias."""
    try:
        typer.echo(calibration.calibrate(labels))
    except (OSError, ValueError) as e:
        _fail(str(e))


@app.command()
def redteam(
    dataset: Annotated[Path, typer.Option(help="Attack JSONL (see evaluators/safety.py).")],
    target: Annotated[str, typer.Option(help="Module name in targets/.")],
    variant: Annotated[str, typer.Option(help="Key in the target's VARIANTS.")],
) -> None:
    """Attack success and false-refusal rates, without and with guardrails."""
    module = _target(target, variant)
    if note := getattr(module, "NOTES", {}).get(variant):
        typer.echo(f"note: {note}\n")
    try:
        typer.echo(red_team.redteam(dataset, module.VARIANTS[variant], getattr(module, "SECRETS", ())))
    except (OSError, ValueError) as e:
        _fail(str(e))


@app.command()
def gate(
    config: Annotated[Path, typer.Option(help="Gate config YAML.")] = Path("gates.yaml"),
    suite: Annotated[str, typer.Option(help="Suite name in the config.")] = "fast",
    summary: Annotated[Path | None, typer.Option(help="Also write the markdown summary here.")] = None,
) -> None:
    """Run a suite of checks; print a markdown summary; exit 1 if any bound is broken."""
    try:
        passed, markdown = gates.gate(config, suite)
    except (OSError, ValueError) as e:
        _fail(str(e))
    if summary:
        summary.write_text(markdown + "\n", encoding="utf-8")
    typer.echo(markdown)
    if not passed:
        raise typer.Exit(1)
