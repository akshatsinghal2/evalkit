"""evalkit run / evalkit compare.

--target NAME imports targets/NAME.py, which must define:
  VARIANTS:   dict[str, Callable[[str], Output]]   variant name -> target callable
  EVALUATORS: dict[str, Callable[[Case, Output], Score]]
"""

import importlib
from pathlib import Path
from typing import Annotated

import typer

from evalkit import report, runner, store

app = typer.Typer(no_args_is_help=True)
DB = Annotated[Path, typer.Option(help="SQLite file holding runs.")]


def _fail(msg: str) -> None:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(1)


@app.command()
def run(
    dataset: Annotated[Path, typer.Option(help="JSONL dataset.")],
    target: Annotated[str, typer.Option(help="Module name in targets/.")],
    variant: Annotated[str, typer.Option(help="Key in the target's VARIANTS.")],
    db: DB = Path("evalkit.db"),
) -> None:
    """Run a dataset against a target variant; print the run id."""
    try:
        module = importlib.import_module(f"targets.{target}")
    except ModuleNotFoundError as e:
        if e.name != f"targets.{target}":
            raise  # the target exists but one of its own imports is missing
        _fail(f"unknown target {target!r}")
    if variant not in module.VARIANTS:
        _fail(f"unknown variant {variant!r}; available: {', '.join(sorted(module.VARIANTS))}")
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
