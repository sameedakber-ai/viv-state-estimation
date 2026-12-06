"""Command-line interface: one command per experiment (see the Makefile)."""

from __future__ import annotations

import logging
from pathlib import Path

import typer

from vdt.config import load_config
from vdt.experiments.common import BACKENDS, Paths

app = typer.Typer(add_completion=False, help="Digital twin of vortex-induced vibration.")

REPO = Path(__file__).resolve().parents[2]
CONFIG = typer.Option(REPO / "configs" / "default.yaml", "--config", help="YAML configuration.")
BACKEND = typer.Option("openfoam", "--backend", help=f"one of {BACKENDS}")


def _setup(config: Path, backend: str) -> tuple:
    if backend not in BACKENDS:
        raise typer.BadParameter(f"backend must be one of {BACKENDS}")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)  # reproducible linear algebra
    return load_config(config), Paths(REPO, backend)


@app.command()
def verify(
    config: Path = CONFIG, backend: str = BACKEND, runs_only: bool = typer.Option(False)
) -> None:
    """E0: fixed-cylinder benchmark, mesh and time-step checks, moving-mesh quality."""
    from vdt.experiments import e0_verify

    e0_verify.run(*_setup(config, backend), runs_only=runs_only)


@app.command()
def campaign(
    config: Path = CONFIG,
    backend: str = BACKEND,
    groups: str = typer.Option("train,interp,extrap,truth", help="comma-separated groups"),
) -> None:
    """CFD training, test and twin truth runs (cached, resumable)."""
    from vdt.experiments import campaign as c

    c.run(*_setup(config, backend), groups=tuple(groups.split(",")))


@app.command()
def rom(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """E1: DMD, POD-LSTM and CAE-LSTM trained and judged on closed-loop rollouts."""
    from vdt.experiments import e1_rom

    e1_rom.run(*_setup(config, backend))


@app.command()
def twin(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """E2: ensemble Kalman filter twin on the synthetic truth runs."""
    from vdt.experiments import e2_twin

    e2_twin.run(*_setup(config, backend))


@app.command()
def report(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """Figures and results/summary.json from the experiment outputs."""
    from vdt.experiments import report as rep

    rep.run(*_setup(config, backend))


@app.command("check-docs")
def check_docs(config: Path = CONFIG, backend: str = BACKEND) -> None:
    """Check that every number quoted in the docs matches results/summary.json."""
    from vdt.experiments import report as rep

    rep.check_docs(*_setup(config, backend))


if __name__ == "__main__":
    app()
