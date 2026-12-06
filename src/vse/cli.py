"""Command-line entry points: `vse e0 | e1 | e2 | e3 | e4 | report | check-docs`."""

from __future__ import annotations

from pathlib import Path

import typer

from vse.experiments.common import ROOT, Context

app = typer.Typer(add_completion=False, no_args_is_help=True)
CONFIG = typer.Option(ROOT / "configs" / "default.yaml", "--config", help="configuration file")


def _ctx(config: Path) -> Context:
    ctx = Context(Path(config))
    ctx.setup()
    return ctx


@app.command()
def e0(config: Path = CONFIG) -> None:
    """Provenance, v2 reproduction gate and toy validations."""
    from vse.experiments import e0_validate

    e0_validate.run(_ctx(config))


@app.command()
def e1(config: Path = CONFIG) -> None:
    """PBDW field reconstruction of the wake."""
    from vse.experiments import e1_pbdw

    e1_pbdw.run(_ctx(config))


@app.command()
def e2(config: Path = CONFIG) -> None:
    """Latent-SDE stochastic ROMs (fully learned, hybrid) against v2."""
    from vse.experiments import e2_latent_sde

    e2_latent_sde.run(_ctx(config))


@app.command()
def e3(config: Path = CONFIG) -> None:
    """Combined twin against the v2 twin."""
    from vse.experiments import e3_combined

    e3_combined.run(_ctx(config))


@app.command()
def e4(config: Path = CONFIG) -> None:
    """Identifiability of Ur against Ur."""
    from vse.experiments import e4_identifiability

    e4_identifiability.run(_ctx(config))


@app.command()
def report(config: Path = CONFIG) -> None:
    """Figures and results/summary.json."""
    from vse.experiments import report as rep

    rep.run(_ctx(config))


@app.command("check-docs")
def check_docs(config: Path = CONFIG) -> None:
    """Every number in README and RESULTS_SUMMARY must match results/summary.json."""
    from vse.experiments import report as rep

    bad = rep.check_docs(_ctx(config))
    if bad:
        for b in bad:
            typer.echo(f"mismatch: {b}")
        raise typer.Exit(1)
    typer.echo("docs consistent with results/summary.json")


if __name__ == "__main__":
    app()
