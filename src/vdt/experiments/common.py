"""Shared paths, backends and run specifications for the experiment drivers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vdt.cache import ResultCache
from vdt.config import Config
from vdt.simulators.base import FREE, RunSpec

BACKENDS = ("openfoam", "analytic")


@dataclass(frozen=True)
class Paths:
    """Repository locations. ``backend`` selects separate data and result trees."""

    repo: Path
    backend: str = "openfoam"
    models_name: str = "models"  # data/<models_name> holds the trained weights

    @property
    def cases(self) -> Path:
        return self.repo / "cases"

    @property
    def runs(self) -> Path:
        return self.repo / "runs" / self.backend

    @property
    def data(self) -> Path:
        sub = "cfd" if self.backend == "openfoam" else f"cfd_{self.backend}"
        return self.repo / "data" / sub

    @property
    def models(self) -> Path:
        sub = self.models_name if self.backend == "openfoam" else f"models_{self.backend}"
        return self.repo / "data" / sub

    @property
    def results(self) -> Path:
        sub = "" if self.backend == "openfoam" else self.backend
        return self.repo / "results" / sub if sub else self.repo / "results"

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    @property
    def logs(self) -> Path:
        return self.runs / "logs"


def make_simulator(cfg: Config, paths: Paths) -> Any:
    """Backend instance writing its cache under ``paths.data``."""
    cache = ResultCache(paths.data)
    if paths.backend == "openfoam":
        from vdt.simulators.openfoam import OpenFOAMSimulator

        return OpenFOAMSimulator(cfg, paths.cases, paths.runs, cache)
    if paths.backend == "analytic":
        from vdt.simulators.analytic import AnalyticSimulator

        return AnalyticSimulator(cfg, cache)
    raise ValueError(f"unknown backend {paths.backend}")


def nominal_period(cfg: Config) -> float:
    """Fixed-cylinder shedding period 1 / St_ref in units of D/U (converts cycles to time)."""
    return 1.0 / cfg.verification.St_ref


def snap(t: float, dt: float) -> float:
    return round(t / dt) * dt


def free_spec(cfg: Config, label: str, ur: float, **kw: Any) -> RunSpec:
    """A recorded free-vibration run on the production mesh and time step."""
    base = {
        "mesh": cfg.mesh.production,
        "time": cfg.time.production,
        "record": True,
        "max_settle_time": cfg.cases.max_settle_time,
    }
    base.update(kw)
    return RunSpec(label=label, kind=FREE, ur=float(ur), **base)


def truth_spec(cfg: Config, name: str) -> RunSpec:
    """Twin truth run T1, T2 or T3 (synthetic data, never used for training or tuning)."""
    t = cfg.cases.truth[name]
    T0 = nominal_period(cfg)
    si = cfg.protocol.sample_interval
    if t.kind == "constant":
        return free_spec(cfg, name, t.ur, record_time=snap(t.record_cycles * T0, si))
    t_pre = snap(t.pre_cycles * T0, si)
    if t.kind == "step":
        # a step realised over one sample interval
        sched = ((t_pre, t.ur), (t_pre + si, t.ur_after))
        total = t_pre + snap(t.post_cycles * T0, si)
    else:
        t_ramp = snap(t.ramp_cycles * T0, si)
        sched = ((t_pre, t.ur), (t_pre + t_ramp, t.ur_after))
        total = t_pre + t_ramp + snap(t.post_cycles * T0, si)
    return free_spec(cfg, name, t.ur, record_time=total, schedule=sched)


def campaign_specs(cfg: Config) -> dict[str, list[RunSpec]]:
    """All recorded runs: training, interpolation, extrapolation and twin truth runs.

    The interpolation case at the T1 reduced velocity is the T1 run itself.
    """
    t1 = cfg.cases.truth["T1"]
    out: dict[str, list[RunSpec]] = {
        "train": [free_spec(cfg, f"train_ur{u:.2f}", u) for u in cfg.cases.train_ur],
        "interp": [
            truth_spec(cfg, "T1")
            if math.isclose(u, t1.ur)
            else free_spec(cfg, f"interp_ur{u:.2f}", u)
            for u in cfg.cases.interp_ur
        ],
        "extrap": [free_spec(cfg, f"extrap_ur{u:.2f}", u) for u in cfg.cases.extrap_ur],
        "extra": [free_spec(cfg, f"train_ur{u:.2f}", u) for u in cfg.cases.train_ur_extra],
        "truth": [truth_spec(cfg, n) for n in ("T1", "T2", "T3")],
    }
    return out


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o: Any) -> Any:
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o).__name__)

    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=default) + "\n")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())
