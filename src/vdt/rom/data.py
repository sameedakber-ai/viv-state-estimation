"""Snapshot series used by the reduced-order models.

A :class:`Series` holds one recorded run on the uniform snapshot grid: the
body-frame field (masked grid), the displacement, the reduced velocity in
effect and the wake-probe pressures. Training runs are split by time: the first
``1 - val_fraction`` of each run is for training, the rest for validation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from vdt.postprocess import cycles
from vdt.simulators.base import RunData, RunResult


@dataclass(frozen=True)
class Series:
    """One run on the snapshot grid.

    Attributes:
        label: run label.
        ts: (n,) snapshot times, D/U.
        field: (n, ny, nx) float32 body-frame field (masked points are 0).
        y: (n,) displacement y/D.
        ur: (n,) reduced velocity in effect.
        probes: (n, n_probes) kinematic wake-probe pressure.
        dt: snapshot interval, D/U.
        period: mean response period of y (or lift if y is tiny) over the run, D/U.
    """

    label: str
    ts: np.ndarray
    field: np.ndarray
    y: np.ndarray
    ur: np.ndarray
    probes: np.ndarray
    dt: float
    period: float

    def __len__(self) -> int:
        return len(self.ts)

    def slice(self, a: int, b: int) -> Series:
        return replace(
            self,
            ts=self.ts[a:b],
            field=self.field[a:b],
            y=self.y[a:b],
            ur=self.ur[a:b],
            probes=self.probes[a:b],
        )

    def steps_per_cycle(self) -> float:
        return self.period / self.dt


def series_from_run(result: RunResult, data: RunData, field: str) -> Series:
    """Build a :class:`Series` from a recorded run (``field``: vorticity)."""
    ts = data.ts
    dt = float(np.median(np.diff(ts)))
    m = data.t >= ts[0]
    c = cycles(data.t[m], data.y[m], level=float(np.mean(data.y[m])))
    if len(c) >= 3 and np.mean(c.amplitude) > 1e-3:
        period = float(np.mean(c.period))
    else:
        cl = cycles(data.t[m], data.cl[m])
        period = float(np.mean(cl.period))
    return Series(
        label=result.spec.label,
        ts=ts,
        field=data.fields[field].astype(np.float32),
        y=data.ys.astype(float),
        ur=data.urs.astype(float),
        probes=data.wake_p.astype(float),
        dt=dt,
        period=period,
    )


def split_by_time(s: Series, val_fraction: float) -> tuple[Series, Series]:
    """First (1 - val_fraction) of the run for training, the rest for validation."""
    n_tr = round(len(s) * (1.0 - val_fraction))
    return s.slice(0, n_tr), s.slice(n_tr, len(s))


@dataclass
class Scaler:
    """Per-component standardisation of the ROM state x = [latent, y]."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, floor: float = 1e-8, common: int = 0) -> Scaler:
        """Standardise each column; the first ``common`` columns share one scale.

        A shared scale (the largest standard deviation among them) keeps the
        relative size of POD coefficients, so a squared error in scaled units
        is proportional to the field L2 error.
        """
        std = np.maximum(x.std(axis=0), floor)
        if common:
            std[:common] = std[:common].max()
        return cls(mean=x.mean(axis=0), std=std)

    def fwd(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inv(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean

    def to_json(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Scaler:
        return cls(mean=np.asarray(d["mean"]), std=np.asarray(d["std"]))


def fluid_points(mask: np.ndarray) -> np.ndarray:
    """Flat indices of the unmasked grid points."""
    return np.nonzero(~mask.ravel())[0]
