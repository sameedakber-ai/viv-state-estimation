"""Run specification and result record shared by all simulation backends."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

FIXED, FREE = "fixed", "free"


@dataclass(frozen=True)
class RunSpec:
    """One simulation request.

    Attributes:
        label: short human-readable name (e.g. ``train_ur5.40``).
        kind: ``fixed`` (stationary cylinder) or ``free`` (elastically mounted).
        ur: reduced velocity at the start of the run (free runs).
        mesh: mesh level name.
        time: time-step level name.
        record: if True, sample fields and probes once the response has settled.
        schedule: piecewise-linear Ur(t_rec) after the recording starts, as
            ((t_rec, Ur), ...) with t_rec measured from the start of recording in
            units of D/U. Empty: constant Ur. Ramps are realised as a staircase.
        record_time: recording length, D/U (0: use ``record_cycles`` of the protocol).
        max_settle_time: settling cap for this run, D/U (0: the protocol value).
    """

    label: str
    kind: str
    ur: float = 0.0
    mesh: str = "medium"
    time: str = "base"
    record: bool = False
    schedule: tuple[tuple[float, float], ...] = ()
    record_time: float = 0.0
    max_settle_time: float = 0.0

    def key_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("label")
        if d["max_settle_time"] == 0.0:  # fields added later are omitted at their defaults
            d.pop("max_settle_time")
        return d


@dataclass
class RunResult:
    """Summary of one run (JSON) plus the path of its array data (npz).

    Attributes:
        spec: the request.
        key: cache key.
        settled: True if the amplitude settled before recording (always True for fixed).
        t_settle: time at which the settling window started, D/U (NaN if not settled).
        t_record: time at which recording started, D/U (NaN if not recorded).
        stats: scalar diagnostics (St, CD_mean, CL_rms, A_mean, f_ratio, ...).
        wall_time: total solver wall-clock time, s.
        n_steps: number of solver time steps.
        backend: name of the backend.
        data_file: npz file (relative to the data root) with the arrays.
        extra: other diagnostics (mesh size, mesh quality, NaN counts, ...).
    """

    spec: RunSpec
    key: str
    settled: bool
    t_settle: float
    t_record: float
    stats: dict[str, float]
    wall_time: float
    n_steps: int
    backend: str
    data_file: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["spec"]["schedule"] = [list(p) for p in self.spec.schedule]
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> RunResult:
        s = dict(d["spec"])
        s["schedule"] = tuple(tuple(float(v) for v in p) for p in s.get("schedule", ()))
        return cls(
            spec=RunSpec(**s),
            key=d["key"],
            settled=bool(d["settled"]),
            t_settle=float(d["t_settle"]),
            t_record=float(d["t_record"]),
            stats={k: float(v) for k, v in d["stats"].items()},
            wall_time=float(d["wall_time"]),
            n_steps=int(d["n_steps"]),
            backend=d["backend"],
            data_file=d["data_file"],
            extra=dict(d.get("extra", {})),
        )


@dataclass
class RunData:
    """Arrays of one run.

    Attributes:
        t: (n_t,) solver output times, D/U.
        y: (n_t,) cylinder displacement y/D (zeros for a fixed cylinder).
        cl, cd: (n_t,) lift and drag coefficients.
        ur_t: (n_t,) reduced velocity in effect at each time.
        ts: (n_s,) snapshot times, D/U (empty if not recorded).
        ys: (n_s,) displacement at the snapshot times.
        urs: (n_s,) reduced velocity at the snapshot times.
        fields: dict of (n_s, ny, nx) float32 body-frame fields (vorticity, u, v).
        wake_p: (n_s, n_wake) kinematic pressure at the body-frame wake probes.
        surf_p: (n_s, n_surf) kinematic pressure at the surface probes.
        x, ygrid: grid coordinates; mask: (ny, nx) masked points.
    """

    t: np.ndarray
    y: np.ndarray
    cl: np.ndarray
    cd: np.ndarray
    ur_t: np.ndarray
    ts: np.ndarray
    ys: np.ndarray
    urs: np.ndarray
    fields: dict[str, np.ndarray]
    wake_p: np.ndarray
    surf_p: np.ndarray
    x: np.ndarray
    ygrid: np.ndarray
    mask: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            t=self.t,
            y=self.y,
            cl=self.cl,
            cd=self.cd,
            ur_t=self.ur_t,
            ts=self.ts,
            ys=self.ys,
            urs=self.urs,
            wake_p=self.wake_p,
            surf_p=self.surf_p,
            x=self.x,
            ygrid=self.ygrid,
            mask=self.mask,
            **{f"field_{k}": v.astype(np.float32) for k, v in self.fields.items()},
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, fields: tuple[str, ...] | None = None) -> RunData:
        with np.load(path) as z:
            names = [k[6:] for k in z.files if k.startswith("field_")]
            keep = names if fields is None else [n for n in names if n in fields]
            return cls(
                t=z["t"],
                y=z["y"],
                cl=z["cl"],
                cd=z["cd"],
                ur_t=z["ur_t"],
                ts=z["ts"],
                ys=z["ys"],
                urs=z["urs"],
                fields={n: z[f"field_{n}"] for n in keep},
                wake_p=z["wake_p"],
                surf_p=z["surf_p"],
                x=z["x"],
                ygrid=z["ygrid"],
                mask=z["mask"],
            )


class Simulator(Protocol):
    """A backend that maps a :class:`RunSpec` to a :class:`RunResult`."""

    name: str

    def run(self, spec: RunSpec) -> RunResult: ...

    def cache_key(self, spec: RunSpec) -> str: ...

    def load_data(self, result: RunResult, fields: tuple[str, ...] | None = None) -> RunData: ...
