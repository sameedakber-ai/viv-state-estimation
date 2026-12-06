"""Analytic toy backend, for tests only (never used for reported results).

A wake-oscillator model in the spirit of Facchinetti, de Langre and Biolley
(2004): a van der Pol oscillator q(t) for the near-wake lift, coupled to the
spring-mass cylinder through the acceleration,

    y'' + 2 zeta w_n y' + w_n^2 y = M q,
    q'' + eps w_f (q^2 - 1) q' + w_f^2 q = A_c y'',

with w_n = 2 pi / Ur and w_f = 2 pi St (non-dimensional time t U / D). It
locks in near Ur = 1 / St. The body-frame "vorticity" is a synthetic vortex
street whose phase and strength follow the analytic signal of q; pressure
probes are linear in the same signal. The fields are smooth and low rank,
which is all the pipeline tests need.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from vdt.cache import ResultCache, hash_payload
from vdt.config import Config, to_dict
from vdt.sampling import bilinear, grid_from_config
from vdt.simulators.base import FIXED, RunData, RunResult, RunSpec

ST = 0.2  # toy Strouhal number
EPS = 0.3
A_COUPLE = 12.0
M_FORCE = 0.004
ZETA_TOY = 0.03  # structural damping of the toy (bounds the resonant response)
DT = 0.02  # integration output step, D/U
SETTLE_TIME = 300.0  # toy runs always discard this much before recording
CONVECTION = 0.8  # vortex convection speed, units of U
WAVENUMBER = 2 * math.pi * ST / CONVECTION
VERSION = 1


def _schedule_ur(spec: RunSpec, t_rel: np.ndarray) -> np.ndarray:
    if not spec.schedule:
        return np.full_like(t_rel, spec.ur)
    ts = np.array([p[0] for p in spec.schedule])
    us = np.array([p[1] for p in spec.schedule])
    return np.interp(t_rel, ts, us)


def integrate(spec: RunSpec, t_end: float, t_rec: float, zeta: float) -> tuple[np.ndarray, ...]:
    """Integrate the coupled oscillators; returns (t, y, y', q, q') on a DT grid."""
    w_f = 2 * math.pi * ST

    def rhs(t: float, s: np.ndarray) -> np.ndarray:
        y, yd, q, qd = s
        ur = float(_schedule_ur(spec, np.array([t - t_rec]))[0]) if t > t_rec else spec.ur
        w_n = 2 * math.pi / ur
        ydd = M_FORCE * q - 2 * zeta * w_n * yd - w_n**2 * y
        qdd = A_COUPLE * ydd - EPS * w_f * (q**2 - 1) * qd - w_f**2 * q
        return np.array([yd, ydd, qd, qdd])

    t = np.arange(0.0, t_end + 1e-9, DT)
    sol = solve_ivp(rhs, (0.0, t[-1]), [0.0, 0.0, 0.1, 0.0], t_eval=t, rtol=1e-8, atol=1e-10)
    return sol.t, sol.y[0], sol.y[1], sol.y[2], sol.y[3]


def synthetic_fields(
    grid: Any, q: np.ndarray, qd: np.ndarray, y: np.ndarray
) -> dict[str, np.ndarray]:
    """Vortex-street vorticity, velocity and pressure fields, (n, ny, nx) each."""
    w_f = 2 * math.pi * ST
    z = q + 1j * qd / w_f  # analytic signal of q
    xx, yy = np.meshgrid(grid.x, grid.y)
    env = np.clip(xx - 0.5, 0, None) * np.exp(-np.clip(xx - 0.5, 0, None) / 6.0)
    b = 0.5
    rows = np.exp(-((yy - b) ** 2) / 0.3) - np.exp(-((yy + b) ** 2) / 0.3)
    wave = np.exp(-1j * WAVENUMBER * xx)
    mean = 0.8 * env * rows
    fluct = np.real(z[:, None, None] * (env * wave * (rows + 0.6 * np.abs(rows)))[None])
    tilt = 0.3 * y[:, None, None] * (env * np.exp(-(yy**2) / 0.5))[None]
    vort = mean[None] + fluct + tilt
    u = (
        1.0
        - 0.3 * env[None] * np.exp(-(yy**2))
        + 0.1 * np.real(z[:, None, None] * (env * wave * yy * np.exp(-(yy**2)))[None])
    )
    v = 0.2 * np.real(1j * z[:, None, None] * (env * wave * np.exp(-(yy**2)))[None])
    p = -0.3 * env[None] * np.exp(-(yy**2)) + 0.2 * np.real(
        z[:, None, None] * (env * wave * np.exp(-((yy - 0.3) ** 2)))[None]
    )
    out = {"vorticity": vort, "u": u, "v": v, "p": p}
    for k in out:
        out[k][:, grid.mask] = 0.0
    return out


class AnalyticSimulator:
    """Toy backend with the same interface as the OpenFOAM backend."""

    name = "analytic"

    def __init__(self, cfg: Config, cache: ResultCache) -> None:
        self.cfg = cfg
        self.cache = cache
        self.grid = grid_from_config(cfg.sampling, cfg.protocol.y_margin)

    def cache_key(self, spec: RunSpec) -> str:
        return hash_payload(
            {
                "backend": self.name,
                "version": VERSION,
                "spec": spec.key_dict(),
                "sampling": to_dict(self.cfg.sampling),
                "protocol": to_dict(self.cfg.protocol),
                "toy": [ST, EPS, A_COUPLE, M_FORCE, ZETA_TOY],
            }
        )

    def fixed_spec(self, mesh: str, time_level: str) -> RunSpec:
        return RunSpec(label=f"fixed_{mesh}_{time_level}", kind=FIXED, mesh=mesh, time=time_level)

    def load_data(self, result: RunResult, fields: tuple[str, ...] | None = None) -> RunData:
        return RunData.load(self.cache.root / result.data_file, fields)

    def run(self, spec: RunSpec) -> RunResult:
        key = self.cache_key(spec)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        t0 = time.time()
        p = self.cfg.protocol
        si = p.sample_interval
        t_rec = SETTLE_TIME
        if spec.kind == FIXED:
            rec_len = p.fixed_average_time
        elif spec.record_time > 0:
            rec_len = spec.record_time
        else:
            rec_len = (p.record_cycles + 1) / ST
        rec_len = math.ceil(rec_len / si - 1e-9) * si
        zeta = ZETA_TOY
        ur = spec.ur if spec.kind != FIXED else 1e6  # a very stiff spring is a fixed cylinder
        sp = RunSpec(**{**spec.__dict__, "ur": ur})
        t, y, _yd, q, qd = integrate(sp, t_rec + rec_len, t_rec, zeta)
        cl = 0.3 * q
        cd = 1.3 + 0.05 * q**2
        stride = round(si / DT)
        idx = np.nonzero(t > t_rec + 1e-9)[0][stride - 1 :: stride]
        ts = t[idx]
        urs = _schedule_ur(sp, ts - t_rec)
        ur_t = np.where(t > t_rec, _schedule_ur(sp, t - t_rec), ur)
        if spec.record:
            f = synthetic_fields(self.grid, q[idx], qd[idx], y[idx])
            wake = bilinear(self.grid, f["p"], np.asarray(self.cfg.sampling.wake_probes, float))
            surf = np.column_stack(
                [0.5 * q[idx], -0.4 + 0.1 * q[idx] ** 2, 0.3 * qd[idx], -0.2 * q[idx]]
            )
            fields = {k: f[k].astype(np.float32) for k in ("vorticity", "u", "v")}
        else:
            ts, urs = np.zeros(0), np.zeros(0)
            wake, surf, fields = np.zeros((0, 0)), np.zeros((0, 0)), {}
        data = RunData(
            t=t,
            y=y,
            cl=cl,
            cd=cd,
            ur_t=ur_t,
            ts=ts,
            ys=y[idx] if spec.record else np.zeros(0),
            urs=urs,
            fields=fields,
            wake_p=wake,
            surf_p=surf,
            x=self.grid.x,
            ygrid=self.grid.y,
            mask=self.grid.mask,
        )
        data_file = f"{key}.npz"
        data.save(self.cache.root / data_file)
        from vdt.postprocess import force_stats, response_stats

        m = t > t_rec
        fs = force_stats(t[m], cd[m], cl[m])
        stats = {"St": fs.St, "CD_mean": fs.CD_mean, "CL_rms": fs.CL_rms, "St_lift": fs.St}
        if spec.kind != FIXED:
            rs = response_stats(t[m], y[m], 1.0 / spec.ur)
            stats.update(
                A_mean=rs.A_mean,
                A_max=rs.A_max,
                A_rms_sqrt2=rs.A_rms_sqrt2,
                f=rs.f,
                f_ratio=rs.f_ratio,
            )
            stats["n_cycles"] = float(rs.n_cycles)
        res = RunResult(
            spec=spec,
            key=key,
            settled=True,
            t_settle=t_rec,
            t_record=t_rec,
            stats=stats,
            wall_time=time.time() - t0,
            n_steps=len(t),
            backend=self.name,
            data_file=data_file,
            extra={"mesh": {"cells": 0.0}},
        )
        self.cache.put(res)
        return res
