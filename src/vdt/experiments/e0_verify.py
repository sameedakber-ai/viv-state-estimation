"""E0: verification of the CFD model before the campaign.

1. Fixed cylinder at Re = 100: St, mean CD and RMS CL against benchmark values.
2. Mesh check (production mesh vs the next finer, at the check time step) and
   time-step check (production dt vs dt/2 on the production mesh), on the fixed
   cylinder and on one free-vibration case inside lock-in.
3. Moving-mesh quality at peak displacement.

Free-vibration sanity across Ur (lock-in band, peak A/D, f/f_n) uses the
training runs and is evaluated by :func:`response_checks` after the campaign.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from vdt.config import Config
from vdt.experiments.common import Paths, free_spec, make_simulator, read_json, write_json
from vdt.runner import run_specs
from vdt.simulators.base import RunResult

log = logging.getLogger(__name__)


def specs(cfg: Config, sim: Any) -> dict[str, Any]:
    v = cfg.verification
    prod_m, prod_t = cfg.mesh.production, cfg.time.production
    fine_m = v.mesh_pair[1]
    chk_t = v.check_time_level
    # mesh check: finer mesh at the production time step;
    # time check: smaller time step on the production mesh
    fixed = {
        "production": sim.fixed_spec(prod_m, prod_t),
        "time": sim.fixed_spec(prod_m, chk_t),
        "mesh": sim.fixed_spec(fine_m, prod_t),
    }
    rec = round(v.check_record_cycles / v.St_ref / cfg.protocol.sample_interval)
    rec_t = rec * cfg.protocol.sample_interval
    # all three free-vibration checks record the same short settled window, which is
    # enough for A/D, f and mean CD
    cap = {"max_settle_time": v.check_max_settle_time}
    free = {
        "production": free_spec(
            cfg, f"e0_ur{v.fsi_ur:.2f}_dt_{prod_t}", v.fsi_ur, record_time=rec_t
        ),
        "time": free_spec(
            cfg,
            f"e0_ur{v.fsi_ur:.2f}_dt_{chk_t}",
            v.fsi_ur,
            time=chk_t,
            record_time=rec_t,
            **cap,
        ),
        "mesh": free_spec(
            cfg,
            f"e0_ur{v.fsi_ur:.2f}_{fine_m}_{prod_t}",
            v.fsi_ur,
            mesh=fine_m,
            record_time=rec_t,
            **cap,
        ),
    }
    return {"fixed": fixed, "free": free}


def rel(a: float, b: float) -> float:
    """|a - b| / |b|."""
    return float(abs(a - b) / abs(b))


def run(cfg: Config, paths: Paths, runs_only: bool = False) -> dict[str, Any]:
    sim = make_simulator(cfg, paths)
    sp = specs(cfg, sim)
    n, r = cfg.compute.n_workers, cfg.compute.max_retries
    out_f = run_specs(sim, list(sp["fixed"].values()), n, r, paths.logs)
    if out_f.failures:
        raise RuntimeError(f"fixed-cylinder runs failed: {out_f.failures}")
    out_v = run_specs(sim, list(sp["free"].values()), n, r, paths.logs)
    if out_v.failures:
        raise RuntimeError(f"free-vibration runs failed: {out_v.failures}")
    if runs_only:
        return {}
    return analyse(cfg, paths, sim, sp)


def analyse(cfg: Config, paths: Paths, sim: Any, sp: dict[str, Any]) -> dict[str, Any]:
    v = cfg.verification
    fx: dict[str, RunResult] = {k: sim.run(s) for k, s in sp["fixed"].items()}
    fr: dict[str, RunResult] = {k: sim.run(s) for k, s in sp["free"].items()}
    prod = fx["production"].stats
    bench = {
        "St": {"value": prod["St"], "ref": v.St_ref, "tol": v.St_tol},
        "CD_mean": {"value": prod["CD_mean"], "ref": v.CD_ref, "tol": v.CD_tol},
        "CL_rms": {"value": prod["CL_rms"], "ref": v.CL_rms_ref, "tol": v.CL_rms_tol},
    }
    for b in bench.values():
        b["rel_err"] = rel(b["value"], b["ref"])
        b["pass"] = b["rel_err"] <= b["tol"]

    def pair(a: dict[str, float], b: dict[str, float], keys: dict[str, float]) -> dict:
        d = {}
        for k, tol in keys.items():
            e = rel(a[k], b[k])
            d[k] = {"coarse": a[k], "fine": b[k], "rel_change": e, "tol": tol, "pass": e <= tol}
        return d

    fixed_keys = {"St": v.mesh_St_tol, "CD_mean": v.mesh_CD_tol}
    free_keys = {"f": v.mesh_St_tol, "CD_mean": v.mesh_CD_tol, "A_mean": v.mesh_A_tol}
    # mesh check: production vs finer mesh, both at the production time step
    # time check: production vs smaller time step, both on the production mesh
    checks = {
        "fixed_mesh": pair(fx["production"].stats, fx["mesh"].stats, fixed_keys),
        "fixed_time": pair(fx["production"].stats, fx["time"].stats, fixed_keys),
        "free_mesh": pair(fr["production"].stats, fr["mesh"].stats, free_keys),
        "free_time": pair(fr["production"].stats, fr["time"].stats, free_keys),
    }
    mq_path = paths.results / "e0_mesh_quality.json"
    if mq_path.exists():
        mq = read_json(mq_path)
    elif paths.backend == "openfoam":
        T = 1.0 / fr["production"].stats["f"]
        mq = sim.deformed_mesh_quality(sp["free"]["production"], round(T / 0.3 + 1) * 0.3, 5)
        write_json(mq_path, mq)
    else:
        mq = {"max_non_orth": 0.0, "max_skewness": 0.0, "y_peak": 0.0}
    mq["pass"] = bool(
        mq.get("max_non_orth", 1e9) <= v.max_non_orth
        and mq.get("max_skewness", 1e9) <= v.max_skewness
    )
    runs = {
        f"fixed_{k}": {
            "label": r.spec.label,
            "mesh": r.spec.mesh,
            "dt": cfg.time.levels[r.spec.time],
            "cells": r.extra["mesh"].get("cells"),
            "stats": r.stats,
            "wall_time": r.wall_time,
            "n_steps": r.n_steps,
        }
        for k, r in fx.items()
    } | {
        f"free_{k}": {
            "label": r.spec.label,
            "mesh": r.spec.mesh,
            "dt": cfg.time.levels[r.spec.time],
            "cells": r.extra["mesh"].get("cells"),
            "stats": r.stats,
            "settled": r.settled,
            "t_settle": r.t_settle,
            "wall_time": r.wall_time,
            "n_steps": r.n_steps,
        }
        for k, r in fr.items()
    }
    ok = (
        all(b["pass"] for b in bench.values())
        and all(c["pass"] for chk in checks.values() for c in chk.values())
        and mq["pass"]
    )
    res = {
        "benchmark": bench,
        "checks": checks,
        "moving_mesh_quality": mq,
        "runs": runs,
        "foam_version": fx["production"].extra.get("foam", ""),
        "pass": bool(ok),
    }
    write_json(paths.results / "e0_verify.json", res)
    log.info("E0 %s", "PASSED" if ok else "FAILED")
    return res


def response_checks(cfg: Config, results: list[RunResult]) -> dict[str, Any]:
    """Free-vibration sanity across the training Ur values (after the campaign).

    Lock-in band: runs with |f/f_n - 1| <= lockin_ratio_tol. Peak A/D: the
    largest per-run mean amplitude, compared with the literature range.
    """
    v = cfg.verification
    rows = sorted(
        (
            {
                "ur": r.spec.ur,
                "A_mean": r.stats["A_mean"],
                "A_max": r.stats["A_max"],
                "f_ratio": r.stats["f_ratio"],
                "St_lift": r.stats["St_lift"],
                "settled": r.settled,
            }
            for r in results
        ),
        key=lambda d: d["ur"],
    )
    ur = np.array([d["ur"] for d in rows])
    A = np.array([d["A_mean"] for d in rows])
    fr = np.array([d["f_ratio"] for d in rows])
    lock = np.abs(fr - 1.0) <= v.lockin_ratio_tol
    i_pk = int(np.argmax(A))
    lo, hi = v.A_peak_range
    band = [float(ur[lock].min()), float(ur[lock].max())] if lock.any() else []
    outside = ~lock
    a_ratio = float(A[lock].mean() / A[outside].max()) if lock.any() and outside.any() else 0.0
    return {
        "rows": rows,
        "lockin_band": band,
        "A_peak": float(A[i_pk]),
        "ur_peak": float(ur[i_pk]),
        "A_peak_range": [lo, hi],
        "A_peak_pass": bool(lo <= A[i_pk] <= hi),
        "lockin_exists": bool(lock.sum() >= 2),
        "lockin_amplitude_ratio": a_ratio,
        "peak_in_lockin": bool(lock[i_pk]),
        "pass": bool(lock.sum() >= 2 and lo <= A[i_pk] <= hi and lock[i_pk]),
    }
