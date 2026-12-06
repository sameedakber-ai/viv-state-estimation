"""The v2 scenarios T1 to T3 and their metrics, for any twin.

The per-seed loop and every metric follow ``vdt.experiments.e2_v2.run``
(imported functions: ``spinup_mask``, ``coverages``, ``response_period``,
``reconvergence_lag``, ``window``, ``window_mean``; v2 seeds
``seed + 104729 i + 3``; v2 default sensors y plus probes 2 and 3), so the v2
twin and the twins of this repository are scored by the same code on the same
readings.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from vdt.config import Config as V2Config
from vdt.experiments.common import campaign_specs
from vdt.experiments.e2_twin import coverages, response_period, spinup_mask
from vdt.rom.data import Series
from vdt.twin.metrics import reconvergence_lag, window, window_mean
from vdt.twin.scenarios import TwinOutput
from vdt.twin.sensors import SensorSet

RunFn = Callable[[Series, SensorSet, int], TwinOutput]


def truth_seed(v2: V2Config, i: int) -> int:
    """Seed of the i-th truth repetition (v2 ``e2_v2.run``)."""
    return v2.seed + 104729 * i + 3


def default_sensors(v2: V2Config) -> SensorSet:
    return SensorSet(probes=tuple(v2.twin.probes_default), use_y=True)


def evaluate_scenarios(
    v2: V2Config,
    truths: dict[str, Series],
    run_fn: RunFn,
    keep: int = 1,
    seeds: int | None = None,
    names: tuple[str, ...] = ("T1", "T2", "T3"),
    workers: int = 1,
) -> dict[str, Any]:
    """Per-seed twin runs on the truth scenarios and the v2 metrics.

    Returns per scenario: per-seed rows, mean coverages (y, probes, Ur), the
    median field error after the spin-up, T1 Ur error and containment, T2
    re-convergence lag, T2 and T3 Ur tracking error, median wall time per step;
    and ``_outputs``: the first ``keep`` twin outputs of each scenario.

    A name that is not a v2 truth scenario (an unseen-Ur run at constant Ur)
    is scored like T1 without the T1 window: Ur error and containment of the
    90 % interval, averaged after the spin-up.

    ``workers`` > 1 runs the (scenario, seed) twin runs in forked processes
    (``vse.experiments.common.fork_map``); each run is seeded explicitly. A
    twin output may carry ``extra["post"]`` (any picklable summary computed
    by ``run_fn``); it is kept in the per-seed rows.
    """
    from vse.experiments.common import fork_map

    tw = v2.twin
    sens = default_sensors(v2)
    t_specs = {s.label: s for s in campaign_specs(v2)["truth"]}
    n_seeds = tw.seeds if seeds is None else seeds
    res: dict[str, Any] = {}
    kept: dict[str, list[TwinOutput]] = {}
    jobs = [(name, i) for name in names for i in range(n_seeds)]

    def one(job: tuple[str, int]) -> TwinOutput:
        o = run_fn(truths[job[0]], sens, truth_seed(v2, job[1]))
        if job[1] >= keep and o.extra is not None:
            o.extra.pop("members", None)
        return o

    outs = dict(zip(jobs, fork_map(one, jobs, workers), strict=True))
    for name in names:
        s, spec = truths[name], t_specs.get(name)
        T = s.period
        rows = []
        kept[name] = []
        for i in range(n_seeds):
            o = outs[(name, i)]
            if i < keep:
                kept[name].append(o)
            m = spinup_mask(o, T, tw.spinup_cycles)
            row: dict[str, Any] = {
                "coverage": coverages(o, m, sens),
                "wall_per_step": o.wall_per_step,
                "field_err_after_spinup": float(np.nanmean(o.field_err[m])),
                "y_rmse_after_spinup": float(np.sqrt(np.mean((o.y_mean[m] - o.y_true[m]) ** 2))),
            }
            if o.extra is not None and "post" in o.extra:
                row["post"] = o.extra["post"]
            if spec is None:
                row |= {
                    "ur_err": float(np.mean(np.abs(o.ur_mean[m] - s.ur[m]) / s.ur[m])),
                    "ur_contains": float(
                        np.mean((o.ur_lo[m] <= s.ur[m]) & (s.ur[m] <= o.ur_hi[m]))
                    ),
                }
            elif name == "T1":
                wm = window(o.ts, o.ts[0], T, *tw.t1_window)
                k10 = int(np.argmin(np.abs(o.ts - (o.ts[0] + tw.t1_window[0] * T))))
                row |= {
                    "field_err_enkf": window_mean(o.field_err, wm),
                    "ur_err": abs(window_mean(o.ur_mean, wm) - s.ur[0]) / s.ur[0],
                    "ur_contains": bool(o.ur_lo[k10] <= s.ur[0] <= o.ur_hi[k10]),
                }
            else:
                t_change = s.ts[0] + spec.schedule[0][0]
                ur_new = spec.schedule[-1][1]
                after = o.ts >= t_change
                row["ur_track_err"] = float(
                    np.mean(np.abs(o.ur_mean[after] - o.ur_true[after]) / o.ur_true[after])
                )
                if name == "T2":
                    lag = reconvergence_lag(o.ts, o.ur_mean, ur_new, t_change, tw.reconverge_tol)
                    row["lag_cycles"] = (
                        lag / response_period(s) if np.isfinite(lag) else float("inf")
                    )
            rows.append(row)
        d: dict[str, Any] = {"rows": rows, "period": T}
        d["coverage"] = {
            k: float(np.mean([r["coverage"][k] for r in rows])) for k in ("y", "probes", "ur")
        }
        d["field_err_twin"] = float(np.median([r["field_err_after_spinup"] for r in rows]))
        d["y_rmse_median"] = float(np.median([r["y_rmse_after_spinup"] for r in rows]))
        if name == "T2":
            d["lag_median_cycles"] = float(np.median([r["lag_cycles"] for r in rows]))
            d["lag_reconverged_frac"] = float(np.mean([np.isfinite(r["lag_cycles"]) for r in rows]))
        if spec is not None and name != "T1":
            d["ur_track_err_median"] = float(np.median([r["ur_track_err"] for r in rows]))
        else:
            d["ur_err_median"] = float(np.median([r["ur_err"] for r in rows]))
            d["ur_contains_frac"] = float(np.mean([r["ur_contains"] for r in rows]))
        d["wall_per_step_median"] = float(np.median([r["wall_per_step"] for r in rows]))
        res[name] = d
    res["_outputs"] = kept
    return res
