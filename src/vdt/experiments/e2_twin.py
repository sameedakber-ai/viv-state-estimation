"""E2: the digital twin (EnKF around the better DL-ROM) on synthetic truth runs.

The truth runs T1 (constant Ur), T2 (step in Ur) and T3 (ramp in Ur) are CFD
runs that no model saw in training, tuning or selection. Inflation is tuned on
one training run only. Observation noise is synthetic, Gaussian, from fixed seeds.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import numpy as np

from vdt.config import Config
from vdt.experiments.common import Paths, campaign_specs, read_json, write_json
from vdt.experiments.e1_rom import fit_or_load, load_group, train_val
from vdt.postprocess import cycles
from vdt.rom.data import Series
from vdt.twin.metrics import coverage, reconvergence_lag, window, window_mean
from vdt.twin.scenarios import TwinOutput, TwinSettings, open_loop, run_twin
from vdt.twin.sensors import ProbeOperator, SensorSet

log = logging.getLogger(__name__)


def settings_from(
    cfg: Config, urs: list[float], inflation: float, N: int | None = None
) -> TwinSettings:
    tw = cfg.twin
    return TwinSettings(
        ensemble=N or tw.ensemble,
        inflation=inflation,
        ur_prior_mean=tw.ur_prior_mean,
        ur_prior_std=tw.ur_prior_std,
        ur_jitter=tw.ur_jitter,
        init_spread=tw.init_spread,
        sigma_y=tw.sigma_y,
        sigma_p_frac=tw.sigma_p_frac,
        hidden_update=tw.hidden_update,
        interval=tw.interval,
        ur_bounds=(min(urs), max(urs)),
        warm=cfg.rom.warmup_steps,
        levels=tuple(tw.coverage_levels),
        inflation_method=tw.inflation_method,
    )


def spinup_mask(o: TwinOutput, period: float, cycles_: float) -> np.ndarray:
    return o.ts >= o.ts[0] + cycles_ * period - 1e-9


def coverages(o: TwinOutput, m: np.ndarray, sensors: SensorSet) -> dict[str, Any]:
    """Coverage of the nominal interval: y and probes (predictive, vs readings), Ur (posterior)."""
    out: dict[str, Any] = {}
    j = 0
    if sensors.use_y:
        out["y"] = coverage(o.obs[m, 0], o.pred_lo[m, 0], o.pred_hi[m, 0])
        j = 1
    out["probes"] = (
        float(
            np.mean(
                [
                    coverage(o.obs[m, jj], o.pred_lo[m, jj], o.pred_hi[m, jj])
                    for jj in range(j, o.obs.shape[1])
                ]
            )
        )
        if o.obs.shape[1] > j
        else float("nan")
    )
    out["ur"] = coverage(o.ur_true[m], o.ur_lo[m], o.ur_hi[m])
    return out


def coverage_curve(
    o: TwinOutput, m: np.ndarray, levels: list[float], use_y: bool
) -> dict[str, list[float]]:
    """Coverage against nominal level for y (if observed), probes and Ur."""
    cy, cp, cu = [], [], []
    j0 = 1 if use_y else 0
    for i in range(len(levels)):
        if use_y:
            cy.append(coverage(o.obs[m, 0], o.pred_q[m, i, 0, 0], o.pred_q[m, i, 1, 0]))
        cp.append(
            float(
                np.mean(
                    [
                        coverage(o.obs[m, jj], o.pred_q[m, i, 0, jj], o.pred_q[m, i, 1, jj])
                        for jj in range(j0, o.obs.shape[1])
                    ]
                )
            )
        )
        cu.append(coverage(o.ur_true[m], o.ur_q[m, i, 0], o.ur_q[m, i, 1]))
    return {"y": cy, "probes": cp, "ur": cu}


def response_period(s: Series, a: float = 0.5) -> float:
    """Mean period of y over the last ``1 - a`` of the series (D/U)."""
    n0 = int(len(s) * a)
    c = cycles(s.ts[n0:], s.y[n0:], level=float(np.mean(s.y[n0:])))
    return float(np.mean(c.period)) if len(c) >= 2 else s.period


def _med(v: list[float]) -> float:
    a = np.asarray(v, float)
    return float(np.median(a)) if len(a) else float("nan")


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    tw, tg = cfg.twin, cfg.targets
    train = load_group(cfg, paths, "train")
    models = fit_or_load(cfg, paths, train)
    e1 = read_json(paths.results / "e1_rom.json")
    best = e1["best_dl"]
    rom = models["roms"][best]
    tr, va = train_val(cfg, train)
    x_tr = [rom.to_x(s.field, s.y) for s in tr]
    x_va = [rom.to_x(s.field, s.y) for s in va]
    probe_op = ProbeOperator.fit(
        np.vstack(x_tr),
        np.vstack([s.probes for s in tr]),
        np.vstack(x_va),
        np.vstack([s.probes for s in va]),
        tw.probe_alphas,
        tw.probe_quad,
    )
    urs = [float(s.ur[0]) for s in train]
    default = SensorSet(probes=tuple(tw.probes_default), use_y=True)
    res: dict[str, Any] = {
        "rom": best,
        "probe_operator": {"alpha": probe_op.alpha, "val_r2": probe_op.val_r2.tolist()},
    }

    # ---- 1. inflation tuning on a training run (never on truth runs)
    tune = next(s for s in train if abs(s.ur[0] - tw.tuning_run_ur) < 1e-9)
    tune_rows = []
    for lam in tw.inflation_grid:
        st = settings_from(cfg, urs, lam)
        cov, err = [], []
        for i in range(tw.tuning_seeds):
            o = run_twin(rom, probe_op, tune, x_tr, default, st, cfg.seed + 7919 * i + 17)
            m = spinup_mask(o, tune.period, tw.spinup_cycles)
            cov.append(coverages(o, m, default)["y"])
            e = float(np.mean(o.field_err[m]))
            err.append(e if np.isfinite(e) else float("inf"))  # a diverged run counts as infinite
        tune_rows.append(
            {
                "inflation": lam,
                "cov_y": float(np.nan_to_num(np.mean(cov), nan=0.0)),
                "field_err": float(np.mean(err)),
            }
        )
    ok = [r for r in tune_rows if tg.twin_cover_lo <= r["cov_y"] <= tg.twin_cover_hi]
    chosen = (
        min(ok, key=lambda r: r["field_err"])
        if ok
        else min(tune_rows, key=lambda r: abs(r["cov_y"] - tw.interval))
    )
    lam = chosen["inflation"]
    res["tuning"] = {"run": tune.label, "rows": tune_rows, "chosen": lam}
    log.info("E2 inflation %.3f from %s", lam, tune_rows)
    st = settings_from(cfg, urs, lam)

    # ---- 2. truth runs T1-T3 with the default sensors
    truths = {s.label: s for s in load_group(cfg, paths, "truth")}
    t_specs = {s.label: s for s in campaign_specs(cfg)["truth"]}
    W = cfg.rom.warmup_steps
    keep: dict[str, Any] = {}
    for name in ("T1", "T2", "T3"):
        s = truths[name]
        spec = t_specs[name]
        T_start = s.period
        rows, outs = [], []
        ol = open_loop(rom, s, W, float(s.ur[0]))
        for i in range(tw.seeds):
            o = run_twin(rom, probe_op, s, x_tr, default, st, cfg.seed + 104729 * i + 3)
            m = spinup_mask(o, T_start, tw.spinup_cycles)
            row: dict[str, Any] = {"seed": i, "coverage": coverages(o, m, default)}
            row["coverage_curve"] = coverage_curve(o, m, tw.coverage_levels, True)
            row["wall_per_step"] = o.wall_per_step
            if name == "T1":
                wm = window(o.ts, o.ts[0], T_start, *tw.t1_window)
                e_en, e_ol = window_mean(o.field_err, wm), window_mean(ol["field_err"], wm)
                row["field_err_enkf"] = e_en
                row["field_err_open"] = e_ol
                row["ratio"] = e_en / e_ol
                row["ur_err"] = abs(window_mean(o.ur_mean, wm) - s.ur[0]) / s.ur[0]
                k10 = int(np.argmin(np.abs(o.ts - (o.ts[0] + tw.t1_window[0] * T_start))))
                row["ur_contains"] = bool(o.ur_lo[k10] <= s.ur[0] <= o.ur_hi[k10])
                row["ur_width"] = float(o.ur_hi[k10] - o.ur_lo[k10])
            else:
                t_change = s.ts[0] + spec.schedule[0][0]
                ur_new = spec.schedule[-1][1]
                T_after = response_period(s)
                if name == "T2":
                    lag = reconvergence_lag(o.ts, o.ur_mean, ur_new, t_change, tw.reconverge_tol)
                    row["lag_cycles"] = lag / T_after if np.isfinite(lag) else float("inf")
                after = o.ts >= t_change
                row["ur_track_err"] = float(
                    np.mean(np.abs(o.ur_mean[after] - o.ur_true[after]) / o.ur_true[after])
                )
            row["field_err_after_spinup"] = float(np.mean(o.field_err[m]))
            rows.append(row)
            outs.append(o)
        res[name] = {"rows": rows, "period": T_start, "ur0": float(s.ur[0])}
        res[name]["open_loop_field_err_after_spinup"] = float(
            np.nanmean(ol["field_err"][spinup_mask(outs[0], T_start, tw.spinup_cycles)])
        )
        keep[name] = (outs[0], ol)
    # summaries
    t1 = res["T1"]["rows"]
    res["T1"]["summary"] = {
        "ratio_median": _med([r["ratio"] for r in t1]),
        "field_err_enkf_median": _med([r["field_err_enkf"] for r in t1]),
        "field_err_open": t1[0]["field_err_open"],
        "ur_err_median": _med([r["ur_err"] for r in t1]),
        "ur_contains_frac": float(np.mean([r["ur_contains"] for r in t1])),
        "ur_width_median": _med([r["ur_width"] for r in t1]),
    }
    for name in ("T1", "T2", "T3"):
        rows = res[name]["rows"]
        res[name]["coverage"] = {
            k: float(np.mean([r["coverage"][k] for r in rows])) for k in ("y", "probes", "ur")
        }
        res[name]["coverage_curve"] = {
            k: np.mean([r["coverage_curve"][k] for r in rows], axis=0).tolist()
            for k in ("y", "probes", "ur")
        }
    t2 = res["T2"]["rows"]
    res["T2"]["summary"] = {
        "lag_median_cycles": _med([r["lag_cycles"] for r in t2]),
        "lag_reconverged_frac": float(np.mean([np.isfinite(r["lag_cycles"]) for r in t2])),
        "ur_track_err_median": _med([r["ur_track_err"] for r in t2]),
    }
    res["T3"]["summary"] = {
        "ur_track_err_median": _med([r["ur_track_err"] for r in res["T3"]["rows"]])
    }

    # ---- 3. virtual sensing on T1: probes only, k sensors
    s1 = truths["T1"]
    vs = []
    for k in tw.k_sensors:
        sens = SensorSet(probes=tuple(tw.sensor_order[:k]), use_y=False)
        errs, errs_fl = [], []
        for i in range(tw.study_seeds):
            o = run_twin(rom, probe_op, s1, x_tr, sens, st, cfg.seed + 15485863 * (k + 1) + i)
            m = spinup_mask(o, s1.period, tw.t1_window[0])
            errs.append(float(np.mean(o.field_err[m])))
            errs_fl.append(float(np.mean(o.field_err_fluct[m])))
        vs.append(
            {
                "k": k,
                "probes": list(sens.probes),
                "field_err_median": _med(errs),
                "field_err_fluct_median": _med(errs_fl),
                "field_err": errs,
            }
        )
    res["virtual_sensing"] = vs

    # ---- 4. ensemble size on T1
    ens = []
    for N in tw.ensemble_study:
        stN = replace(st, ensemble=N)
        errs, ur_errs, covs = [], [], []
        for i in range(tw.study_seeds):
            o = run_twin(rom, probe_op, s1, x_tr, default, stN, cfg.seed + 32452843 * (N + 1) + i)
            m = spinup_mask(o, s1.period, tw.spinup_cycles)
            wm = window(o.ts, o.ts[0], s1.period, *tw.t1_window)
            errs.append(window_mean(o.field_err, wm))
            ur_errs.append(abs(window_mean(o.ur_mean, wm) - s1.ur[0]) / s1.ur[0])
            covs.append(coverages(o, m, default)["y"])
        ens.append(
            {
                "N": N,
                "field_err_median": _med(errs),
                "ur_err_median": _med(ur_errs),
                "cov_y_mean": float(np.mean(covs)),
                "wall_per_step": o.wall_per_step,
            }
        )
    res["ensemble_size"] = ens

    # ---- 5. speed
    res["speed"] = {
        "dt_snapshot": float(s1.dt),
        "twin_wall_per_step": _med([r["wall_per_step"] for r in t1]),
    }

    # ---- gates
    t1s, t2s = res["T1"]["summary"], res["T2"]["summary"]
    cov_y = res["T1"]["coverage"]["y"]
    res["gates"] = {
        "T1_ratio_10": {
            "value": t1s["ratio_median"],
            "target": tg.twin_ratio_10,
            "pass": t1s["ratio_median"] <= tg.twin_ratio_10,
        },
        "T1_ur_err_10": {
            "value": t1s["ur_err_median"],
            "target": tg.twin_ur_err_10,
            "pass": t1s["ur_err_median"] <= tg.twin_ur_err_10,
        },
        "T1_ur_contains": {
            "value": t1s["ur_contains_frac"],
            "target": tg.twin_ur_cover,
            "pass": t1s["ur_contains_frac"] >= tg.twin_ur_cover,
        },
        "T2_lag_cycles": {
            "value": t2s["lag_median_cycles"],
            "target": tg.twin_step_cycles,
            "pass": bool(t2s["lag_median_cycles"] <= tg.twin_step_cycles),
        },
        "coverage_y": {
            "value": cov_y,
            "target": [tg.twin_cover_lo, tg.twin_cover_hi],
            "pass": tg.twin_cover_lo <= cov_y <= tg.twin_cover_hi,
        },
    }
    write_json(paths.results / "e2_twin.json", res)
    # ---- figure data: seed 0 of T1-T3
    arrs = {}
    for name, (o, ol) in keep.items():
        for f in (
            "ts",
            "ur_true",
            "ur_mean",
            "ur_lo",
            "ur_hi",
            "y_true",
            "y_mean",
            "y_lo",
            "y_hi",
            "obs",
            "pred_lo",
            "pred_hi",
            "probes_true",
            "field_err",
            "field_err_forecast",
        ):
            arrs[f"{name}_{f}"] = getattr(o, f)
        arrs[f"{name}_open_y"] = ol["y"]
        arrs[f"{name}_open_field_err"] = ol["field_err"]
    np.savez_compressed(paths.results / "e2_series.npz", **arrs)
    log.info("E2 gates %s", res["gates"])
    return res
