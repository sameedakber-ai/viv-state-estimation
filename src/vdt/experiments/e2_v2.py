"""E2 v2: two twins with the fixed filter, on the synthetic truth runs.

- ``lstm``: POD-LSTM (v1 weights) in the v1 EnKF, with N = 100, RTPS and a
  tuned random walk on Ur.
- ``pa``: phase-amplitude ROM in an EnKF on (phase, Ur, amplitude factor),
  with angle-aware phase updates, RTPS and a tuned random walk on Ur.

The Ur random-walk step and the RTPS factor of each twin are tuned on a
stitched training scenario (training run at Ur = 3.0 followed by the training
run at Ur = 5.4) and never on a truth run. Selection rule: lowest mean
relative Ur error after the stitch among the settings whose y coverage (90 %
nominal) lies in [75 %, 97 %]; if none does, the lowest sum of that error and
the distance of the coverage from 90 %. Truth runs are evaluated once.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import numpy as np

from vdt.config import Config
from vdt.experiments.common import Paths, campaign_specs, write_json
from vdt.experiments.e1_rom import fit_or_load, load_group, train_val
from vdt.experiments.e2_twin import (
    _med,
    coverage_curve,
    coverages,
    response_period,
    settings_from,
    spinup_mask,
)
from vdt.rom.data import Series
from vdt.rom.phase_amp import PhaseAmpROM
from vdt.twin.metrics import reconvergence_lag, window, window_mean
from vdt.twin.pa_twin import PASettings, pa_open_loop, run_pa_twin, stitch
from vdt.twin.scenarios import open_loop, run_twin
from vdt.twin.sensors import ProbeOperator, SensorSet

log = logging.getLogger(__name__)
KINDS = ("lstm", "pa")


class Twins:
    """Both twins with a common call: run(kind, truth, sensors, N, seed, q, rtps)."""

    def __init__(self, cfg: Config, paths: Paths, tag: str, train: list[Series]) -> None:
        self.cfg = cfg
        models = fit_or_load(cfg, paths, train, with_cae=False)
        self.lstm = models["roms"]["pod_lstm"]
        tr, va = train_val(cfg, train)
        self.x_tr = [self.lstm.to_x(s.field, s.y) for s in tr]
        x_va = [self.lstm.to_x(s.field, s.y) for s in va]
        tw = cfg.twin
        self.probe_op = ProbeOperator.fit(
            np.vstack(self.x_tr),
            np.vstack([s.probes for s in tr]),
            np.vstack(x_va),
            np.vstack([s.probes for s in va]),
            tw.probe_alphas,
            tw.probe_quad,
        )
        self.urs = [float(s.ur[0]) for s in train]
        with np.load(paths.models / f"phase_amp_{tag}.npz") as z:
            self.pa = PhaseAmpROM.from_npz(z)

    def lstm_settings(self, N: int, q: float, a: float):
        st = settings_from(self.cfg, self.urs, a, N)
        return replace(st, ur_jitter=q, inflation_method="rtps")

    def pa_settings(self, N: int, q: float, a: float) -> PASettings:
        tw, v2 = self.cfg.twin, self.cfg.twin_v2
        return PASettings(
            ensemble=N,
            rtps=a,
            ur_noise=q,
            ur_prior_mean=tw.ur_prior_mean,
            ur_prior_std=tw.ur_prior_std,
            ur_bounds=(min(self.urs), max(self.urs)),
            phase_floor=v2.phase_floor,
            alpha_rho=v2.alpha_rho,
            alpha_noise=v2.alpha_noise,
            sigma_y=tw.sigma_y,
            sigma_p_frac=tw.sigma_p_frac,
            interval=tw.interval,
            levels=tuple(tw.coverage_levels),
        )

    def run(
        self, kind: str, truth: Series, sensors: SensorSet, N: int, seed: int, q: float, a: float
    ):
        if kind == "lstm":
            return run_twin(
                self.lstm,
                self.probe_op,
                truth,
                self.x_tr,
                sensors,
                self.lstm_settings(N, q, a),
                seed,
            )
        return run_pa_twin(self.pa, truth, sensors, self.pa_settings(N, q, a), seed)

    def open_loop(self, kind: str, truth: Series, warm: int, ur: float):
        if kind == "lstm":
            return open_loop(self.lstm, truth, warm, ur)
        return pa_open_loop(self.pa, truth, warm, ur)


def tune(cfg: Config, twins: Twins, train: list[Series]) -> dict[str, Any]:
    v2, tg = cfg.twin_v2, cfg.targets
    by_ur = {float(s.ur[0]): s for s in train}
    a, b = (by_ur[u] for u in v2.tuning_runs)
    sc = stitch(a, b)
    n1 = len(a)
    default = SensorSet(probes=tuple(cfg.twin.probes_default), use_y=True)
    out = {}
    for kind in KINDS:
        rows = []
        for q in v2.ur_noise_grid:
            for al in v2.rtps_grid:
                errs, covs = [], []
                for i in range(v2.tuning_seeds):
                    o = twins.run(kind, sc, default, v2.ensemble, cfg.seed + 7919 * i + 29, q, al)
                    m = spinup_mask(o, a.period, cfg.twin.spinup_cycles)
                    covs.append(coverages(o, m, default)["y"])
                    after = np.arange(len(o.ts)) >= n1
                    errs.append(
                        float(
                            np.mean(np.abs(o.ur_mean[after] - o.ur_true[after]) / o.ur_true[after])
                        )
                    )
                rows.append(
                    {
                        "ur_noise": q,
                        "rtps": al,
                        "cov_y": float(np.mean(covs)),
                        "ur_err_after": float(np.mean(errs)),
                    }
                )
        ok = [r for r in rows if tg.twin_cover_lo <= r["cov_y"] <= tg.twin_cover_hi]
        best = (
            min(ok, key=lambda r: r["ur_err_after"])
            if ok
            else min(rows, key=lambda r: r["ur_err_after"] + abs(r["cov_y"] - cfg.twin.interval))
        )
        out[kind] = {"rows": rows, "chosen": best, "scenario": sc.label}
        log.info("E2 v2 tuning %s: %s", kind, best)
    return out


def run(
    cfg: Config, paths: Paths, tag: str = "v2_8ur", train: list[Series] | None = None
) -> dict[str, Any]:
    tw, v2, tg = cfg.twin, cfg.twin_v2, cfg.targets
    train = train if train is not None else load_group(cfg, paths, "train")
    twins = Twins(cfg, paths, tag, train)
    res: dict[str, Any] = {"tag": tag, "tuning": tune(cfg, twins, train)}
    default = SensorSet(probes=tuple(tw.probes_default), use_y=True)
    truths = {s.label: s for s in load_group(cfg, paths, "truth")}
    t_specs = {s.label: s for s in campaign_specs(cfg)["truth"]}
    W, N = cfg.rom.warmup_steps, v2.ensemble
    series_out: dict[str, np.ndarray] = {}
    for kind in KINDS:
        q, al = (res["tuning"][kind]["chosen"][k] for k in ("ur_noise", "rtps"))
        rk: dict[str, Any] = {}
        for name in ("T1", "T2", "T3"):
            s, spec = truths[name], t_specs[name]
            T = s.period
            ol = twins.open_loop(kind, s, W, float(s.ur[0]))
            rows = []
            for i in range(tw.seeds):
                o = twins.run(kind, s, default, N, cfg.seed + 104729 * i + 3, q, al)
                m = spinup_mask(o, T, tw.spinup_cycles)
                row: dict[str, Any] = {
                    "coverage": coverages(o, m, default),
                    "coverage_curve": coverage_curve(o, m, tw.coverage_levels, True),
                    "wall_per_step": o.wall_per_step,
                    "field_err_after_spinup": float(np.mean(o.field_err[m])),
                }
                if name == "T1":
                    wm = window(o.ts, o.ts[0], T, *tw.t1_window)
                    e_en, e_ol = window_mean(o.field_err, wm), window_mean(ol["field_err"], wm)
                    k10 = int(np.argmin(np.abs(o.ts - (o.ts[0] + tw.t1_window[0] * T))))
                    row |= {
                        "field_err_enkf": e_en,
                        "field_err_open": e_ol,
                        "ratio": e_en / e_ol,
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
                        lag = reconvergence_lag(
                            o.ts, o.ur_mean, ur_new, t_change, tw.reconverge_tol
                        )
                        row["lag_cycles"] = (
                            lag / response_period(s) if np.isfinite(lag) else float("inf")
                        )
                rows.append(row)
                if i == 0:
                    for f in (
                        "ts",
                        "ur_true",
                        "ur_mean",
                        "ur_lo",
                        "ur_hi",
                        "y_true",
                        "y_mean",
                        "obs",
                        "pred_lo",
                        "pred_hi",
                        "probes_true",
                        "field_err",
                    ):
                        series_out[f"{kind}_{name}_{f}"] = getattr(o, f)
                    series_out[f"{kind}_{name}_open_y"] = ol["y"]
                    series_out[f"{kind}_{name}_open_field_err"] = ol["field_err"]
            d: dict[str, Any] = {"rows": rows, "period": T, "ur0": float(s.ur[0])}
            d["coverage"] = {
                k: float(np.mean([r["coverage"][k] for r in rows])) for k in ("y", "probes", "ur")
            }
            d["coverage_curve"] = {
                k: np.mean([r["coverage_curve"][k] for r in rows], axis=0).tolist()
                for k in ("y", "probes", "ur")
            }
            d["field_err_twin"] = _med([r["field_err_after_spinup"] for r in rows])
            d["field_err_open"] = float(
                np.nanmean(ol["field_err"][spinup_mask(o, T, tw.spinup_cycles)])
            )
            if name == "T1":
                d["summary"] = {
                    "ratio_median": _med([r["ratio"] for r in rows]),
                    "field_err_enkf_median": _med([r["field_err_enkf"] for r in rows]),
                    "field_err_open": rows[0]["field_err_open"],
                    "ur_err_median": _med([r["ur_err"] for r in rows]),
                    "ur_contains_frac": float(np.mean([r["ur_contains"] for r in rows])),
                }
            else:
                d["summary"] = {"ur_track_err_median": _med([r["ur_track_err"] for r in rows])}
                if name == "T2":
                    d["summary"]["lag_median_cycles"] = _med([r["lag_cycles"] for r in rows])
                    d["summary"]["lag_reconverged_frac"] = float(
                        np.mean([np.isfinite(r["lag_cycles"]) for r in rows])
                    )
            rk[name] = d
        s1 = truths["T1"]
        vs = []
        for k in tw.k_sensors:
            sens = SensorSet(probes=tuple(tw.sensor_order[:k]), use_y=False)
            errs = []
            for i in range(tw.study_seeds):
                o = twins.run(kind, s1, sens, N, cfg.seed + 15485863 * (k + 1) + i, q, al)
                errs.append(float(np.mean(o.field_err[spinup_mask(o, s1.period, tw.t1_window[0])])))
            vs.append({"k": k, "field_err_median": _med(errs)})
        rk["virtual_sensing"] = vs
        ens = []
        for Nn in v2.ensemble_study:
            errs, ur_errs, covs, walls = [], [], [], []
            for i in range(tw.study_seeds):
                o = twins.run(kind, s1, default, Nn, cfg.seed + 32452843 * (Nn + 1) + i, q, al)
                wm = window(o.ts, o.ts[0], s1.period, *tw.t1_window)
                errs.append(window_mean(o.field_err, wm))
                ur_errs.append(abs(window_mean(o.ur_mean, wm) - s1.ur[0]) / s1.ur[0])
                covs.append(coverages(o, spinup_mask(o, s1.period, tw.spinup_cycles), default)["y"])
                walls.append(o.wall_per_step)
            ens.append(
                {
                    "N": Nn,
                    "field_err_median": _med(errs),
                    "ur_err_median": _med(ur_errs),
                    "cov_y_mean": float(np.mean(covs)),
                    "wall_per_step": _med(walls),
                }
            )
        rk["ensemble_size"] = ens
        rk["speed"] = {
            "dt_snapshot": float(s1.dt),
            "twin_wall_per_step": _med([r["wall_per_step"] for r in rk["T1"]["rows"]]),
        }
        t1, t2 = rk["T1"]["summary"], rk["T2"]["summary"]
        cov_y = rk["T1"]["coverage"]["y"]
        rk["gates"] = {
            "T1_ratio_10": {
                "value": t1["ratio_median"],
                "target": tg.twin_ratio_10,
                "pass": t1["ratio_median"] <= tg.twin_ratio_10,
            },
            "T1_ur_err_10": {
                "value": t1["ur_err_median"],
                "target": tg.twin_ur_err_10,
                "pass": t1["ur_err_median"] <= tg.twin_ur_err_10,
            },
            "T1_ur_contains": {
                "value": t1["ur_contains_frac"],
                "target": tg.twin_ur_cover,
                "pass": t1["ur_contains_frac"] >= tg.twin_ur_cover,
            },
            "T2_lag_cycles": {
                "value": t2["lag_median_cycles"],
                "target": tg.twin_step_cycles,
                "pass": bool(t2["lag_median_cycles"] <= tg.twin_step_cycles),
            },
            "coverage_y": {
                "value": cov_y,
                "target": [tg.twin_cover_lo, tg.twin_cover_hi],
                "pass": tg.twin_cover_lo <= cov_y <= tg.twin_cover_hi,
            },
        }
        res[kind] = rk
        log.info("E2 v2 %s gates %s", kind, rk["gates"])
        write_json(paths.results / "v2" / f"e2_{tag}.json", res)
    np.savez_compressed(paths.results / "v2" / f"e2_{tag}_series.npz", **series_out)
    return res
