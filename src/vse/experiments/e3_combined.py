"""E3: combined twin (latent SDE in time + PBDW in space) against the v2 twin.

Four cells on T1 to T3 (20 seeds, v2 sensors y + probes 2, 3 for the filters):

| background filter | PBDW update with m field sensors |
|---|---|
| v2 phase-amplitude EnKF | none / greedy m = 8 |
| hybrid latent-SDE EnKF  | none / greedy m = 8 |

The field sensors (Gaussian-smoothed vorticity, E1 greedy set and (n, xi) for
m = 8) are extra sensors that v2 did not have; the cells without them compare
the filters on identical sensors, and the v2 + PBDW cell gives v2 the same
field sensors. Field-sensor noise: 5 % of each sensor's fluctuation RMS,
seeded like v2 readings with a separate offset. Metrics: the v2 metrics
(``vse.twin.scenarios``), field error after the spin-up recomputed for the
corrected field, field-error bands from PBDW applied to member fields, and
wall time per step against the snapshot interval (real-time factor, with
D/U = 1 s as in v2).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from vdt.experiments.e2_twin import spinup_mask
from vdt.twin.sensors import SensorSet, noise_std, observe
from vse.baselines import v2_enkf as B
from vse.experiments import e2_latent_sde as E2
from vse.experiments.common import Context, log, read_json, write_json
from vse.experiments.e0_validate import v2_rom
from vse.experiments.e1_pbdw import Setup
from vse.sde import viv
from vse.sde.filtering import run_filter
from vse.twin.combined import capture_v2_fields, correct
from vse.twin.scenarios import evaluate_scenarios

FIELD_SEED_OFFSET = 2_000_003


def field_readings(est, U: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Noisy field-sensor readings (m, s) of the truth run U (N, s) (v2 noise definition)."""
    clean = np.asarray(est.L @ U).T
    sens = SensorSet(probes=tuple(range(clean.shape[1])), use_y=False)
    sd = noise_std(clean, sens, 0.0, frac)
    return observe(np.zeros(len(clean)), clean, sens, sd, seed + FIELD_SEED_OFFSET).T


def rel(S, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return S.norm(a - b) / S.norm(b)


def run(ctx: Context) -> dict[str, Any]:
    t_all = time.time()
    c = ctx.cfg
    S = ctx.space
    e1 = read_json(ctx.results / "e1.json")
    e2 = read_json(ctx.results / "e2.json")
    ch = e1["tuning"]["greedy"][str(c.twin.m_field)]["chosen"]
    st = Setup(ctx) if "e1_setup" not in ctx.cache else ctx.cache["e1_setup"]
    centres = np.asarray(e1["greedy_points"][str(ch["n"])])[: c.twin.m_field]
    est = st.estimator(centres, ch["n"], ch["xi"])
    rom, train = v2_rom(ctx, "v2_12ur")
    urs = [float(s.ur[0]) for s in train]
    base = read_json(ctx.results / "v2_baseline_v2_12ur.json")
    q2, a2 = base["tuning"]["chosen"]["ur_noise"], base["tuning"]["chosen"]["rtps"]
    data = [E2.run_arrays(ctx, rom, lab, c.sde.n_pod_obs) for lab in ctx.groups.train]
    model, _, _ = E2.get_model(ctx, rom, data, "hybrid", e2["penalty_selection"]["chosen"])
    for p in model.parameters():
        p.requires_grad_(False)
    lm = E2.latent_filter_model(ctx, model)
    fq, fa = (e2["hybrid"]["filter"]["tuning"]["chosen"][k] for k in ("ur_noise", "rtps"))
    R = model.decoder.R.detach().numpy()
    scen = ("T1", "T2", "T3")
    names = tuple(dict.fromkeys([*scen, *ctx.groups.interp]))  # T1 is the unseen Ur 5.55
    truths = {n: ctx.series(n) for n in names}
    tw = ctx.v2.twin
    cells: dict[str, Any] = {}
    series: dict[str, np.ndarray] = {}
    pbdw_time = []

    def post(name: str, o, fields: np.ndarray, truth, seed: int, members=None) -> dict[str, Any]:
        """Field errors with and without the PBDW correction for one twin output."""
        U = S.to_vec(truth.field).T
        Bg = S.to_vec(fields).T
        Y = field_readings(est, U, c.pbdw.noise_frac, seed)
        t0 = time.perf_counter()
        Ucorr = correct(est, Bg, Y)
        pbdw_time.append((time.perf_counter() - t0) / U.shape[1])
        m = spinup_mask(o, truth.period, tw.spinup_cycles)
        e_bg, e_c = rel(S, Bg, U), rel(S, Ucorr, U)
        out = {
            "bg": float(np.mean(e_bg[m])),
            "pbdw": float(np.mean(e_c[m])),
            "e_bg": e_bg,
            "e_c": e_c,
        }
        if members is not None:
            # field-error band: PBDW applied to member fields every 10th step after the spin-up
            ks = np.nonzero(m)[0][::10]
            lo, hi, _cov = [], [], []
            for k in ks:
                Zk, urk = members[k]
                sel = np.random.default_rng(seed + k).choice(
                    len(Zk), c.twin.field_samples, replace=False
                )
                Fm = S.to_vec(
                    viv.fields_from_latent(rom, R, Zk[sel].astype(float), urk[sel].astype(float))
                ).T
                Cm = correct(est, Fm, np.repeat(Y[:, k : k + 1], len(sel), axis=1))
                em = rel(S, Cm, np.repeat(U[:, k : k + 1], len(sel), axis=1))
                lo.append(np.quantile(em, 0.05)), hi.append(np.quantile(em, 0.95))
            out["band_k"], out["band_lo"], out["band_hi"] = ks, np.array(lo), np.array(hi)
        return out

    workers = int(c.compute.threads)

    def posts_of(ev: dict[str, Any]) -> dict[str, list]:
        """Per-seed field summaries (computed in the workers), removed from the rows."""
        return {n: [r.pop("post") for r in ev[n]["rows"]] for n in names}

    # ---- v2 twin with captured fields
    def run_v2(s, sens, seed):
        store: list[np.ndarray] = []
        with capture_v2_fields(store):
            o = B.run_twin(ctx.v2, rom, urs, s, sens, seed, q2, a2)
        o.extra["post"] = post("v2", o, np.stack(store), s, seed)
        return o

    ev_v2 = evaluate_scenarios(ctx.v2, truths, run_v2, names=names, workers=workers)
    ev_v2.pop("_outputs")
    v2_post = posts_of(ev_v2)
    # ---- hybrid latent-SDE twin, members kept for the bands (seed 0 only)
    hook = E2.field_hook_for(rom, R)

    def run_hy(s, sens, seed):
        keep = seed == ctx.v2.seed + 3
        o = run_filter(
            lm,
            s,
            sens,
            E2.filter_settings(ctx, urs, fq, fa),
            seed,
            field_hook=None,
            mask=None,
            keep_members=True,
        )
        mem = o.extra["members"]
        t0 = time.perf_counter()
        fields = np.stack(
            [hook(Zk.astype(float), urk.astype(float), k)[0] for k, (Zk, urk) in enumerate(mem)]
        )
        o.extra["field_seconds"] = (time.perf_counter() - t0) / len(mem)
        p = post("hybrid", o, fields, s, seed, members=mem if keep else None)
        p["wall"] = o.wall_per_step + o.extra["field_seconds"]
        p["pbdw_step"] = pbdw_time[-1]
        o.extra["members"] = None
        o.extra["post"] = p
        return o

    ev_hy = evaluate_scenarios(ctx.v2, truths, run_hy, names=names, workers=workers)
    outs = ev_hy.pop("_outputs")
    hy_post = posts_of(ev_hy)
    t_pbdw = float(np.median([p["pbdw_step"] for n in names for p in hy_post[n]]))
    dt = float(truths["T1"].dt)
    for name in truths:
        for cell, posts, ev in (("v2", v2_post, ev_v2), ("hybrid", hy_post, ev_hy)):
            P = posts[name]
            cells.setdefault(cell, {})[name] = {
                "field_err_bg": float(np.median([p["bg"] for p in P])),
                "field_err_pbdw": float(np.median([p["pbdw"] for p in P])),
                "cov": ev[name]["coverage"],
                "y_rmse": ev[name]["y_rmse_median"],
                "ur": {
                    k: ev[name][k]
                    for k in (
                        "ur_err_median",
                        "ur_contains_frac",
                        "ur_track_err_median",
                        "lag_median_cycles",
                    )
                    if k in ev[name]
                },
            }
            series[f"{cell}_{name}_e_bg"] = P[0]["e_bg"]
            series[f"{cell}_{name}_e_pbdw"] = P[0]["e_c"]
        p0 = hy_post[name][0]
        if "band_k" in p0:
            series[f"hybrid_{name}_band_k"] = p0["band_k"]
            series[f"hybrid_{name}_band_lo"] = p0["band_lo"]
            series[f"hybrid_{name}_band_hi"] = p0["band_hi"]
        o = outs[name][0]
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
        ):
            series[f"hybrid_{name}_{f}"] = getattr(o, f)
    wall_v2 = float(np.median([r["wall_per_step"] for n in truths for r in ev_v2[n]["rows"]]))
    wall_hy = float(np.median([p["wall"] for n in truths for p in hy_post[n]]))
    res: dict[str, Any] = {
        "pbdw": {"n": ch["n"], "m": c.twin.m_field, "xi": ch["xi"]},
        "cells": cells,
        "timing": {
            "dt_snapshot": dt,
            "v2_step": wall_v2,
            "hybrid_step": wall_hy,
            "pbdw_step": t_pbdw,
            "combined_step": wall_hy + t_pbdw,
            "rtf_combined": dt / (wall_hy + t_pbdw),
            "rtf_v2": dt / wall_v2,
        },
        "v2_8ur_field_err": {
            n: read_json(ctx.results / "v2_baseline_v2_8ur.json")["truth"][n]["field_err_twin"]
            for n in scen
        },
        "v2_12ur_field_err": {n: base["truth"][n]["field_err_twin"] for n in scen},
        "v2_field_err_recomputed_here": {n: cells["v2"][n]["field_err_bg"] for n in truths},
    }
    tg = c.targets
    g = {}
    for n in ("T2", "T3"):
        ref = min(res["v2_8ur_field_err"][n], res["v2_12ur_field_err"][n])
        v = cells["hybrid"][n]["field_err_pbdw"]
        g[f"{n}_field_err"] = {"value": v, "v2_best": ref, "pass": bool(v < ref)}
    g["rtf"] = {
        "value": res["timing"]["rtf_combined"],
        "target": tg.e3_rtf_min,
        "pass": bool(res["timing"]["rtf_combined"] >= tg.e3_rtf_min),
    }
    res["gates"] = g
    res["seconds"] = time.time() - t_all
    np.savez_compressed(ctx.results / "e3_series.npz", **series)
    write_json(ctx.results / "e3.json", res)
    log.info("E3 gates %s", g)
    return res


__all__ = ["run", "torch"]
