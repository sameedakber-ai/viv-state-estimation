"""E1: PBDW field reconstruction of the VIV wake (vorticity, body frame).

Space: L2 on the masked 161 x 81 grid. Background: affine POD of the training
split of the 12 training runs (every ``snapshot_stride``-th snapshot), n in
``n_list``. Sensors: Gaussian-smoothed vorticity point evaluations. Placements:
(a) the v2 wake-probe locations (the first m of the v2 sensor order, m <= 8),
(b) uniform random over the candidate points (20 seeds), (c) greedy
(worst-case OMP) for each n. Noise: 5 % of each sensor's fluctuation RMS in
the run evaluated (v2 definition), seeds as v2.

Selection on training data only: for each placement and m, (n, xi) minimise
the median relative error on the validation split of the training runs (noisy
readings, training seeds). Epsilon of the a posteriori estimate: the largest
background error over the validation snapshots.

Evaluation (once, frozen configuration): the four interpolation runs (4.6,
5.55 = T1, 6.25, 7.8) and T1 to T3 (synthetic truth).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from vdt.twin.sensors import SensorSet, noise_std, observe
from vse.baselines.v2_enkf import truth_seed
from vse.experiments.common import Context, log, write_json
from vse.pbdw import background, estimators, greedy, riesz, sensors, stability
from vse.pbdw.solve import PBDW

VAL_SEED_OFFSET = 777_000  # validation noise seeds, disjoint from the v2 truth seeds


def wake_probe_xy(ctx: Context) -> np.ndarray:
    """v2 wake-probe coordinates in the v2 sensor order. (8, 2)."""
    wp = np.asarray(ctx.v2.sampling.wake_probes, float)
    return wp[list(ctx.v2.twin.sensor_order)]


def noisy(clean: np.ndarray, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Readings (m, s) with v2 noise: std = frac x RMS fluctuation of each sensor; v2 seeding."""
    p = clean.T  # (s, m) as v2 probes
    sens = SensorSet(probes=tuple(range(p.shape[1])), use_y=False)
    sd = noise_std(p, sens, 0.0, frac)
    obs = observe(np.zeros(len(p)), p, sens, sd, seed + 1_000_003)
    return obs.T, sd


class Setup:
    """Background, candidate dictionary and placements shared by the E1 evaluations."""

    def __init__(self, ctx: Context):
        c = ctx.cfg.pbdw
        self.ctx, self.c = ctx, c
        S = ctx.space
        tr, va = ctx.train_val()
        U = np.concatenate([S.to_vec(s.field[:: c.snapshot_stride]) for s in tr]).T
        t0 = time.time()
        self.bg = background.pod(S, U, max(c.n_list))
        self.pod_seconds = time.time() - t0
        self.U_val = np.concatenate([S.to_vec(s.field[:: c.val_stride]) for s in va]).T
        self.val_runs = [(float(s.ur[0]), S.to_vec(s.field[:: c.val_stride]).T) for s in va]
        self.cand = sensors.candidate_points(S, margin=c.candidate_margin)
        self.eps = {n: float(self.bg.projection_error(S, self.U_val, n).max()) for n in c.n_list}
        self.greedy: dict[int, np.ndarray] = {}
        self.greedy_beta: dict[int, list[float]] = {}
        for n in c.n_list:
            idx, b = greedy.select(S, self.bg.basis(n), self.cand, max(c.m_list), c.sensor_sigma)
            self.greedy[n], self.greedy_beta[n] = idx, b
            log.info("greedy n=%d: beta(m) %s", n, np.round(b, 3).tolist())
        self.probes = wake_probe_xy(ctx)
        self.train_tr = tr

    def placements(self, m: int, n: int) -> dict[str, list[np.ndarray]]:
        """Sensor centres (m, 2) of each placement for a given (m, n)."""
        c = self.c
        out: dict[str, list[np.ndarray]] = {"greedy": [self.cand[self.greedy[n][:m]]]}
        out["random"] = [
            self.cand[
                np.random.default_rng(self.ctx.cfg.seed + 101 * s).choice(
                    len(self.cand), m, replace=False
                )
            ]
            for s in range(c.random_seeds)
        ]
        if m <= len(self.probes):
            out["probes"] = [self.probes[:m]]
        return out

    def estimator(self, centres: np.ndarray, n: int, xi: float) -> PBDW:
        S = self.ctx.space
        L = sensors.functionals(S, centres, self.c.sensor_sigma, self.c.sensor_cutoff)
        Q = riesz.representers(S, L)
        return PBDW.assemble(self.bg.ubar, self.bg.basis(n), Q, L, xi)


def rel_err(S, est: np.ndarray, U: np.ndarray) -> np.ndarray:
    return S.norm(est - U) / S.norm(U)


def validation_error(st: Setup, centres: np.ndarray, n: int, xi: float) -> float:
    """Median relative error on the training validation split, noisy readings (training seeds)."""
    S = st.ctx.space
    est = st.estimator(centres, n, xi)
    errs = []
    for j, (_, Uv) in enumerate(st.val_runs):
        U = Uv.T
        y, _ = noisy(np.asarray(est.L @ U), st.c.noise_frac, VAL_SEED_OFFSET + j)
        errs.append(rel_err(S, est.estimate(y), U))
    return float(np.median(np.concatenate(errs)))


def tune(st: Setup, centres: np.ndarray, m: int) -> dict[str, Any]:
    """(n, xi) with the lowest validation error among n <= m."""
    best = None
    rows = []
    for n in st.c.n_list:
        if n > m:
            continue
        for xi in st.c.xi_grid:
            e = validation_error(st, centres, n, xi)
            rows.append({"n": n, "xi": xi, "val_err": e})
            if best is None or e < best["val_err"]:
                best = rows[-1]
    return {"chosen": best, "rows": rows}


def evaluate_case(st: Setup, est: PBDW, n: int, U: np.ndarray, seeds: list[int]) -> dict[str, Any]:
    """Errors (noise-free and noisy over seeds) and a posteriori effectivity on one run U (N, s)."""
    S = st.ctx.space
    clean = np.asarray(est.L @ U)
    e_clean = rel_err(S, est.estimate(clean), U)
    b = stability.beta(est.A, est.B)
    # effectivity of the noise-free bound needs the interpolatory estimator
    est0 = est if est.xi == 0 else PBDW.assemble(est.ubar, est.Z, est.Q, est.L, 0.0)
    err0 = S.norm(est0.estimate(clean) - U)
    delta = estimators.a_posteriori(b, st.eps[n], est0.update_norm(clean))
    eff = estimators.effectivity(delta, err0)
    noisy_med = []
    for sd in seeds:
        y, _ = noisy(clean, st.c.noise_frac, sd)
        noisy_med.append(float(np.median(rel_err(S, est.estimate(y), U))))
    dist = st.bg.projection_error(S, U, n)
    return {
        "beta": b,
        "err_clean_median": float(np.median(e_clean)),
        "err_noisy_median": float(np.median(noisy_med)),
        "err_noisy_by_seed": noisy_med,
        "effectivity_median": float(np.median(eff)),
        "effectivity_min": float(np.min(eff)),
        "bound_holds_frac": float(np.mean(eff >= 1.0)),
        "background_err_median": float(np.median(dist / S.norm(U))),
        "eps_exceeded_frac": float(np.mean(dist > st.eps[n])),
    }


def run(ctx: Context) -> dict[str, Any]:
    c = ctx.cfg.pbdw
    S = ctx.space
    t0 = time.time()
    st = Setup(ctx)
    res: dict[str, Any] = {
        "N": S.n,
        "n_candidates": len(st.cand),
        "pod_seconds": st.pod_seconds,
        "eps": st.eps,
        "greedy_beta": st.greedy_beta,
        "greedy_points": {n: st.cand[idx].tolist() for n, idx in st.greedy.items()},
        "pod_energy": (np.cumsum(st.bg.sv**2) / np.sum(st.bg.sv**2))[: max(c.n_list)].tolist(),
    }
    # ---- beta against (n, m) for every placement (no data involved)
    beta_rows = []
    for n in c.n_list:
        for m in c.m_list:
            if m < n:
                continue
            for name, sets in st.placements(m, n).items():
                bs = [stability.beta(e.A, e.B) for e in (st.estimator(x, n, 0.0) for x in sets)]
                beta_rows.append(
                    {
                        "n": n,
                        "m": m,
                        "placement": name,
                        "beta_median": float(np.median(bs)),
                        "beta_all": bs,
                    }
                )
    res["beta"] = beta_rows
    # ---- tuning on training validation data, per placement and m
    tuned: dict[str, dict[int, Any]] = {}
    for m in c.m_list:
        n_any = min(n for n in c.n_list if n <= m)
        for name, sets in st.placements(m, n_any).items():
            if name == "random":
                sets = sets[:1]  # one representative random set for tuning (cost)
            if name == "greedy":
                # greedy sets depend on n: tune over n with the matching greedy set
                best = None
                rows = []
                for n in c.n_list:
                    if n > m:
                        continue
                    t = tune_fixed_n(st, st.cand[st.greedy[n][:m]], n)
                    rows += t["rows"]
                    if best is None or t["chosen"]["val_err"] < best["val_err"]:
                        best = t["chosen"]
                tuned.setdefault(name, {})[m] = {"chosen": best, "rows": rows}
            else:
                tuned.setdefault(name, {})[m] = tune(st, sets[0], m)
            log.info("E1 tuning %s m=%d: %s", name, m, tuned[name][m]["chosen"])
    res["tuning"] = tuned
    # ---- evaluation on the interpolation runs and T1 to T3 (synthetic truth)
    labels = list(dict.fromkeys([*ctx.groups.interp, *ctx.groups.truth]))
    seeds = [truth_seed(ctx.v2, i) for i in range(c.noise_seeds)]
    evals = []
    for lab in labels:
        s = ctx.series(lab)
        U = S.to_vec(s.field[:: c.eval_stride]).T
        for m in c.m_list:
            for name in tuned:
                if m not in tuned[name]:
                    continue
                ch = tuned[name][m]["chosen"]
                n, xi = ch["n"], ch["xi"]
                sets = st.placements(m, n)[name]
                # random sets: 20 placements, 5 noise seeds each, every 3rd snapshot (cost)
                Uc = U[:, ::3] if name == "random" else U
                sd_ = seeds[:5] if name == "random" else seeds
                rows = [evaluate_case(st, st.estimator(x, n, xi), n, Uc, sd_) for x in sets]
                evals.append(
                    {
                        "label": lab,
                        "ur": float(s.ur[0]),
                        "m": m,
                        "placement": name,
                        "n": n,
                        "xi": xi,
                        "err_noisy_median": float(np.median([r["err_noisy_median"] for r in rows])),
                        "err_clean_median": float(np.median([r["err_clean_median"] for r in rows])),
                        "beta_median": float(np.median([r["beta"] for r in rows])),
                        "effectivity_median": float(
                            np.median([r["effectivity_median"] for r in rows])
                        ),
                        "effectivity_min": float(np.min([r["effectivity_min"] for r in rows])),
                        "bound_holds_frac": float(np.median([r["bound_holds_frac"] for r in rows])),
                        "eps_exceeded_frac": float(
                            np.median([r["eps_exceeded_frac"] for r in rows])
                        ),
                        "background_err_median": rows[0]["background_err_median"],
                    }
                )
        log.info("E1 evaluated %s", lab)
    res["eval"] = evals
    # ---- parametric (local) background, selected by the data misfit
    res["local"] = local_variant(ctx, st, labels, seeds)
    # ---- time per reconstruction (assembled operator, one snapshot)
    m = c.m_gate
    ch = tuned["greedy"][m]["chosen"]
    est = st.estimator(st.cand[st.greedy[ch["n"]][:m]], ch["n"], ch["xi"])
    R = est.operator()
    off = est.ubar
    Lu = est.L @ est.ubar
    y = np.asarray(est.L @ S.to_vec(ctx.series("T1").field[0]))
    t1 = time.perf_counter()
    for _ in range(c.timing_repeats):
        off + R @ (y - Lu)
    res["time_per_reconstruction_s"] = (time.perf_counter() - t1) / c.timing_repeats
    t1 = time.perf_counter()
    st.estimator(st.cand[st.greedy[ch["n"]][:m]], ch["n"], ch["xi"])
    res["time_assembly_s"] = time.perf_counter() - t1
    # example reconstructions at the lock-in edge Ur = 4.6 (first noise seed) for the figure
    s = ctx.series("interp_ur4.60")
    k = len(s) // 2
    u = S.to_vec(s.field[k])
    yk, _ = noisy(np.asarray(est.L @ S.to_vec(s.field).T), c.noise_frac, seeds[0])
    res["example"] = {
        "label": s.label,
        "index": k,
        "truth": u,
        "estimate": est.estimate(yk[:, k])[:, 0],
        "sensors": st.cand[st.greedy[ch["n"]][:m]],
    }
    res["gates"] = gates(ctx, res)
    res["seconds"] = time.time() - t0
    np.savez_compressed(
        ctx.results / "e1_example.npz",
        truth=S.to_field(res["example"]["truth"]),
        estimate=S.to_field(res["example"]["estimate"]),
        sensors=res["example"]["sensors"],
        field_T1=ctx.series("T1").field[0],
    )
    res["example"] = {k_: v for k_, v in res["example"].items() if k_ in ("label", "index")}
    write_json(ctx.results / "e1.json", res)
    return res


def tune_fixed_n(st: Setup, centres: np.ndarray, n: int) -> dict[str, Any]:
    rows = [
        {"n": n, "xi": xi, "val_err": validation_error(st, centres, n, xi)} for xi in st.c.xi_grid
    ]
    return {"chosen": min(rows, key=lambda r: r["val_err"]), "rows": rows}


def local_variant(ctx: Context, st: Setup, labels: list[str], seeds: list[int]) -> dict[str, Any]:
    """Local POD backgrounds on Ur intervals between adjacent training runs.

    For each interval [Ur_i, Ur_i+1] the background is the POD (n = ``local_n``)
    of the training split of runs i and i + 1. Sensors: the greedy set of the
    global background for n = local_n and m = ``m_gate``. For each snapshot the
    local background with the smallest data misfit ||eta*|| is used (an
    estimate of Ur: the interval midpoint). Noisy readings, xi = 0.
    """
    c = st.c
    S = ctx.space
    n, m = c.local_n, c.m_gate
    centres = st.cand[st.greedy[n][:m]]
    tr = st.train_tr
    urs = [float(s.ur[0]) for s in tr]
    L = sensors.functionals(S, centres, c.sensor_sigma, c.sensor_cutoff)
    Q = riesz.representers(S, L)
    locals_ = []
    for i in range(len(tr) - 1):
        U = np.concatenate([S.to_vec(s.field[:: c.snapshot_stride]) for s in tr[i : i + 2]]).T
        bg = background.pod(S, U, n)
        est = PBDW.assemble(bg.ubar, bg.basis(n), Q, L, 0.0)
        locals_.append((0.5 * (urs[i] + urs[i + 1]), est, stability.beta(est.A, est.B)))
    out = []
    for lab in labels:
        s = ctx.series(lab)
        U = S.to_vec(s.field).T
        clean = np.asarray(L @ U)
        per_seed, ur_err = [], []
        for sd in seeds[:5]:
            y, _ = noisy(clean, c.noise_frac, sd)
            mis = np.stack([e.update_norm(y) for _, e, _ in locals_])  # (n_loc, s)
            pick = np.argmin(mis, axis=0)
            est_all = np.zeros_like(U)
            for j in np.unique(pick):
                sel = pick == j
                est_all[:, sel] = locals_[j][1].estimate(y[:, sel])
            per_seed.append(float(np.median(rel_err(S, est_all, U))))
            ur_hat = np.array([locals_[j][0] for j in pick])
            ur_err.append(float(np.median(np.abs(ur_hat - s.ur) / s.ur)))
        out.append(
            {
                "label": lab,
                "ur": float(s.ur[0]),
                "err_noisy_median": float(np.median(per_seed)),
                "ur_err_median": float(np.median(ur_err)),
            }
        )
    return {"n": n, "m": m, "betas": [b for _, _, b in locals_], "rows": out}


def gates(ctx: Context, res: dict[str, Any]) -> dict[str, Any]:
    c = ctx.cfg.pbdw
    tg = ctx.cfg.targets
    g: dict[str, Any] = {}
    # greedy beta above the median random beta for every m >= 4 (each n <= m)
    ok = []
    for r in res["beta"]:
        if r["placement"] != "greedy" or r["m"] < 4:
            continue
        rnd = [
            x
            for x in res["beta"]
            if x["placement"] == "random" and x["n"] == r["n"] and x["m"] == r["m"]
        ]
        ok.append(
            {
                "n": r["n"],
                "m": r["m"],
                "greedy": r["beta_median"],
                "random_median": rnd[0]["beta_median"],
                "pass": r["beta_median"] > rnd[0]["beta_median"],
            }
        )
    g["greedy_beta"] = {"rows": ok, "pass": all(o["pass"] for o in ok)}
    interp = ctx.groups.interp
    rows = [
        e
        for e in res["eval"]
        if e["placement"] == "greedy" and e["m"] == c.m_gate and e["label"] in interp
    ]
    med = float(np.median([e["err_noisy_median"] for e in rows]))
    g["field_err_m8"] = {
        "value": med,
        "target": tg.e1_field_err_m8_max,
        "pass": med <= tg.e1_field_err_m8_max,
        "by_case": {e["label"]: e["err_noisy_median"] for e in rows},
    }
    return g
