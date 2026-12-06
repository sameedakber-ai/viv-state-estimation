"""PBDW toy: parametrized 2D advection-diffusion with a closed-form solution.

The field is the free-space Green's function of u_t + c u_x = kappa Lap(u) for
a unit point release at (x0, y0), evaluated at time t1:

    u(x, y; kappa, c) = exp(-((x - x0 - c t1)^2 + (y - y0)^2) / (4 kappa t1)) / (4 pi kappa t1),

on [0, 1]^2 with a masked disc (to exercise the mask), parameters
mu = (kappa, c) in a box. Checks (E0 gates for PBDW):

1. beta(V_n, W_m) from the SVD formula against a brute-force inf-sup:
   explicit least-squares projections onto W in the full discrete space,
   minimised over the unit sphere of V_n from many starts;
2. PBDW is exact when the truth lies in ubar + V_n;
3. the a posteriori bound has effectivity >= 1 on unseen parameters
   (noise-free), with eps estimated on a training sample;
4. greedy sensors give a larger beta than random ones (reported).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from vse.pbdw import background, estimators, greedy, riesz, sensors, stability
from vse.pbdw.solve import PBDW
from vse.spaces import GridSpace


@dataclass(frozen=True)
class ToySettings:
    n_grid: int = 41
    x0: float = 0.2
    y0: float = 0.5
    t1: float = 1.0
    kappa: tuple[float, float] = (0.002, 0.008)
    c: tuple[float, float] = (0.2, 0.6)
    hole_centre: tuple[float, float] = (0.15, 0.8)
    hole_radius: float = 0.08
    sigma: float = 0.02  # sensor kernel width
    n_train: int = 400
    n_test: int = 100
    n_list: tuple[int, ...] = (2, 4, 8)
    m_list: tuple[int, ...] = (4, 8, 16)
    n_random: int = 20
    seed: int = 0


def space(st: ToySettings) -> GridSpace:
    x = np.linspace(0.0, 1.0, st.n_grid)
    X, Y = np.meshgrid(x, x)
    hc = st.hole_centre
    mask = (X - hc[0]) ** 2 + (Y - hc[1]) ** 2 < st.hole_radius**2
    return GridSpace(x=x, y=x, mask=mask)


def solution(sp_: GridSpace, st: ToySettings, mu: np.ndarray) -> np.ndarray:
    """Fields (N, k) at parameters mu (k, 2) = (kappa, c)."""
    p = sp_.points()
    k, c = mu[:, 0], mu[:, 1]
    d2 = (p[:, :1] - st.x0 - c[None] * st.t1) ** 2 + (p[:, 1:] - st.y0) ** 2
    return np.exp(-d2 / (4 * k[None] * st.t1)) / (4 * np.pi * k[None] * st.t1)


def sample(st: ToySettings, k: int, rng: np.random.Generator) -> np.ndarray:
    lo = np.array([st.kappa[0], st.c[0]])
    hi = np.array([st.kappa[1], st.c[1]])
    return lo + (hi - lo) * rng.random((k, 2))


def brute_force_beta(sp_: GridSpace, Z: np.ndarray, Q: np.ndarray, starts: int, seed: int) -> float:
    """inf over unit v in V of ||P_W v|| / ||v|| with explicit full-space projections."""
    M = sp_.gram().toarray()
    G = Q.T @ M @ Q
    # explicit orthogonal projection onto W in the full discrete space, applied to Z
    PZ = Q @ np.linalg.solve(G, Q.T @ M @ Z)  # (N, n): P_W zeta_j
    gp, gv = PZ.T @ M @ PZ, Z.T @ M @ Z

    def ratio(c: np.ndarray) -> float:
        return float(np.sqrt((c @ gp @ c) / (c @ gv @ c)))

    rng = np.random.default_rng(seed)
    best = np.inf
    for _ in range(starts):
        r = minimize(
            ratio,
            rng.standard_normal(Z.shape[1]),
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000},
        )
        best = min(best, r.fun)
    return float(best)


def run(st: ToySettings = ToySettings()) -> dict[str, Any]:
    rng = np.random.default_rng(st.seed)
    S = space(st)
    U_tr = solution(S, st, sample(st, st.n_train, rng))
    U_te = solution(S, st, sample(st, st.n_test, rng))
    bg = background.pod(S, U_tr, max(st.n_list))
    cand = sensors.candidate_points(S, margin=2 * st.sigma)
    out: dict[str, Any] = {"N": S.n, "n_candidates": len(cand)}

    # 1. beta: SVD formula against brute force (small sizes)
    checks = []
    for n, m in ((2, 3), (3, 5), (3, 3)):
        idx = rng.choice(len(cand), m, replace=False)
        L = sensors.functionals(S, cand[idx], st.sigma)
        Q = riesz.representers(S, L)
        Z = bg.basis(n)
        b_svd = stability.beta(riesz.gram_w(L, Q), np.asarray(L @ Z))
        b_bf = brute_force_beta(S, Z, Q, starts=12, seed=st.seed + n + m)
        checks.append(
            {
                "n": n,
                "m": m,
                "beta_svd": b_svd,
                "beta_brute": b_bf,
                "rel_diff": abs(b_svd - b_bf) / max(b_bf, 1e-300),
            }
        )
    out["beta_check"] = checks

    # 2. exactness for a truth in ubar + V_n
    n, m = 4, 8
    idx = rng.choice(len(cand), m, replace=False)
    L = sensors.functionals(S, cand[idx], st.sigma)
    Q = riesz.representers(S, L)
    est = PBDW.assemble(bg.ubar, bg.basis(n), Q, L)
    u_in = bg.ubar[:, None] + bg.basis(n) @ rng.standard_normal((n, 5))
    err_in = S.norm(est.estimate(L @ u_in) - u_in) / S.norm(u_in)
    out["exact_in_Vn_max_rel_err"] = float(err_in.max())

    # 3 and 4. greedy against random; error, beta and a posteriori effectivity
    rows = []
    for n in st.n_list:
        eps = float(bg.projection_error(S, U_tr, n).max())
        g_idx, _g_betas = greedy.select(S, bg.basis(n), cand, max(st.m_list), st.sigma)
        for m in st.m_list:
            if m < n:
                continue
            placements = {"greedy": [g_idx[:m]]}
            placements["random"] = [
                np.random.default_rng(st.seed + 1000 + s).choice(len(cand), m, replace=False)
                for s in range(st.n_random)
            ]
            for name, sets in placements.items():
                betas, errs, effs = [], [], []
                for ids in sets:
                    L = sensors.functionals(S, cand[ids], st.sigma)
                    Q = riesz.representers(S, L)
                    est = PBDW.assemble(bg.ubar, bg.basis(n), Q, L)
                    b = stability.beta(est.A, est.B)
                    y = L @ U_te
                    e = S.norm(est.estimate(y) - U_te)
                    d = estimators.a_posteriori(b, eps, est.update_norm(y))
                    betas.append(b)
                    errs.append(float(np.median(e / S.norm(U_te))))
                    effs.append(float(np.min(estimators.effectivity(d, e))))
                rows.append(
                    {
                        "n": n,
                        "m": m,
                        "placement": name,
                        "beta_median": float(np.median(betas)),
                        "rel_err_median": float(np.median(errs)),
                        "effectivity_min": float(np.min(effs)),
                        "eps": eps,
                    }
                )
            assert len(set(g_idx.tolist())) == len(g_idx)
    out["table"] = rows
    out["gates"] = {
        "beta_brute_force": all(c["rel_diff"] < 1e-4 for c in checks),
        "exact_in_Vn": out["exact_in_Vn_max_rel_err"] < 1e-8,
        "effectivity_ge_1": all(r["effectivity_min"] >= 1.0 for r in rows),
        "greedy_beats_random": all(
            g["beta_median"] > r["beta_median"]
            for g in rows
            if g["placement"] == "greedy"
            for r in rows
            if r["placement"] == "random" and r["n"] == g["n"] and r["m"] == g["m"]
        ),
    }
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=1))
