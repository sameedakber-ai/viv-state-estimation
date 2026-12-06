"""Latent-SDE VI toy: stochastic Van der Pol oscillator from noisy, partial observations.

Truth:  dx = y dt + s dW_1,   dy = (mu (1 - x^2) y - x) dt + s dW_2,
simulated with Euler-Maruyama (fine step); only x is observed, with Gaussian
noise, every ``dt_obs``. Two models are trained by amortized VI on training
trajectories and evaluated on held-out ones:

- fully learned: neural drift on (x, y), learned diffusion;
- partially known: drift = [y, mu (1 - x^2) y] (the term -x removed) plus a
  learned correction (0, g(x, y)) on the dy equation, regularized by its
  squared norm (the kinematic equation dx = y dt is known).

Reference: a bootstrap particle filter with the true model and a fixed-lag
particle smoother (ancestral tracing), a well-tuned smoother with many
particles. Gates (E0): smoothed-state RMSE within 1.5 times the reference's;
learned missing term within 20 % relative L2 of the true term (-x in dy) on
the region visited by the test trajectories; 90 % coverage of the state in
[80 %, 97 %]. In the fully learned model the unobserved coordinate is not
identifiable (any smooth change of latent coordinates fits the data equally),
so its RMSE gate uses x only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from vse.sde import amortized_vi as avi
from vse.sde.calibration import coverage, gaussian_interval
from vse.sde.hybrid_drift import HybridDrift
from vse.sde.latent import Diffusion, NeuralDrift
from vse.sde.smoothing import smooth


@dataclass(frozen=True)
class VdPSettings:
    mu: float = 1.0
    s: float = 0.2  # diffusion
    obs_sd: float = 0.1
    dt_obs: float = 0.1
    dt_sim: float = 0.002
    T: float = 40.0
    n_train: int = 12
    n_test: int = 4
    n_t: int = 80  # observations per window
    stride: int = 20
    knot_every: int = 2  # observations per spline interval
    hidden: int = 32
    n_tau: int = 32  # random times per window for the path KL
    width: int = 64
    depth: int = 2
    penalty: float = 1e-2
    fit: avi.FitSettings = field(
        default_factory=lambda: avi.FitSettings(
            iters=5000, batch=64, lr=3e-3, lr_final=3e-4, kl_warmup=500, seed=0, log_every=500
        )
    )
    pf_particles: int = 20000
    pf_lag: int = 40
    seed: int = 0


def simulate(st: VdPSettings, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """True states (n, n_obs, 2) at the observation times and noisy x readings (n, n_obs)."""
    k = round(st.dt_obs / st.dt_sim)
    n_obs = round(st.T / st.dt_obs)
    z = rng.uniform(-2.5, 2.5, (n, 2))
    # burn-in onto the attractor
    for _ in range(round(5.0 / st.dt_sim)):
        z = em_step(z, st, st.dt_sim, rng)
    X = np.zeros((n, n_obs, 2))
    for i in range(n_obs):
        X[:, i] = z
        for _ in range(k):
            z = em_step(z, st, st.dt_sim, rng)
    y = X[..., 0] + st.obs_sd * rng.standard_normal(X.shape[:2])
    return X, y


def em_step(z: np.ndarray, st: VdPSettings, h: float, rng: np.random.Generator) -> np.ndarray:
    x, y = z[..., 0], z[..., 1]
    f = np.stack([y, st.mu * (1 - x**2) * y - x], axis=-1)
    return z + f * h + st.s * np.sqrt(h) * rng.standard_normal(z.shape)


def particle_smoother(
    y: np.ndarray, st: VdPSettings, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Bootstrap PF (true model, EM sub-steps) + fixed-lag ancestral smoother. y: (n_obs,)."""
    N, n = st.pf_particles, len(y)
    k = round(st.dt_obs / (5 * st.dt_sim))
    h = st.dt_obs / k
    z = rng.uniform(-3, 3, (N, 2))
    parts = np.zeros((n, N, 2), dtype=np.float32)
    anc = np.zeros((n, N), dtype=np.int32)
    logw_all = np.zeros((n, N))
    for i in range(n):
        if i > 0:
            for _ in range(k):
                z = em_step(z, st, h, rng)
        lw = -0.5 * ((y[i] - z[:, 0]) / st.obs_sd) ** 2
        w = np.exp(lw - lw.max())
        w /= w.sum()
        parts[i] = z
        logw_all[i] = np.log(w + 1e-300)
        # multinomial resampling every step (stores ancestry)
        a = rng.choice(N, N, p=w)
        anc[i] = a
        z = z[a]
    mean = np.zeros((n, 2))
    sd = np.zeros((n, 2))
    for i in range(n):
        j = min(i + st.pf_lag, n - 1)
        w = np.exp(logw_all[j] - logw_all[j].max())
        w /= w.sum()
        idx = np.arange(N)
        for t in range(j, i, -1):
            idx = anc[t - 1][idx]
        zi = parts[i][idx].astype(float)
        mean[i] = w @ zi
        sd[i] = np.sqrt(w @ (zi - mean[i]) ** 2)
    return {"mean": mean, "std": sd}


def windows(y: np.ndarray, n_t: int, stride: int) -> np.ndarray:
    out = []
    for tr in y:
        for a in range(0, len(tr) - n_t + 1, stride):
            out.append(tr[a : a + n_t])
    return np.asarray(out)


def train(st: VdPSettings, y_tr: np.ndarray, partial: bool) -> tuple[Any, Any, Any]:
    torch.manual_seed(st.seed)
    n_coef = (st.n_t - 1) // st.knot_every + 3
    T_w = (st.n_t - 1) * st.dt_obs
    enc = avi.Encoder(1, 2, st.n_t, n_coef, st.hidden)
    if partial:
        mu = st.mu

        def known(z: torch.Tensor, u: torch.Tensor | None) -> torch.Tensor:
            x, v = z[..., :1], z[..., 1:]
            return torch.cat([v, mu * (1 - x**2) * v], dim=-1)

        # the kinematic equation dx = y dt is known exactly; the correction acts on dy only
        drift = HybridDrift(known, 2, 0, st.width, st.depth, active=[1])
        pen = drift.penalty
    else:
        drift, pen = NeuralDrift(2, 0, st.width, st.depth), None
    diff = Diffusion(2, 0.3)
    obs_sd = torch.tensor([st.obs_sd])

    def decoder(z: torch.Tensor, u: torch.Tensor | None) -> torch.Tensor:
        return z[..., :1]

    W = torch.tensor(windows(y_tr, st.n_t, st.stride)[..., None], dtype=torch.float32)
    fs = st.fit
    if partial:
        fs = avi.FitSettings(**{**fs.__dict__, "penalty": st.penalty})
    avi.fit(
        enc,
        drift,
        diff,
        decoder,
        lambda: obs_sd,
        W,
        torch.ones_like(W),
        None,
        torch.linspace(0, T_w, st.n_t),
        T_w,
        avi.ELBOSettings(n_tau=st.n_tau),
        fs,
        penalty_fn=pen,
    )
    return enc, drift, diff


def run(st: VdPSettings = VdPSettings()) -> dict[str, Any]:
    rng = np.random.default_rng(st.seed)
    _X_tr, y_tr = simulate(st, st.n_train, rng)
    X_te, y_te = simulate(st, st.n_test, rng)
    T_w = (st.n_t - 1) * st.dt_obs
    out: dict[str, Any] = {}
    # reference smoother
    ps = [
        particle_smoother(y, st, np.random.default_rng(st.seed + 7 + i)) for i, y in enumerate(y_te)
    ]
    ps_m = np.stack([p["mean"] for p in ps])
    ps_s = np.stack([p["std"] for p in ps])
    out["pf"] = {
        "rmse_state": float(np.sqrt(np.mean((ps_m - X_te) ** 2))),
        "rmse_x": float(np.sqrt(np.mean((ps_m[..., 0] - X_te[..., 0]) ** 2))),
        "coverage90": coverage(
            X_te.ravel(), *[a.ravel() for a in gaussian_interval(ps_m, ps_s, 0.9)]
        ),
    }
    region = X_te.reshape(-1, 2)
    for name, partial in (("learned", False), ("partial", True)):
        enc, drift, diff = train(st, y_tr, partial)
        sm = [smooth(enc, y[:, None], np.ones((len(y), 1)), st.n_t, T_w) for y in y_te]
        M = np.stack([s["mean"] for s in sm])
        S = np.stack([s["std"] for s in sm])
        lo, hi = gaussian_interval(M, S, 0.9)
        r: dict[str, Any] = {
            "rmse_state": float(np.sqrt(np.mean((M - X_te) ** 2))),
            "rmse_x": float(np.sqrt(np.mean((M[..., 0] - X_te[..., 0]) ** 2))),
            "coverage90_state": coverage(X_te.ravel(), lo.ravel(), hi.ravel()),
            "coverage90_x": coverage(X_te[..., 0].ravel(), lo[..., 0].ravel(), hi[..., 0].ravel()),
            "sigma": diff().detach().numpy().tolist(),
        }
        if partial:
            with torch.no_grad():
                g = drift.correction(torch.tensor(region, dtype=torch.float32), None).numpy()
            g_true = np.column_stack([np.zeros(len(region)), -region[:, 0]])
            r["missing_term_rel_l2"] = float(np.linalg.norm(g - g_true) / np.linalg.norm(g_true))
            xs = np.linspace(-2.5, 2.5, 51)
            grid = np.column_stack([xs, np.zeros_like(xs)])
            with torch.no_grad():
                r["g_y_on_x_axis"] = (
                    drift.correction(torch.tensor(grid, dtype=torch.float32), None)[:, 1]
                    .numpy()
                    .tolist()
                )
            r["x_axis"] = xs.tolist()
        r["example"] = {
            "t": (np.arange(X_te.shape[1]) * st.dt_obs).tolist(),
            "truth": X_te[0].tolist(),
            "obs": y_te[0].tolist(),
            "mean": M[0].tolist(),
            "std": S[0].tolist(),
            "pf_mean": ps_m[0].tolist(),
        }
        out[name] = r
    pf = out["pf"]
    out["gates"] = {
        "partial_rmse_state_ratio": out["partial"]["rmse_state"] / pf["rmse_state"],
        "learned_rmse_x_ratio": out["learned"]["rmse_x"] / pf["rmse_x"],
        "missing_term_rel_l2": out["partial"]["missing_term_rel_l2"],
        "partial_coverage90_state": out["partial"]["coverage90_state"],
    }
    g = out["gates"]
    out["pass"] = {
        "rmse_partial": g["partial_rmse_state_ratio"] <= 1.5,
        "rmse_learned_x": g["learned_rmse_x_ratio"] <= 1.5,
        "missing_term": g["missing_term_rel_l2"] <= 0.2,
        "coverage": 0.8 <= g["partial_coverage90_state"] <= 0.97,
    }
    return out


if __name__ == "__main__":
    import json

    torch.set_num_threads(3)
    res = run()
    print(json.dumps({k: v for k, v in res.items() if k in ("pf", "gates", "pass")}, indent=1))
    print(
        json.dumps(
            {
                k: {
                    kk: vv
                    for kk, vv in res[k].items()
                    if kk not in ("example", "g_y_on_x_axis", "x_axis")
                }
                for k in ("learned", "partial")
            },
            indent=1,
        )
    )
