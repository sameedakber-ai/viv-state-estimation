"""Online filtering with a learned latent SDE: stochastic EnKF on (z, Ur).

The filter is the v2 filter with the v2 model replaced by the latent SDE:
the analysis (perturbed observations) and the relaxation to prior spread are
the imported v2 functions (``vdt.twin.enkf.analysis`` and ``rtps``), Ur
follows the v2 random walk Ur <- Ur (1 + q eps) and is clipped to the
training range, and the outputs are v2 ``TwinOutput`` records, so the v2
metric functions apply unchanged.

Forecast of a member over one snapshot interval dt: Euler-Maruyama sub-steps
of dz = f(z, Ur) dt + sigma dW with the learned drift and diffusion (the
model's own process noise; no tuned phase noise). Observation operator: the
decoder's y and probe channels. Observation error variance: sensor noise
(v2 definition) plus the learned representation variance of each channel.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from vdt.rom.data import Series
from vdt.twin.enkf import analysis, rtps
from vdt.twin.scenarios import TwinOutput
from vdt.twin.sensors import SensorSet, noise_std, observe


@dataclass(frozen=True)
class FilterSettings:
    ensemble: int
    rtps: float
    ur_noise: float
    ur_prior_mean: float
    ur_prior_std: float
    ur_bounds: tuple[float, float]
    sigma_y: float
    sigma_p_frac: float
    interval: float
    substeps: int
    levels: tuple[float, ...] = (0.9,)


@dataclass
class LatentModel:
    """What the filter needs from a trained latent SDE (all torch, float32).

    drift(z (N, d), ur (N,)) -> (N, d); sigma (d,); observe(z, ur) -> (N, 1 + P)
    giving [y, probes]; repr_sd (1 + P,) learned representation std of those
    channels; init(N, rng) -> initial latent ensemble (N, d).
    """

    drift: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    sigma: torch.Tensor
    observe: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    repr_sd: np.ndarray
    init: Callable[[int, np.random.Generator], np.ndarray]


FieldHook = Callable[[np.ndarray, np.ndarray, int], tuple[np.ndarray, np.ndarray | None]]


def run_filter(
    model: LatentModel,
    truth: Series,
    sensors: SensorSet,
    st: FilterSettings,
    seed: int,
    field_hook: FieldHook | None = None,
    mask: np.ndarray | None = None,
    keep_members: bool = False,
) -> TwinOutput:
    """Run the latent-SDE EnKF over every snapshot of ``truth`` (synthetic data).

    ``field_hook(Z (N, d), ur (N,), k) -> (field estimate (ny, nx), forecast field or None)``
    gives the field of the analysis ensemble at step k (used for the field error).
    """
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    N, dt, n = st.ensemble, truth.dt, len(truth)
    sd = noise_std(truth.probes, sensors, st.sigma_y, st.sigma_p_frac)
    obs = observe(truth.y, truth.probes, sensors, sd, seed + 1_000_003)  # v2 seeding
    cols = ([0] if sensors.use_y else []) + [1 + k for k in sensors.probes]
    r = sd**2 + model.repr_sd[cols] ** 2
    lo, hi = st.ur_bounds
    Z = model.init(N, rng)
    ur = np.clip(rng.normal(st.ur_prior_mean, st.ur_prior_std, N), lo, hi)
    lv = np.asarray(st.levels)
    qs = np.concatenate([0.5 - lv / 2, 0.5 + lv / 2])
    q_lo, q_hi = 0.5 - st.interval / 2, 0.5 + st.interval / 2
    out = {k: np.zeros(n) for k in ("ur_mean", "ur_lo", "ur_hi", "y_mean", "y_lo", "y_hi")}
    pred_lo, pred_hi = np.zeros((n, len(cols))), np.zeros((n, len(cols)))
    pred_q = np.zeros((n, len(lv), 2, len(cols)))
    ur_q = np.zeros((n, len(lv), 2))
    fe, fe_fl, fe_fc = (np.full(n, np.nan) for _ in range(3))
    fmean = truth.field.mean(axis=0)
    h = dt / st.substeps
    sig = model.sigma.detach()
    members = []
    t0 = time.perf_counter()
    for k in range(n):
        # ---- forecast
        z = torch.tensor(Z, dtype=torch.float32)
        u = torch.tensor(ur, dtype=torch.float32)
        with torch.no_grad():
            for _ in range(st.substeps):
                eps = torch.randn(z.shape, generator=gen)
                z = z + model.drift(z, u) * h + sig * math.sqrt(h) * eps
            HX = model.observe(z, u).numpy().astype(np.float64)[:, cols].T  # (m, N)
        Z = z.numpy().astype(np.float64)
        ur = np.clip(ur * (1.0 + st.ur_noise * rng.standard_normal(N)), lo, hi)
        samples = HX + rng.standard_normal(HX.shape) * np.sqrt(r)[:, None]
        pred_lo[k], pred_hi[k] = np.quantile(samples, [q_lo, q_hi], axis=1)
        pq = np.quantile(samples, qs, axis=1)
        pred_q[k, :, 0], pred_q[k, :, 1] = pq[: len(lv)], pq[len(lv) :]
        ff = None
        if field_hook is not None:
            _, ff = field_hook(Z, ur, -1 - k)
        # ---- analysis on [z, Ur] (Ur after the random-walk step, as in v2)
        A = np.vstack([Z.T, ur[None]])
        HZ = HX
        Aa = analysis(A, HZ, obs[k], r, rng)
        Aa = rtps(Aa, A, st.rtps)
        Z, ur = Aa[:-1].T.copy(), np.clip(Aa[-1], lo, hi)
        # ---- record
        with torch.no_grad():
            ya = model.observe(
                torch.tensor(Z, dtype=torch.float32), torch.tensor(ur, dtype=torch.float32)
            )
        ya = ya.numpy()[:, 0].astype(np.float64)
        out["ur_mean"][k] = ur.mean()
        out["ur_lo"][k], out["ur_hi"][k] = np.quantile(ur, [q_lo, q_hi])
        uq = np.quantile(ur, qs)
        ur_q[k, :, 0], ur_q[k, :, 1] = uq[: len(lv)], uq[len(lv) :]
        out["y_mean"][k] = ya.mean()
        out["y_lo"][k], out["y_hi"][k] = np.quantile(ya, [q_lo, q_hi])
        if field_hook is not None and mask is not None:
            fa, _ = field_hook(Z, ur, k)
            tf = truth.field[k]
            keep = ~mask
            den = np.linalg.norm(tf[keep])
            fe[k] = np.linalg.norm((fa - tf)[keep]) / den
            fe_fl[k] = np.linalg.norm((fa - tf)[keep]) / np.linalg.norm((tf - fmean)[keep])
            if ff is not None:
                fe_fc[k] = np.linalg.norm((ff - tf)[keep]) / den
        if keep_members:
            members.append((Z.astype(np.float32), ur.astype(np.float32)))
    wall = (time.perf_counter() - t0) / n
    pidx = list(sensors.probes)
    return TwinOutput(
        ts=truth.ts,
        ur_true=truth.ur,
        y_true=truth.y,
        obs=obs,
        pred_lo=pred_lo,
        pred_hi=pred_hi,
        probes_true=truth.probes[:, pidx] if pidx else np.zeros((n, 0)),
        field_err=fe,
        field_err_fluct=fe_fl,
        field_err_forecast=fe_fc,
        wall_per_step=wall,
        pred_q=pred_q,
        ur_q=ur_q,
        extra={
            "noise_std": sd.tolist(),
            "sensors": pidx,
            "use_y": sensors.use_y,
            "members": members if keep_members else None,
        },
        **out,
    )
