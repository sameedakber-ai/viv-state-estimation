"""EnKF twin around the phase-amplitude ROM.

Each member is (phi, Ur, alpha): the phase (an angle), the reduced velocity
and a factor on the fluctuating part of every signal (amplitude error of the
model). Forecast over one snapshot interval dt:

    phi   <- phi + 2 pi f(Ur) dt + sigma_phi eps,   sigma_phi = 2 pi dt sd_f(Ur) + phase_floor
    Ur    <- Ur (1 + q eps)                         (random walk; q tuned)
    alpha <- 1 + rho (alpha - 1) + sigma_alpha eps

where sd_f is the GP standard deviation of the frequency. Readings (y and
wake probes) are the ROM signals at (phi, Ur, alpha). The observation error
covariance is the sensor noise plus the mean residual of the periodic fit on
the training runs (representation error).

Analysis: stochastic EnKF on [phi, Ur, alpha]. phi is an angle: its anomalies
are taken about the circular mean and wrapped to (-pi, pi] before the update,
the analysed phase is wrapped back, and the ensemble phase is summarised by
its circular mean, never a linear average. Spread is kept by RTPS. The field
estimate is the ROM field at (circular-mean phi, mean Ur, mean alpha).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from vdt.rom.data import Series
from vdt.rom.phase_amp import PhaseAmpROM
from vdt.rom.rollout import relative_errors
from vdt.twin.enkf import analysis, rtps
from vdt.twin.scenarios import TwinOutput
from vdt.twin.sensors import SensorSet, noise_std, observe


def wrap(a: np.ndarray) -> np.ndarray:
    """Angles to (-pi, pi]."""
    return np.angle(np.exp(1j * np.asarray(a)))


def circ_mean(a: np.ndarray) -> float:
    return float(np.angle(np.mean(np.exp(1j * a))))


@dataclass(frozen=True)
class PASettings:
    ensemble: int
    rtps: float
    ur_noise: float  # relative random-walk step of Ur per snapshot
    ur_prior_mean: float
    ur_prior_std: float
    ur_bounds: tuple[float, float]
    phase_floor: float  # rad per snapshot
    alpha_rho: float
    alpha_noise: float
    sigma_y: float
    sigma_p_frac: float
    interval: float
    levels: tuple[float, ...] = (0.9,)


def run_pa_twin(
    rom: PhaseAmpROM,
    truth: Series,
    sensors: SensorSet,
    st: PASettings,
    seed: int,
    field_mean: np.ndarray | None = None,
) -> TwinOutput:
    """Run the phase-amplitude twin over every snapshot of ``truth`` (synthetic data)."""
    rng = np.random.default_rng(seed)
    N, dt, n = st.ensemble, truth.dt, len(truth)
    sd = noise_std(truth.probes, sensors, st.sigma_y, st.sigma_p_frac)
    obs = observe(truth.y, truth.probes, sensors, sd, seed + 1_000_003)
    pidx = list(sensors.probes)
    rep = ([rom.resid_y] if sensors.use_y else []) + [float(rom.resid_p[k]) for k in pidx]
    r = sd**2 + np.asarray(rep) ** 2
    lo, hi = st.ur_bounds
    phi = rng.uniform(-np.pi, np.pi, N)
    ur = np.clip(rng.normal(st.ur_prior_mean, st.ur_prior_std, N), lo, hi)
    alpha = rng.normal(1.0, 0.1, N)
    lv = np.asarray(st.levels)
    qs = np.concatenate([0.5 - lv / 2, 0.5 + lv / 2])
    q_lo, q_hi = 0.5 - st.interval / 2, 0.5 + st.interval / 2
    keys = ("ur_mean", "ur_lo", "ur_hi", "y_mean", "y_lo", "y_hi")
    out = {k: np.zeros(n) for k in keys}
    pred_lo, pred_hi = np.zeros((n, sensors.m)), np.zeros((n, sensors.m))
    pred_q = np.zeros((n, len(lv), 2, sensors.m))
    ur_q = np.zeros((n, len(lv), 2))
    fe, fe_fl, fe_fc = np.zeros(n), np.zeros(n), np.zeros(n)
    fmean = truth.field.mean(axis=0) if field_mean is None else field_mean
    mask = rom.pod.mask
    f_sd_rel = rom.f_std / np.abs(rom.f)

    def h(ph: np.ndarray, u: np.ndarray, a: np.ndarray) -> np.ndarray:
        y, p = rom.signals(ph, u, a)
        cols = ([y[:, None]] if sensors.use_y else []) + ([p[:, pidx]] if pidx else [])
        return np.hstack(cols).T  # (m, N)

    t0 = time.perf_counter()
    for k in range(n):
        # ---- forecast
        f = rom.freq(ur)
        s_phi = 2 * np.pi * dt * f * rom._lerp(f_sd_rel, ur) + st.phase_floor
        phi = wrap(phi + 2 * np.pi * f * dt + s_phi * rng.standard_normal(N))
        ur = np.clip(ur * (1.0 + st.ur_noise * rng.standard_normal(N)), lo, hi)
        alpha = 1.0 + st.alpha_rho * (alpha - 1.0) + st.alpha_noise * rng.standard_normal(N)
        HX = h(phi, ur, alpha)
        samples = HX + rng.standard_normal(HX.shape) * np.sqrt(r)[:, None]
        pred_lo[k], pred_hi[k] = np.quantile(samples, [q_lo, q_hi], axis=1)
        pq = np.quantile(samples, qs, axis=1)
        pred_q[k, :, 0], pred_q[k, :, 1] = pq[: len(lv)], pq[len(lv) :]
        cm_f = circ_mean(phi)
        ff, _ = rom.fields(np.array([cm_f]), np.array([ur.mean()]), np.array([alpha.mean()]))
        # ---- analysis on [phi (unwrapped about the circular mean), Ur, alpha]
        Z = np.vstack([cm_f + wrap(phi - cm_f), ur, alpha])
        Za = analysis(Z, HX, obs[k], r, rng)
        Za = rtps(Za, Z, st.rtps)
        phi, ur, alpha = wrap(Za[0]), np.clip(Za[1], lo, hi), np.clip(Za[2], 0.0, 3.0)
        # ---- record
        cm = circ_mean(phi)
        fa, ya = rom.fields(np.array([cm]), np.array([ur.mean()]), np.array([alpha.mean()]))
        ym, _ = rom.signals(phi, ur, alpha)
        out["ur_mean"][k] = ur.mean()
        out["ur_lo"][k], out["ur_hi"][k] = np.quantile(ur, [q_lo, q_hi])
        uq = np.quantile(ur, qs)
        ur_q[k, :, 0], ur_q[k, :, 1] = uq[: len(lv)], uq[len(lv) :]
        out["y_mean"][k] = ya[0]
        out["y_lo"][k], out["y_hi"][k] = np.quantile(ym, [q_lo, q_hi])
        tf = truth.field[k : k + 1]
        fe[k] = relative_errors(fa, tf, mask)[0]
        fe_fl[k] = relative_errors(fa, tf, mask, fmean)[0]
        fe_fc[k] = relative_errors(ff, tf, mask)[0]
    wall = (time.perf_counter() - t0) / n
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
        extra={"noise_std": sd.tolist(), "sensors": pidx, "use_y": sensors.use_y},
        **out,
    )


def pa_open_loop(rom: PhaseAmpROM, truth: Series, warm: int, ur: float) -> dict[str, np.ndarray]:
    """Open-loop phase-amplitude ROM from the first ``warm`` truth snapshots, fixed Ur."""
    f, y = rom.rollout_fields(truth.field[:warm], truth.y[:warm], ur, truth.dt, len(truth) - warm)
    mask = rom.pod.mask
    fmean = truth.field.mean(axis=0)
    pad = np.full(warm, np.nan)
    return {
        "y": np.concatenate([pad, y]),
        "field_err": np.concatenate([pad, relative_errors(f, truth.field[warm:], mask)]),
        "field_err_fluct": np.concatenate(
            [pad, relative_errors(f, truth.field[warm:], mask, fmean)]
        ),
    }


def stitch(a: Series, b: Series) -> Series:
    """Run b appended to run a on one time axis (a step in Ur at the join). For tuning only."""
    ts_b = a.ts[-1] + a.dt + (b.ts - b.ts[0])
    return Series(
        label=f"{a.label}+{b.label}",
        ts=np.concatenate([a.ts, ts_b]),
        field=np.concatenate([a.field, b.field]),
        y=np.concatenate([a.y, b.y]),
        ur=np.concatenate([a.ur, b.ur]),
        probes=np.concatenate([a.probes, b.probes]),
        dt=a.dt,
        period=b.period,
    )
