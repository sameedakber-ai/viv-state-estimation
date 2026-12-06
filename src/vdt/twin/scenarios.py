"""The digital twin: an EnKF around the LSTM ROM, run against a synthetic truth series.

Each ensemble member carries its own ROM state: the scaled latent-plus-y state
x, its own reduced velocity Ur and its own LSTM hidden and cell states (h, c).

Initial ensemble ("climatology"): member j draws Ur_j from the prior
N(ur_prior_mean, ur_prior_std^2) (clipped to the training range), picks a random
window of a random training run and is warmed up on it with teacher forcing.
The twin therefore starts with no knowledge of the truth state, its phase or Ur.

Cycle (one snapshot interval):
1. Forecast: every member advances one LSTM step with its own Ur; Ur follows a
   random walk with relative step ``ur_jitter``.
2. Inflation: the anomalies of the augmented state are scaled by lambda.
3. Analysis: stochastic EnKF on the augmented state
   z = [x, Ur, h, c] (``hidden_update = augmented``) or z = [x, Ur]
   (``frozen``: h and c are left as forecast). The analysis updates h and c
   through their ensemble cross-covariance with the observations, so the LSTM
   memory stays consistent with the corrected state.
4. Ur is clipped to the training range (the ROM is not valid outside it), and
   the LSTM hidden state h to its range [-1, 1] (h = o tanh(c) by construction).

Outputs per step: ensemble mean and quantiles of Ur, the analysis-mean field and
y, and predictive quantiles of the next readings (forecast ensemble plus
observation noise).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from vdt.rom.data import Series
from vdt.rom.pod_lstm import LatentROM
from vdt.rom.rollout import relative_errors
from vdt.twin.enkf import analysis, inflate, rtps
from vdt.twin.sensors import ProbeOperator, SensorSet, noise_std, observe


@dataclass(frozen=True)
class TwinSettings:
    ensemble: int
    inflation: float
    ur_prior_mean: float
    ur_prior_std: float
    ur_jitter: float
    init_spread: float
    sigma_y: float
    sigma_p_frac: float
    hidden_update: str
    interval: float
    ur_bounds: tuple[float, float]
    warm: int
    levels: tuple[float, ...] = (0.9,)
    inflation_method: str = "multiplicative"  # or "rtps" (``inflation`` is then alpha)


@dataclass
class TwinOutput:
    """Time histories of one twin run (n steps, one per truth snapshot)."""

    ts: np.ndarray
    ur_true: np.ndarray
    ur_mean: np.ndarray
    ur_lo: np.ndarray
    ur_hi: np.ndarray
    y_true: np.ndarray
    y_mean: np.ndarray
    y_lo: np.ndarray
    y_hi: np.ndarray
    obs: np.ndarray  # (n, m) noisy readings
    pred_lo: np.ndarray  # (n, m) predictive quantiles of the readings
    pred_hi: np.ndarray
    probes_true: np.ndarray  # (n, k) clean probe values
    field_err: np.ndarray  # analysis-mean relative error (full field)
    field_err_fluct: np.ndarray
    field_err_forecast: np.ndarray
    wall_per_step: float
    pred_q: np.ndarray  # (n, n_levels, 2, m) predictive quantiles of the readings
    ur_q: np.ndarray  # (n, n_levels, 2) posterior quantiles of Ur
    extra: dict = field(default_factory=dict)


def initial_ensemble(
    rom: LatentROM,
    train_x: list[np.ndarray],
    settings: TwinSettings,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, np.ndarray, tuple[torch.Tensor, torch.Tensor]]:
    """Climatological ensemble: random Ur, random training window, teacher-forced warm-up."""
    N, W = settings.ensemble, settings.warm
    lo, hi = settings.ur_bounds
    ur = np.clip(rng.normal(settings.ur_prior_mean, settings.ur_prior_std, N), lo, hi)
    wins = []
    for _ in range(N):
        s = train_x[rng.integers(len(train_x))]
        a = rng.integers(0, len(s) - W)
        wins.append(s[a : a + W])
    xw = torch.tensor(np.stack(wins), dtype=torch.float32)
    dyn = rom.dynamics
    with torch.no_grad():
        _, hc = dyn.teacher(xw[:, :-1], torch.tensor(ur, dtype=torch.float32))
    x = xw[:, -1] + settings.init_spread * torch.randn(N, xw.shape[2], generator=None)
    return x, ur, hc


def run_twin(
    rom: LatentROM,
    probe_op: ProbeOperator,
    truth: Series,
    train_x: list[np.ndarray],
    sensors: SensorSet,
    settings: TwinSettings,
    seed: int,
    field_mean: np.ndarray | None = None,
) -> TwinOutput:
    """Run the EnKF twin over every snapshot of ``truth`` (synthetic data)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dyn = rom.dynamics
    sd = noise_std(truth.probes, sensors, settings.sigma_y, settings.sigma_p_frac)
    obs = observe(truth.y, truth.probes, sensors, sd, seed + 1_000_003)
    r = sd**2
    x, ur, (h, c) = initial_ensemble(rom, train_x, settings, rng)
    N, n_x = x.shape
    L, H = h.shape[0], h.shape[2]
    lo, hi = settings.ur_bounds
    q_lo, q_hi = 0.5 - settings.interval / 2, 0.5 + settings.interval / 2
    pidx = list(sensors.probes)
    ur_std_norm = float(dyn.ur_std)
    n = len(truth)
    out = {k: np.zeros(n) for k in ("ur_mean", "ur_lo", "ur_hi", "y_mean", "y_lo", "y_hi")}
    pred_lo, pred_hi = np.zeros((n, sensors.m)), np.zeros((n, sensors.m))
    fe, fe_fl, fe_fc = np.zeros(n), np.zeros(n), np.zeros(n)
    lv = np.asarray(settings.levels)
    qs = np.concatenate([0.5 - lv / 2, 0.5 + lv / 2])
    pred_q = np.zeros((n, len(lv), 2, sensors.m))
    ur_q = np.zeros((n, len(lv), 2))
    true_fields = truth.field
    fmean = true_fields.mean(axis=0) if field_mean is None else field_mean
    mask = rom.encoder.mask
    t_start = time.perf_counter()

    def predict_obs(xn: np.ndarray) -> np.ndarray:
        cols = []
        if sensors.use_y:
            cols.append(rom.y_of(xn)[:, None])
        if pidx:
            cols.append(probe_op.predict(xn)[:, pidx])
        return np.hstack(cols).T  # (m, N)

    for k in range(n):
        # ---- forecast
        with torch.no_grad():
            x, (h, c) = dyn.step(x, torch.tensor(ur, dtype=torch.float32), (h, c))
        ur = np.clip(ur * (1.0 + settings.ur_jitter * rng.standard_normal(N)), lo, hi)
        xn = x.numpy().astype(np.float64)
        HX = predict_obs(xn)
        samples = HX + rng.standard_normal(HX.shape) * sd[:, None]
        pred_lo[k], pred_hi[k] = np.quantile(samples, [q_lo, q_hi], axis=1)
        pq = np.quantile(samples, qs, axis=1)  # (2 L, m)
        pred_q[k, :, 0], pred_q[k, :, 1] = pq[: len(lv)], pq[len(lv) :]
        xf_mean = xn.mean(axis=0)
        # ---- augmented state, inflation, analysis
        parts = [xn.T, (ur / ur_std_norm)[None, :]]
        if settings.hidden_update == "augmented":
            parts += [
                h.numpy().transpose(0, 2, 1).reshape(L * H, N),
                c.numpy().transpose(0, 2, 1).reshape(L * H, N),
            ]
        Z = np.vstack(parts).astype(np.float64)
        if settings.inflation_method == "multiplicative":
            Z = inflate(Z, settings.inflation)
        xz = Z[:n_x].T
        HZ = predict_obs(xz)
        Za = analysis(Z, HZ, obs[k], r, rng)
        if settings.inflation_method == "rtps":
            Za = rtps(Za, Z, settings.inflation)
        xa = Za[:n_x].T
        ur = np.clip(Za[n_x] * ur_std_norm, lo, hi)
        if settings.hidden_update == "augmented":
            ha = Za[n_x + 1 : n_x + 1 + L * H].reshape(L, H, N).transpose(0, 2, 1)
            ca = Za[n_x + 1 + L * H :].reshape(L, H, N).transpose(0, 2, 1)
            # h = o * tanh(c) lies in [-1, 1] by construction; keep the analysis there
            h = torch.tensor(np.clip(np.ascontiguousarray(ha), -1.0, 1.0), dtype=torch.float32)
            c = torch.tensor(np.ascontiguousarray(ca), dtype=torch.float32)
        x = torch.tensor(xa, dtype=torch.float32)
        # ---- record
        ya = rom.y_of(xa)
        out["ur_mean"][k] = ur.mean()
        out["ur_lo"][k], out["ur_hi"][k] = np.quantile(ur, [q_lo, q_hi])
        uq = np.quantile(ur, qs)
        ur_q[k, :, 0], ur_q[k, :, 1] = uq[: len(lv)], uq[len(lv) :]
        out["y_mean"][k] = ya.mean()
        out["y_lo"][k], out["y_hi"][k] = np.quantile(ya, [q_lo, q_hi])
        fa, _ = rom.from_x(xa.mean(axis=0)[None])
        ff, _ = rom.from_x(xf_mean[None])
        tf = true_fields[k : k + 1]
        fe[k] = relative_errors(fa, tf, mask)[0]
        fe_fl[k] = relative_errors(fa, tf, mask, fmean)[0]
        fe_fc[k] = relative_errors(ff, tf, mask)[0]
    wall = (time.perf_counter() - t_start) / n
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
        extra={"noise_std": sd.tolist(), "sensors": list(pidx), "use_y": sensors.use_y},
        **out,
    )


def open_loop(
    rom: LatentROM, truth: Series, warm: int, ur: float, field_mean: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Open-loop ROM from the first ``warm`` truth snapshots with a fixed Ur (no data after that).

    Returns arrays over all truth steps; the first ``warm`` entries are NaN.
    """
    x_true = rom.to_x(truth.field, truth.y)
    n = len(truth) - warm
    xp = rom.rollout(x_true[:warm], ur, n)
    fp, yp = rom.from_x(xp)
    mask = rom.encoder.mask
    fmean = truth.field.mean(axis=0) if field_mean is None else field_mean
    pad = np.full(warm, np.nan)
    return {
        "y": np.concatenate([pad, yp]),
        "field_err": np.concatenate([pad, relative_errors(fp, truth.field[warm:], mask)]),
        "field_err_fluct": np.concatenate(
            [pad, relative_errors(fp, truth.field[warm:], mask, fmean)]
        ),
    }
