"""E2: latent-SDE stochastic ROMs of VIV, trained by amortized VI on the training runs.

Models (latent coordinates and decoder in ``vse.sde.viv``; all share them):
- ``learned``: fully learned drift (co-rotating network) and learned diffusion;
- ``hybrid``: v2 drift (known part) + penalized learned correction, learned diffusion;
- v2: the phase-amplitude ROM in the v2 EnKF (recomputed in E0), unchanged.

Training data (training runs only): the training split (first 80 %) of the
recording of each of the 12 training runs, observed through y, the 8 wake
probes and the leading v2 POD coefficients, preceded by the settle phase of
the same run (release of the cylinder from rest into the developed wake), in
which only y is recorded (sampled from the solver-rate history every 0.3 D/U).
Ur is a known input. The correction penalty of the hybrid is chosen by the
ELBO on the validation split (last 20 % of each training recording).

State estimation from the v2 sensors (y plus probes 2 and 3, v2 noise and seeds):
- smoothing: a second encoder, trained with the model frozen on noisy sensor
  windows of the training runs, gives q(z(t)) and a static q(Ur) per window
  (prior N(6.5, 1.5^2), the v2 prior);
- filtering: the v2 EnKF with the latent SDE as forecast model and Ur as an
  augmented random walk (``vse.sde.filtering``), tuned like v2 on the stitched
  training step and scored by the v2 metrics on T1 to T3.
Forecasts: from the smoothed state at the end of the first window of a run,
the SDE is integrated with the true Ur (as in the v2 E1 protocol); v2 is run
on the same protocol (warm-up of the same length).
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch import nn

from vdt.experiments.e2_twin import coverages, spinup_mask
from vdt.postprocess import cycles
from vdt.rom.phase_amp import PhaseAmpROM
from vdt.rom.rollout import at_horizons, relative_errors
from vdt.twin.pa_twin import stitch
from vdt.twin.sensors import SensorSet, noise_std, observe
from vse import io
from vse.experiments.common import Context, fork_map, log, read_json, write_json
from vse.experiments.e0_validate import v2_rom
from vse.sde import amortized_vi as avi
from vse.sde import viv
from vse.sde.calibration import coverage
from vse.sde.filtering import FilterSettings, LatentModel, run_filter
from vse.sde.latent import Diffusion, marginals
from vse.sde.smoothing import simulate, smooth
from vse.twin.scenarios import default_sensors, evaluate_scenarios, truth_seed

MODELS = ("learned", "hybrid")
TRAIN_NOISE_SEED = 515_000  # sensor noise of the training windows (disjoint from truth seeds)


# ---------------------------------------------------------------------- data
def run_arrays(ctx: Context, rom: PhaseAmpROM, label: str, K: int) -> dict[str, Any]:
    """Settle phase (y only) followed by the recording, on the 0.3 D/U grid.

    Channels: [y, 8 probes, K POD coefficients]. Returns Y (n, 1 + 8 + K), mask,
    index of the first recorded snapshot, index of the validation split, Ur, dt.
    """
    s = ctx.series(label)
    d = io.load_run_data(ctx.data, label)
    dt = s.dt
    ur = float(s.ur[0])
    k = np.round(d.t / dt)
    keep = np.isclose(d.t, k * dt, atol=1e-6) & (d.t < s.ts[0] - 1e-6)
    ts_settle, y_settle = d.t[keep], d.y[keep]
    _, idx = np.unique(np.round(ts_settle / dt).astype(int), return_index=True)
    ts_settle, y_settle = ts_settle[idx], y_settle[idx]
    f = float(rom.freq(np.array([ur]))[0])
    pod = rom.pod.encode(rom.to_scaled(s.field, f))[:, :K]
    n_s, n_r = len(ts_settle), len(s)
    P = s.probes.shape[1]
    Y = np.zeros((n_s + n_r, 1 + P + K), dtype=np.float32)
    M = np.zeros_like(Y)
    Y[:n_s, 0], M[:n_s, 0] = y_settle, 1.0
    Y[n_s:, 0], Y[n_s:, 1 : 1 + P], Y[n_s:, 1 + P :] = s.y, s.probes, pod
    M[n_s:] = 1.0
    n_tr = round(n_r * (1.0 - ctx.v2.rom.val_fraction))
    return {
        "Y": Y,
        "M": M,
        "i_rec": n_s,
        "i_val": n_s + n_tr,
        "ur": ur,
        "dt": dt,
        "probe_rms": s.probes.std(axis=0),
    }


def windows(Y: np.ndarray, M: np.ndarray, a: int, b: int, n_t: int, stride: int):
    starts = list(range(a, b - n_t + 1, stride))
    return np.stack([Y[i : i + n_t] for i in starts]), np.stack([M[i : i + n_t] for i in starts])


class UWrap(nn.Module):
    """Adapter from the VI code's u (..., 1) to the VIV modules' Ur (...,).

    ``normalized``: u is the latent normalized Ur (Ur = mean + std u)."""

    def __init__(
        self, inner: nn.Module, normalized: bool, mean: float, std: float, method: str = "forward"
    ):
        super().__init__()
        self.inner, self.normalized, self.mean, self.std, self.method = (
            inner,
            normalized,
            mean,
            std,
            method,
        )

    def ur(self, u: torch.Tensor) -> torch.Tensor:
        return self.mean + self.std * u[..., 0] if self.normalized else u[..., 0]

    def forward(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return getattr(self.inner, self.method)(z, self.ur(u))


class VIVModel(nn.Module):
    """Latent SDE for VIV: decoder (v2 tables + residual map), drift, diffusion, channel noise."""

    def __init__(self, ctx: Context, rom: PhaseAmpROM, mode: str, init_sd: np.ndarray):
        super().__init__()
        c = ctx.cfg.sde
        self.tables = viv.PATables(rom, c.n_pod_obs)
        self.decoder = viv.VIVDecoder(self.tables)
        kappa = -np.log(ctx.v2.twin_v2.alpha_rho) / ctx.v2.protocol.sample_interval
        pr = ctx.v2.twin
        self.drift = viv.VIVDrift(
            mode, self.tables, float(kappa), c.width, c.depth, pr.ur_prior_mean, pr.ur_prior_std
        )
        self.diffusion = Diffusion(viv.D_LATENT, c.diffusion_init)
        self.log_obs_sd = nn.Parameter(torch.tensor(np.log(init_sd), dtype=torch.float32))
        self.floor = c.obs_sd_floor

    def obs_sd(self) -> torch.Tensor:
        return self.floor + torch.exp(self.log_obs_sd)


def n_coef(ctx: Context) -> int:
    c = ctx.cfg.sde
    return (c.window - 1) // c.knot_every + 3


def t_window(ctx: Context, dt: float) -> tuple[torch.Tensor, float]:
    n_t = ctx.cfg.sde.window
    T = (n_t - 1) * dt
    return torch.linspace(0, T, n_t), T


def fit_settings(d: dict, seed: int, penalty: float = 0.0) -> avi.FitSettings:
    return avi.FitSettings(
        iters=d["iters"],
        batch=d["batch"],
        lr=d["lr"],
        lr_final=d["lr_final"],
        weight_decay=d["weight_decay"],
        kl_warmup=d["kl_warmup"],
        penalty=penalty,
        seed=seed,
        log_every=500,
    )


def train_model(
    ctx: Context, rom, data, mode: str, penalty: float
) -> tuple[VIVModel, nn.Module, dict]:
    """Model + full-channel encoder trained by amortized VI on the training windows."""
    c = ctx.cfg.sde
    torch.manual_seed(ctx.cfg.seed)
    tr = [windows(d["Y"], d["M"], 0, d["i_val"], c.window, c.stride) for d in data]
    Y = torch.tensor(np.concatenate([w[0] for w in tr]))
    M = torch.tensor(np.concatenate([w[1] for w in tr]))
    U = torch.tensor(
        np.concatenate([np.full((len(w[0]), 1), d["ur"]) for w, d in zip(tr, data, strict=True)]),
        dtype=torch.float32,
    )
    Yall = np.concatenate([d["Y"][d["i_rec"] :] for d in data])
    init_sd = np.maximum(0.05 * Yall.std(axis=0), c.obs_sd_floor)
    model = VIVModel(ctx, rom, mode, init_sd)
    enc = avi.Encoder(
        Y.shape[-1], viv.D_LATENT, c.window, n_coef(ctx), c.encoder_hidden, init_log_s=-2.0
    )
    t_obs, T = t_window(ctx, data[0]["dt"])
    drift = UWrap(model.drift, False, 0, 1)
    dec = UWrap(model.decoder, False, 0, 1)
    pen = UWrap(model.drift, False, 0, 1, "penalty") if mode == "hybrid" else None
    est = avi.ELBOSettings(n_mc=c.n_mc, n_tau=c.n_tau, s0=c.s0)
    t0 = time.time()
    hist = avi.fit(
        enc,
        drift,
        model.diffusion,
        dec,
        model.obs_sd,
        Y,
        M,
        U,
        t_obs,
        T,
        est,
        fit_settings(c.fit, ctx.cfg.seed, penalty),
        extra_params=[model.decoder.R, model.log_obs_sd],
        penalty_fn=pen,
        log=lambda s: log.info("E2 %s pen=%g %s", mode, penalty, s),
    )
    info = {"seconds": time.time() - t0, "history": hist, "n_windows": len(Y)}
    # validation ELBO per observation (last 20 % of each training recording)
    va = [windows(d["Y"], d["M"], d["i_val"], len(d["Y"]), c.window, c.window // 2) for d in data]
    Yv = torch.tensor(np.concatenate([w[0] for w in va]))
    Mv = torch.tensor(np.concatenate([w[1] for w in va]))
    Uv = torch.tensor(
        np.concatenate([np.full((len(w[0]), 1), d["ur"]) for w, d in zip(va, data, strict=True)]),
        dtype=torch.float32,
    )
    torch.manual_seed(ctx.cfg.seed + 1)
    with torch.no_grad():
        cm, cr, _ = enc(Yv, Mv)
        terms = avi.elbo(
            drift,
            model.diffusion(),
            dec,
            model.obs_sd(),
            cm,
            cr,
            Yv,
            Mv,
            t_obs,
            T,
            Uv,
            avi.ELBOSettings(n_mc=8, n_tau=128, s0=c.s0),
        )
    info["val_elbo_per_obs"] = float(terms["elbo"].sum() / Mv.sum())
    info["val_loglik_per_obs"] = float(terms["loglik"].sum() / Mv.sum())
    return model, enc, info


def sensor_cols(ctx: Context) -> list[int]:
    return [0] + [1 + k for k in ctx.cfg.sde.sensors_default]


def train_sparse_encoder(ctx: Context, model: VIVModel, data) -> avi.Encoder:
    """Encoder q(z, Ur | y and two noisy probes), trained with the model frozen."""
    c = ctx.cfg.sde
    cols = sensor_cols(ctx)
    for p in model.parameters():
        p.requires_grad_(False)
    repr_sd = model.obs_sd().detach().numpy()[cols]
    Ys, Ms, SD = [], [], []
    for j, d in enumerate(data):
        Y = d["Y"][:, cols].copy()
        M = d["M"][:, cols].copy()
        sens = SensorSet(probes=tuple(range(len(cols) - 1)), use_y=True)
        rec = slice(d["i_rec"], len(Y))
        sd = noise_std(Y[rec, 1:], sens, ctx.v2.twin.sigma_y, ctx.v2.twin.sigma_p_frac)
        Y = observe(Y[:, 0], Y[:, 1:], sens, sd, TRAIN_NOISE_SEED + j).astype(np.float32)
        tot = np.sqrt(sd**2 + repr_sd**2).astype(np.float32)
        w_y, w_m = windows(Y, M, 0, d["i_val"], c.window, c.stride)
        Ys.append(w_y), Ms.append(w_m), SD.append(np.broadcast_to(tot, (len(w_y), 1, len(cols))))
    Y = torch.tensor(np.concatenate(Ys))
    M = torch.tensor(np.concatenate(Ms))
    SDt = torch.tensor(np.concatenate(SD))
    pr = ctx.v2.twin
    enc = avi.Encoder(
        len(cols),
        viv.D_LATENT,
        c.window,
        n_coef(ctx),
        c.encoder_hidden,
        static=True,
        init_log_s=-2.0,
    )
    t_obs, T = t_window(ctx, data[0]["dt"])
    drift = UWrap(model.drift, True, pr.ur_prior_mean, pr.ur_prior_std)
    full_dec = UWrap(model.decoder, True, pr.ur_prior_mean, pr.ur_prior_std)

    def dec(z, u):
        return full_dec(z, u)[..., cols]

    est = avi.ELBOSettings(n_mc=c.n_mc, n_tau=c.n_tau, s0=c.s0, u_prior=(0.0, 1.0))
    avi.fit(
        enc,
        drift,
        model.diffusion,
        dec,
        lambda: SDt,
        Y,
        M,
        None,
        t_obs,
        T,
        est,
        fit_settings(c.encoder_fit, ctx.cfg.seed + 2),
        log=lambda s: log.info("E2 sparse encoder %s", s),
    )
    return enc


# ---------------------------------------------------------------------- evaluation helpers
def sensor_record(ctx: Context, s, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """v2 readings (y and probes 2, 3; v2 noise and seeding) and their noise std."""
    sens = default_sensors(ctx.v2)
    sd = noise_std(s.probes, sens, ctx.v2.twin.sigma_y, ctx.v2.twin.sigma_p_frac)
    return observe(s.y, s.probes, sens, sd, seed + 1_000_003), sd


def smooth_case(ctx: Context, model: VIVModel, enc, s, seed: int, S: int = 50) -> dict[str, Any]:
    """Windowed smoothing of one run from the v2 sensors; y, probes and Ur summaries."""
    c = ctx.cfg.sde
    pr = ctx.v2.twin
    obs, sd = sensor_record(ctx, s, seed)
    _, T = t_window(ctx, s.dt)
    sm = smooth(enc, obs.astype(np.float32), np.ones_like(obs, dtype=np.float32), c.window, T)
    rng = np.random.default_rng(seed)
    n = len(s)
    zs = sm["mean"][None] + sm["std"][None] * rng.standard_normal((S, n, viv.D_LATENT))
    u = sm["u_mean"][None] + sm["u_std"][None] * rng.standard_normal((S, n))
    ur = pr.ur_prior_mean + pr.ur_prior_std * u
    cols = sensor_cols(ctx)
    with torch.no_grad():
        yh = model.decoder(
            torch.tensor(zs, dtype=torch.float32), torch.tensor(ur, dtype=torch.float32)
        )
    yh = yh.numpy()[..., cols]
    tot = np.sqrt(sd**2 + model.obs_sd().detach().numpy()[cols] ** 2)
    pred = yh + rng.standard_normal(yh.shape) * tot
    lo, hi = np.quantile(pred, [0.05, 0.95], axis=0)
    ur_m = pr.ur_prior_mean + pr.ur_prior_std * sm["u_mean"]
    ur_s = pr.ur_prior_std * sm["u_std"]
    return {
        "y_rmse": float(np.sqrt(np.mean((yh[..., 0].mean(0) - s.y) ** 2))),
        "cov_y": coverage(obs[:, 0], lo[:, 0], hi[:, 0]),
        "cov_probes": float(
            np.mean([coverage(obs[:, j], lo[:, j], hi[:, j]) for j in range(1, obs.shape[1])])
        ),
        "ur_err": float(np.mean(np.abs(ur_m - s.ur) / s.ur)),
        "cov_ur": coverage(s.ur, ur_m - 1.645 * ur_s, ur_m + 1.645 * ur_s),
        "ur_mean": ur_m,
        "y_mean": yh[..., 0].mean(0),
        "y_lo": lo[:, 0],
        "y_hi": hi[:, 0],
        "latent_mean": sm["mean"],
        "latent_std": sm["std"],
    }


def cycle_amplitudes(ts: np.ndarray, y: np.ndarray) -> np.ndarray:
    c = cycles(ts, y, level=float(np.mean(y)))
    return np.asarray(c.amplitude)


def envelope_error(ts: np.ndarray, y_pred: np.ndarray, y_true: np.ndarray, n_cycles: int) -> float:
    """mean_c |A_pred(c) - A_true(c)| / mean_c A_true(c) over the first n_cycles cycles."""
    a_t, a_p = cycle_amplitudes(ts, y_true)[:n_cycles], cycle_amplitudes(ts, y_pred)[:n_cycles]
    k = min(len(a_t), len(a_p))
    if k == 0:
        return float("nan")
    return float(np.mean(np.abs(a_p[:k] - a_t[:k])) / np.mean(a_t[:k]))


def forecast_case(
    ctx: Context, model: VIVModel, enc, rom: PhaseAmpROM, s, seed: int
) -> dict[str, Any]:
    """Smooth the first window from the v2 sensors, then forecast with the true Ur."""
    c = ctx.cfg.sde
    W = c.window
    obs, _ = sensor_record(ctx, s, seed)
    _t_obs, T = t_window(ctx, s.dt)
    with torch.no_grad():
        cm, cr, _ = enc(
            torch.tensor(obs[None, :W], dtype=torch.float32), torch.ones(1, W, obs.shape[1])
        )
        m, _, r, _ = marginals(cm, cr, torch.tensor([[T]]), T)
    S = c.forecast_samples
    gen = torch.Generator().manual_seed(seed)
    z0 = m[0, 0] + torch.exp(r[0, 0]) * torch.randn(S, viv.D_LATENT, generator=gen)
    n = len(s) - W
    ur = torch.full((S,), float(s.ur[0]))
    paths = simulate(
        lambda z, u: model.drift(z, u), model.diffusion().detach(), z0, ur, s.dt, n, c.substeps, gen
    )[1:]  # (n, S, d)
    Zp = paths.numpy()
    with torch.no_grad():
        yp = model.decoder(paths, ur.expand(n, S)).numpy()[..., 0]  # (n, S)
    R = model.decoder.R.detach().numpy()
    true = s.field[W:]
    mask = rom.pod.mask
    fp = np.stack([viv.field_from_latent(rom, R, Zp[k], ur.numpy()) for k in range(n)])
    e = relative_errors(fp, true, mask)
    H = ctx.v2.rom.horizons_cycles
    spc = s.steps_per_cycle()
    ts = s.ts[W:]
    env = [envelope_error(ts, yp[:, j], s.y[W:], ctx.v2.rom.amp_cycles) for j in range(S)]
    return {
        "field_err": at_horizons(e, spc, H),
        "envelope_err": float(np.nanmedian(env)),
        "y_rmse_10": float(np.sqrt(np.mean((yp.mean(1) - s.y[W:])[: round(10 * spc)] ** 2))),
        "y_q": np.quantile(yp, [0.05, 0.5, 0.95], axis=1),
        "amp_true": cycle_amplitudes(ts, s.y[W:]),
        "amp_samples": [cycle_amplitudes(ts, yp[:, j]) for j in range(min(S, 20))],
    }


def v2_forecast_case(ctx: Context, rom: PhaseAmpROM, s) -> dict[str, Any]:
    """v2 phase-amplitude rollout on the same protocol (warm-up of the same length)."""
    from vdt.experiments.e1_v2 import pa_rollout

    W = ctx.cfg.sde.window
    ro = pa_rollout(rom, s, W)
    e = relative_errors(ro.field_pred, ro.field_true, rom.pod.mask)
    ts = s.ts[W:]
    return {
        "field_err": at_horizons(e, s.steps_per_cycle(), ctx.v2.rom.horizons_cycles),
        "envelope_err": envelope_error(ts, ro.y_pred, s.y[W:], ctx.v2.rom.amp_cycles),
        "y_pred": ro.y_pred,
        "amp_pred": cycle_amplitudes(ts, ro.y_pred),
    }


# ---------------------------------------------------------------------- filter
def latent_filter_model(ctx: Context, model: VIVModel) -> LatentModel:
    cols = [0] + [1 + k for k in range(model.tables.P)]

    def obs(z: torch.Tensor, ur: torch.Tensor) -> torch.Tensor:
        return model.decoder(z, ur)[..., cols]

    def init(N: int, rng: np.random.Generator) -> np.ndarray:
        phi = rng.uniform(-np.pi, np.pi, N)
        aw, ay = rng.normal(1.0, 0.1, N), rng.normal(1.0, 0.1, N)
        return np.column_stack(
            [
                aw * np.cos(phi),
                aw * np.sin(phi),
                ay * np.cos(phi),
                ay * np.sin(phi),
                np.zeros(N),
                np.zeros(N),
            ]
        )

    return LatentModel(
        drift=lambda z, u: model.drift(z, u),
        sigma=model.diffusion().detach(),
        observe=obs,
        repr_sd=model.obs_sd().detach().numpy()[cols],
        init=init,
    )


def filter_settings(ctx: Context, urs: list[float], q: float, a: float) -> FilterSettings:
    tw = ctx.v2.twin
    f = ctx.cfg.sde.filter
    return FilterSettings(
        ensemble=f.ensemble,
        rtps=a,
        ur_noise=q,
        ur_prior_mean=tw.ur_prior_mean,
        ur_prior_std=tw.ur_prior_std,
        ur_bounds=(min(urs), max(urs)),
        sigma_y=tw.sigma_y,
        sigma_p_frac=tw.sigma_p_frac,
        interval=tw.interval,
        substeps=ctx.cfg.sde.substeps,
        levels=tuple(tw.coverage_levels),
    )


def tune_filter(ctx: Context, lm: LatentModel, urs: list[float]) -> dict[str, Any]:
    """v2 tuning protocol: stitched training step (Ur 3.0 then 5.4), v2 selection rule."""
    v2 = ctx.v2
    by_ur = {round(float(s.ur[0]), 4): s for s in ctx.train()}
    a, b = (by_ur[round(u, 4)] for u in v2.twin_v2.tuning_runs)
    sc = stitch(a, b)
    sens = default_sensors(v2)
    f = ctx.cfg.sde.filter

    def one(job: tuple[float, float, int]) -> tuple[float, float]:
        q, al, i = job
        o = run_filter(lm, sc, sens, filter_settings(ctx, urs, q, al), v2.seed + 7919 * i + 29)
        m = spinup_mask(o, a.period, v2.twin.spinup_cycles)
        after = np.arange(len(o.ts)) >= len(a)
        err = float(np.mean(np.abs(o.ur_mean[after] - o.ur_true[after]) / o.ur_true[after]))
        return coverages(o, m, sens)["y"], err

    grid = [(q, al) for q in f.ur_noise_grid for al in f.rtps_grid]
    jobs = [(q, al, i) for q, al in grid for i in range(f.tuning_seeds)]
    res = dict(zip(jobs, fork_map(one, jobs, int(ctx.cfg.compute.threads)), strict=True))
    rows = []
    for q, al in grid:
        r = [res[(q, al, i)] for i in range(f.tuning_seeds)]
        rows.append(
            {
                "ur_noise": q,
                "rtps": al,
                "cov_y": float(np.mean([x[0] for x in r])),
                "ur_err_after": float(np.mean([x[1] for x in r])),
            }
        )
        log.info("E2 filter tuning %s", rows[-1])
    tg = ctx.cfg.targets
    ok = [r for r in rows if tg.e2_cov_y_lo <= r["cov_y"] <= tg.e2_cov_y_hi]
    best = (
        min(ok, key=lambda r: r["ur_err_after"])
        if ok
        else min(rows, key=lambda r: r["ur_err_after"] + abs(r["cov_y"] - v2.twin.interval))
    )
    return {"rows": rows, "chosen": best}


def field_hook_for(rom: PhaseAmpROM, R: np.ndarray):
    def hook(Z: np.ndarray, ur: np.ndarray, k: int):
        if k < 0:
            return None, None  # no forecast-field error (cost)
        return viv.field_from_latent(rom, R, Z, ur), None

    return hook


# ---------------------------------------------------------------------- driver
def model_path(ctx: Context, mode: str, penalty: float) -> Any:
    return ctx.cache_dir / f"e2_{mode}_pen{penalty:g}.pt"


def get_model(ctx: Context, rom, data, mode: str, penalty: float):
    p = model_path(ctx, mode, penalty)
    if p.exists():
        blob = torch.load(p, weights_only=False)
        model = VIVModel(ctx, rom, mode, np.ones(blob["d_obs"]))
        model.load_state_dict(blob["model"])
        enc = avi.Encoder(
            blob["d_obs"], viv.D_LATENT, ctx.cfg.sde.window, n_coef(ctx), ctx.cfg.sde.encoder_hidden
        )
        enc.load_state_dict(blob["enc"])
        return model, enc, blob["info"]
    model, enc, info = train_model(ctx, rom, data, mode, penalty)
    torch.save(
        {
            "model": model.state_dict(),
            "enc": enc.state_dict(),
            "info": info,
            "d_obs": data[0]["Y"].shape[1],
        },
        p,
    )
    return model, enc, info


def run(ctx: Context) -> dict[str, Any]:
    c = ctx.cfg.sde
    t_all = time.time()
    rom, train = v2_rom(ctx, "v2_12ur")
    urs = [float(s.ur[0]) for s in train]
    data = [run_arrays(ctx, rom, lab, c.n_pod_obs) for lab in ctx.groups.train]
    res: dict[str, Any] = {"train_ur": urs, "n_settle": [d["i_rec"] for d in data]}
    # ---- training and penalty selection (training data only)
    workers = int(ctx.cfg.compute.threads)
    todo = [("hybrid", float(p)) for p in c.penalty_grid] + [("learned", 0.0)]
    todo = [j for j in todo if not model_path(ctx, *j).exists()]
    # each worker trains one model and writes it to the cache (explicit seeds)
    fork_map(lambda j: get_model(ctx, rom, data, *j)[2]["seconds"], todo, workers)
    sel = []
    for pen in c.penalty_grid:
        _, _, info = get_model(ctx, rom, data, "hybrid", pen)
        sel.append(
            {
                "penalty": pen,
                "val_elbo_per_obs": info["val_elbo_per_obs"],
                "seconds": info["seconds"],
            }
        )
    best_pen = max(sel, key=lambda r: r["val_elbo_per_obs"])["penalty"]
    res["penalty_selection"] = {"rows": sel, "chosen": best_pen}
    models = {
        "hybrid": get_model(ctx, rom, data, "hybrid", best_pen),
        "learned": get_model(ctx, rom, data, "learned", 0.0),
    }
    res["training"] = {
        k: {
            kk: v[2][kk]
            for kk in ("seconds", "val_elbo_per_obs", "val_loglik_per_obs", "n_windows")
        }
        for k, v in models.items()
    }
    base = read_json(ctx.results / "v2_baseline_v2_12ur.json")
    cases = list(ctx.groups.interp)
    truths = {n: ctx.series(n) for n in ("T1", "T2", "T3")}
    series_out: dict[str, np.ndarray] = {}
    pens = {"hybrid": best_pen, "learned": 0.0}

    def enc_file(name: str) -> Any:
        return ctx.cache_dir / f"e2_{name}_pen{pens[name]:g}_sparse_encoder.pt"

    def train_enc(name: str) -> None:
        if not enc_file(name).exists():
            torch.save(
                train_sparse_encoder(ctx, models[name][0], data).state_dict(), enc_file(name)
            )

    fork_map(train_enc, list(models), workers)  # sparse-sensor encoders, one per worker
    for name, (model, _, _) in models.items():
        t0 = time.time()
        enc_path = enc_file(name)
        if enc_path.exists():
            enc = avi.Encoder(
                len(sensor_cols(ctx)),
                viv.D_LATENT,
                c.window,
                n_coef(ctx),
                c.encoder_hidden,
                static=True,
            )
            enc.load_state_dict(torch.load(enc_path))
            for p in model.parameters():
                p.requires_grad_(False)
        else:
            enc = train_sparse_encoder(ctx, model, data)
            torch.save(enc.state_dict(), enc_path)
        r: dict[str, Any] = {
            "sigma": model.diffusion().detach().numpy().tolist(),
            "obs_sd": model.obs_sd().detach().numpy().tolist(),
        }
        # smoothing on the unseen-Ur runs and T1 to T3
        sm_rows = []
        for lab in dict.fromkeys([*cases, *truths]):
            s = ctx.series(lab)
            per = fork_map(
                lambda i, s=s, enc=enc, model=model: smooth_case(
                    ctx, model, enc, s, truth_seed(ctx.v2, i)
                ),
                list(range(ctx.v2.twin.seeds)),
                workers,
            )
            sm_rows.append(
                {
                    "label": lab,
                    "ur": float(s.ur[0]),
                    **{
                        k: float(np.median([p[k] for p in per]))
                        for k in ("y_rmse", "cov_y", "cov_probes", "ur_err", "cov_ur")
                    },
                }
            )
            if lab in ("T2", "T3", "interp_ur4.60", "interp_ur7.80"):
                for k in ("ur_mean", "y_mean", "y_lo", "y_hi"):
                    series_out[f"{name}_smooth_{lab}_{k}"] = per[0][k]
        r["smoothing"] = sm_rows
        # forecasts (true Ur, as in the v2 E1 protocol)
        fc = []
        for lab in cases:
            s = ctx.series(lab)
            per = fork_map(
                lambda i, s=s, enc=enc, model=model: forecast_case(
                    ctx, model, enc, rom, s, truth_seed(ctx.v2, i)
                ),
                list(range(5)),
                workers,
            )
            fc.append(
                {
                    "label": lab,
                    "ur": float(s.ur[0]),
                    "envelope_err": float(np.median([p["envelope_err"] for p in per])),
                    "field_err": {
                        h: float(np.median([p["field_err"][h] for p in per]))
                        for h in per[0]["field_err"]
                    },
                    "y_rmse_10": float(np.median([p["y_rmse_10"] for p in per])),
                }
            )
            series_out[f"{name}_fc_{lab}_y_q"] = per[0]["y_q"]
            series_out[f"{name}_fc_{lab}_amp_true"] = per[0]["amp_true"]
            for j, a in enumerate(per[0]["amp_samples"]):
                series_out[f"{name}_fc_{lab}_amp_s{j}"] = a
        r["forecast"] = fc
        # filter: tuning on the stitched training step, then T1 to T3 (v2 metrics)
        lm = latent_filter_model(ctx, model)
        tu = tune_filter(ctx, lm, urs)
        q, al = tu["chosen"]["ur_noise"], tu["chosen"]["rtps"]
        fset = filter_settings(ctx, urs, q, al)
        # fields of the latent filter are evaluated in E3 (with and without PBDW)
        ev = evaluate_scenarios(
            ctx.v2,
            truths,
            lambda s, sens, seed, lm=lm, fs=fset: run_filter(lm, s, sens, fs, seed),
            workers=workers,
        )
        outs = ev.pop("_outputs")
        for sc_name, lst in outs.items():
            o = lst[0]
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
                "field_err",
            ):
                series_out[f"{name}_filter_{sc_name}_{f}"] = getattr(o, f)
        r["filter"] = {"tuning": tu, **ev}
        r["seconds"] = time.time() - t0
        res[name] = r
        write_json(ctx.results / "e2.json", res)
    # ---- v2 on the forecast protocol
    res["v2_forecast"] = []
    for lab in cases:
        s = ctx.series(lab)
        v = v2_forecast_case(ctx, rom, s)
        res["v2_forecast"].append(
            {
                "label": lab,
                "ur": float(s.ur[0]),
                "envelope_err": v["envelope_err"],
                "field_err": v["field_err"],
            }
        )
        series_out[f"v2_fc_{lab}_y"] = v["y_pred"]
        series_out[f"v2_fc_{lab}_amp"] = v["amp_pred"]
    # ---- interpretability: correction rates on a grid (hybrid)
    res["correction"] = correction_grid(ctx, models["hybrid"][0], series_out)
    res["gates"] = gates(ctx, res, base)
    res["seconds"] = time.time() - t_all
    np.savez_compressed(ctx.results / "e2_series.npz", **series_out)
    write_json(ctx.results / "e2.json", res)
    return res


def correction_grid(ctx: Context, model: VIVModel, out: dict[str, np.ndarray]) -> dict[str, Any]:
    """Co-rotating correction rates of the hybrid against amplitude, relative phase and Ur.

    Grids: (alpha_w, alpha_y) at dphi = 0, r = 0; (dphi, Ur) at alpha_w = alpha_y = 1.
    Rates: radial (d alpha / dt) and tangential (alpha d phi / dt) of each oscillator.
    """
    a = np.linspace(0.0, 1.4, 29)
    dph = np.linspace(-np.pi, np.pi, 37)
    urs = np.array([3.0, 4.2, 4.6, 5.4, 6.25, 7.3, 7.8, 8.65, 10.0])
    with torch.no_grad():
        for ur in urs:
            A1, A2 = np.meshgrid(a, a, indexing="ij")
            z = np.zeros((*A1.shape, viv.D_LATENT))
            z[..., 0], z[..., 2] = A1, A2
            g = model.drift.net.rates(
                torch.tensor(z, dtype=torch.float32), torch.full(A1.shape, float(ur))
            )
            out[f"corr_amp_ur{ur:.2f}"] = g.numpy()
        D, U = np.meshgrid(dph, urs, indexing="ij")
        z = np.zeros((*D.shape, viv.D_LATENT))
        z[..., 0] = 1.0
        z[..., 2], z[..., 3] = np.cos(D), np.sin(D)
        g = model.drift.net.rates(
            torch.tensor(z, dtype=torch.float32), torch.tensor(U, dtype=torch.float32)
        )
        out["corr_phase"] = g.numpy()
    out["corr_axes_a"], out["corr_axes_dphi"], out["corr_axes_ur"] = a, dph, urs
    # summary: size of the correction relative to the known drift on the limit cycle
    with torch.no_grad():
        z = torch.zeros(len(urs), viv.D_LATENT)
        z[:, 0] = 1.0
        z[:, 2] = 1.0
        u = torch.tensor(urs, dtype=torch.float32)
        g = model.drift.net(z, u).norm(dim=-1)
        k = model.drift.known(z, u).norm(dim=-1)
    return {"ur": urs.tolist(), "corr_over_known_on_cycle": (g / k).numpy().tolist()}


def gates(ctx: Context, res: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    tg = ctx.cfg.targets
    h = res["hybrid"]
    f = h["filter"]
    vt = base["truth"]
    g: dict[str, Any] = {}
    v2_lag = vt["T2"]["lag_median_cycles"]
    g["T2_lag"] = {
        "value": f["T2"]["lag_median_cycles"],
        "v2": v2_lag,
        "pass": bool(f["T2"]["lag_median_cycles"] <= v2_lag),
    }
    for n in ("T1", "T2"):
        v = f[n]["coverage"]["y"]
        g[f"{n}_cov_y"] = {
            "value": v,
            "v2": vt[n]["coverage"]["y"],
            "target": [tg.e2_cov_y_lo, tg.e2_cov_y_hi],
            "pass": bool(tg.e2_cov_y_lo <= v <= tg.e2_cov_y_hi),
        }
    v2_env = {r["label"]: r["envelope_err"] for r in res["v2_forecast"]}
    hy_env = {r["label"]: r["envelope_err"] for r in h["forecast"]}
    for lab in ("interp_ur4.60", "interp_ur7.80"):
        g[f"envelope_{lab}"] = {
            "value": hy_env[lab],
            "v2": v2_env[lab],
            "pass": bool(hy_env[lab] < v2_env[lab]),
        }
    g["T3_ur_err"] = {
        "value": f["T3"]["ur_track_err_median"],
        "v2": vt["T3"]["ur_track_err_median"],
        "pass": bool(f["T3"]["ur_track_err_median"] < vt["T3"]["ur_track_err_median"]),
        "note": "reported; improvement on v2 only",
    }
    return g


__all__ = ["replace", "run"]
