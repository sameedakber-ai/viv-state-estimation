"""E4: identifiability of Ur against Ur for several sensor sets (analytical, no gate).

Model: the v2 phase-amplitude ROM (12 training values) at a constant Ur, over
a window of ``window_cycles`` cycles sampled every 0.3 D/U. Parameters
theta = (Ur, phi0, alpha) (reduced velocity, initial phase, amplitude factor);
phi0 and alpha are nuisance parameters. Readings: Gaussian, independent, with
variance = sensor noise^2 + representation error^2 (v2 definitions: y noise
0.01 D, probe noise 5 % of the probe RMS, field sensors 5 % of the sensor
RMS; representation errors: the v2 periodic-fit residuals for y and probes,
the E1 epsilon / sqrt(N) spread uniformly for field sensors). Fisher information

    F = sum_t J_t^T Sigma^(-1) J_t,   J_t = d h(theta, t) / d theta  (central differences),

and the Cramer-Rao bound on the standard deviation of an unbiased estimate of
Ur with the nuisance parameters unknown: sd(Ur) >= sqrt((F^-1)_{Ur,Ur}).
Reported relative to Ur, against Ur, for: y alone; y + probes 2, 3 (v2
default); the 8 wake probes; 8 greedy field sensors (E1); y + 8 greedy.
Also reported: the posterior width of Ur from the hybrid latent-SDE smoother
on the runs below and inside lock-in (E2, empirical).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vse.experiments.common import Context, read_json, write_json
from vse.experiments.e0_validate import v2_rom
from vse.pbdw import sensors


def signals(
    rom, est_L, S, phi: np.ndarray, ur: float, alpha: float, want_field: bool
) -> np.ndarray:
    """(n_t, 1 + P [+ m]) readings: y, probes and optionally field sensors."""
    u = np.full(len(phi), ur)
    a = np.full(len(phi), alpha)
    y, p = rom.signals(phi, u, a)
    cols = [y[:, None], p]
    if want_field:
        f, _ = rom.fields(phi, u, a)
        cols.append(np.asarray(est_L @ S.to_vec(f).T).T)
    return np.hstack(cols)


def run(ctx: Context) -> dict[str, Any]:
    c = ctx.cfg.e4
    rom, _ = v2_rom(ctx, "v2_12ur")
    S = ctx.space
    e1 = read_json(ctx.results / "e1.json")
    ch = e1["tuning"]["greedy"]["8"]["chosen"]
    centres = np.asarray(e1["greedy_points"][str(ch["n"])])[:8]
    L = sensors.functionals(S, centres, ctx.cfg.pbdw.sensor_sigma, ctx.cfg.pbdw.sensor_cutoff)
    eps_field = e1["eps"][str(ch["n"])] / np.sqrt(
        S.n * S.dx * S.dy
    )  # rms background error per point
    tw = ctx.v2.twin
    dt = ctx.v2.protocol.sample_interval
    P = rom.cp.shape[1]
    configs = {
        "y": [0],
        "y+probes23": [0, 1 + 2, 1 + 3],
        "probes8": list(range(1, 1 + P)),
        "field8": list(range(1 + P, 1 + P + 8)),
        "y+field8": [0, *range(1 + P, 1 + P + 8)],
    }
    rows = []
    h = c.fd_step
    for ur in c.ur_grid:
        f = float(rom.freq(np.array([ur]))[0])
        n_t = round(c.window_cycles / (f * dt))
        t = np.arange(n_t) * dt
        phi0, alpha = 0.3, 1.0

        def H(u: float, p0: float, a: float, t: np.ndarray = t) -> np.ndarray:
            fu = float(rom.freq(np.array([u]))[0])
            return signals(rom, L, S, p0 + 2 * np.pi * fu * t, u, a, True)

        base = H(ur, phi0, alpha)
        J = np.stack(
            [
                (H(ur + h, phi0, alpha) - H(ur - h, phi0, alpha)) / (2 * h),
                (H(ur, phi0 + h, alpha) - H(ur, phi0 - h, alpha)) / (2 * h),
                (H(ur, phi0, alpha + h) - H(ur, phi0, alpha - h)) / (2 * h),
            ],
            axis=-1,
        )  # (n_t, channels, 3)
        rms = base.std(axis=0)
        noise = np.concatenate(
            [[tw.sigma_y], tw.sigma_p_frac * rms[1 : 1 + P], ctx.cfg.pbdw.noise_frac * rms[1 + P :]]
        )
        rep = np.concatenate([[rom.resid_y], rom.resid_p, np.full(8, eps_field)])
        var = noise**2 + rep**2
        row: dict[str, Any] = {
            "ur": ur,
            "f": f,
            "A_y": float(np.hypot(*rom._lerp(rom.cy, np.array([ur]))[0, 1:3])),
        }
        for name, cols in configs.items():
            Jc = J[:, cols]
            F = np.einsum("tci,c,tcj->ij", Jc, 1.0 / var[cols], Jc)
            try:
                sd = float(np.sqrt(np.linalg.inv(F)[0, 0]))
            except np.linalg.LinAlgError:
                sd = float("inf")
            row[f"crlb_rel_{name}"] = sd / ur
            row[f"fisher_ur_{name}"] = float(F[0, 0])
        rows.append(row)
    out: dict[str, Any] = {"rows": rows, "configs": list(configs), "window_cycles": c.window_cycles}
    # empirical posterior width from the E2 hybrid smoother (median over seeds), if available
    e2p = ctx.results / "e2.json"
    if e2p.exists():
        e2 = read_json(e2p)
        out["smoother_ur"] = [
            {k: r[k] for k in ("label", "ur", "ur_err", "cov_ur")}
            for r in e2["hybrid"]["smoothing"]
        ]
    write_json(ctx.results / "e4.json", out)
    return out
