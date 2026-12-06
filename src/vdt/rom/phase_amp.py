"""Phase-amplitude ROM: periodic shapes in a phase, smooth in Ur through Gaussian processes.

VIV near lock-in, and the wake behind the cylinder, are close to a limit cycle.
Every signal s (each POD coefficient of the field, y and each wake probe) is
modelled as a Fourier series in a phase phi,

    s(phi; Ur) = c_0(Ur) + sum_{h=1..H} [ a_h(Ur) cos(h phi) + b_h(Ur) sin(h phi) ],
    dphi/dt = 2 pi f(Ur),

with the phase referenced to y (the fundamental of y is a pure sine, so
y = A sin(phi) + higher harmonics). The coefficients are fitted by least squares
per training run, where f is the measured response frequency, and then
interpolated across Ur with Gaussian processes (one per scalar for f and the y
harmonics; one multi-output GP with a shared kernel for the field and probe
coefficients). The GP predictive standard deviation tells where the
interpolation is least reliable. Predictions use tables on a fine Ur grid.

The dependence on Ur therefore lives in a few smooth scalar functions instead
of in network weights. The price: the model is strictly periodic, so it cannot
represent beating or transients (the response below lock-in, the growth after
a step).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel

from vdt.postprocess import cycles
from vdt.rom.data import Series
from vdt.rom.pod_lstm import POD


def design(phi: np.ndarray, H: int) -> np.ndarray:
    """[1, cos(phi), sin(phi), ..., cos(H phi), sin(H phi)] for phi (n,). Returns (n, 2H + 1)."""
    cols = [np.ones_like(phi)]
    for h in range(1, H + 1):
        cols += [np.cos(h * phi), np.sin(h * phi)]
    return np.column_stack(cols)


def remap_x(field: np.ndarray, x: np.ndarray, x0: float, scale: float) -> np.ndarray:
    """Streamwise remapping behind the cylinder: out(q) = field(x0 + (q - x0) scale) for q > x0.

    field: (n, ny, nx) on the grid x (nx,). Linear interpolation along x; values
    beyond the grid are held at the edge.
    """
    src = np.where(x > x0, x0 + (x - x0) * scale, x)
    i = np.clip(np.searchsorted(x, src) - 1, 0, len(x) - 2)
    w = np.clip((src - x[i]) / (x[i + 1] - x[i]), 0.0, 1.0)
    return ((1 - w) * field[..., i] + w * field[..., i + 1]).astype(np.float32)


def rotate(coef: np.ndarray, theta: float, H: int) -> np.ndarray:
    """Re-express Fourier coefficients (..., 2H + 1) in the phase phi' = phi + theta."""
    out = coef.copy()
    for h in range(1, H + 1):
        a, b = coef[..., 2 * h - 1], coef[..., 2 * h]
        c, s = np.cos(h * theta), np.sin(h * theta)
        out[..., 2 * h - 1] = a * c - b * s
        out[..., 2 * h] = a * s + b * c
    return out


def response_frequency(s: Series) -> float:
    """Mean-crossing frequency of y (of the leading signal if y is tiny), 1 / (D/U)."""
    c = cycles(s.ts, s.y, level=float(np.mean(s.y)))
    return float(1.0 / np.mean(c.period)) if len(c) >= 2 else 1.0 / s.period


@dataclass
class RunFit:
    """Fourier fit of one training run (phase referenced to y).

    Attributes:
        ur: reduced velocity; f: response frequency.
        coef_z: (r, 2H + 1) POD coefficients; coef_y: (2H + 1,); coef_p: (n_probes, 2H + 1).
        resid_y, resid_p: RMS residual of the fit for y and each probe.
        resid_field: RMS residual of the POD coefficients (field L2 units).
    """

    ur: float
    f: float
    coef_z: np.ndarray
    coef_y: np.ndarray
    coef_p: np.ndarray
    resid_y: float
    resid_p: np.ndarray
    resid_field: float


def fit_run(s: Series, z: np.ndarray, H: int, ref: int = -1) -> RunFit:
    """Least-squares Fourier fit of one run. z: (n, r) POD coefficients of s.

    The phase is referenced to y (``ref`` = -1: y = A sin(phi) + ...) or to POD
    coefficient ``ref`` (its fundamental becomes a pure sine).
    """
    f = response_frequency(s)
    phi = 2 * np.pi * f * (s.ts - s.ts[0])
    X = design(phi, H)
    pinv = np.linalg.pinv(X)
    cz, cy, cp = (pinv @ z).T, pinv @ s.y, (pinv @ s.probes).T
    c_ref = cy if ref < 0 else cz[ref]
    theta = float(np.arctan2(c_ref[1], c_ref[2]))  # reference = A sin(phi + theta) + ...
    cz, cy, cp = rotate(cz, theta, H), rotate(cy, theta, H), rotate(cp, theta, H)
    phi_r = phi + theta
    Xr = design(phi_r, H)
    return RunFit(
        ur=float(s.ur[0]),
        f=f,
        coef_z=cz,
        coef_y=cy,
        coef_p=cp,
        resid_y=float(np.sqrt(np.mean((s.y - Xr @ cy) ** 2))),
        resid_p=np.sqrt(np.mean((s.probes - Xr @ cp.T) ** 2, axis=0)),
        resid_field=float(np.sqrt(np.mean(np.sum((z - Xr @ cz.T) ** 2, axis=1)))),
    )


def to_polar(c: np.ndarray, H: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(..., 2H + 1) Fourier coefficients -> mean (...,), magnitude (..., H), angle (..., H).

    a cos(h phi) + b sin(h phi) = m sin(h phi + angle) with a = m sin(angle), b = m cos(angle).
    """
    a, b = c[..., 1::2], c[..., 2::2]
    return c[..., 0], np.hypot(a, b), np.arctan2(a, b)


def from_polar(c0: np.ndarray, m: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Inverse of :func:`to_polar`."""
    out = np.empty((*c0.shape, 1 + 2 * m.shape[-1]))
    out[..., 0] = c0
    out[..., 1::2] = m * np.sin(ang)
    out[..., 2::2] = m * np.cos(ang)
    return out


def _gp(kernel: str) -> GaussianProcessRegressor:
    """GP over Ur. ``kernel``: rbf or matern (nu = 1.5); a small fitted white-noise term."""
    base = RBF(1.0, (0.2, 20.0)) if kernel == "rbf" else Matern(1.0, (0.2, 20.0), nu=1.5)
    k = ConstantKernel(1.0, (1e-3, 1e3)) * base + WhiteKernel(1e-4, (1e-8, 1e-2))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=3, random_state=0)


@dataclass
class PhaseAmpROM:
    """Phase-amplitude ROM tabulated on a fine Ur grid.

    Attributes:
        pod: POD basis of the field. H: number of harmonics.
        grid: (G,) Ur grid; f, f_std: (G,) frequency and its GP std.
        cz, cz_std: (G, r, 2H + 1); cy, cy_std: (G, 2H + 1); cp, cp_std: (G, n_p, 2H + 1).
        train_ur: Ur of the training runs.
        resid_y, resid_p: mean RMS fit residuals over the training runs.
        name: model name.
    """

    pod: POD
    H: int
    grid: np.ndarray
    f: np.ndarray
    f_std: np.ndarray
    cz: np.ndarray
    cz_std: np.ndarray
    cy: np.ndarray
    cy_std: np.ndarray
    cp: np.ndarray
    cp_std: np.ndarray
    train_ur: np.ndarray
    resid_y: float
    resid_p: np.ndarray
    name: str = "phase_amp"
    x: np.ndarray | None = None  # streamwise grid when the coordinate is scaled by f
    x0: float = 0.5
    f_ref: float = 0.0  # 0: no scaling

    # ------------------------------------------------------------------ scaled coordinate
    def to_scaled(self, field: np.ndarray, f: float) -> np.ndarray:
        """Physical field -> field in xi = x0 + (x - x0) f / f_ref (identity if unscaled)."""
        if not self.f_ref:
            return field
        return remap_x(field, self.x, self.x0, self.f_ref / f)

    def to_physical(self, field: np.ndarray, f: float) -> np.ndarray:
        """Inverse of :meth:`to_scaled`."""
        if not self.f_ref:
            return field
        return remap_x(field, self.x, self.x0, f / self.f_ref)

    @classmethod
    def build(
        cls,
        series: list[Series],
        mask: np.ndarray,
        x: np.ndarray,
        energy: float,
        H: int,
        grid: np.ndarray,
        kernel: str = "matern",
        reference: str = "wake",
        scaled: bool = True,
        x0: float = 0.5,
    ) -> PhaseAmpROM:
        """POD (in the scaled coordinate if ``scaled``) plus :meth:`fit`.

        With scaling, each run is resampled onto xi = x0 + (x - x0) f / f_ref
        (f_ref: the highest training frequency), so that the vortex streets of
        all runs share one wavelength before POD and interpolation.
        """
        # f_ref = highest training frequency: xi <= x, so mapping a run to xi and
        # back at its own frequency is exact everywhere in the window
        f_ref = max(response_frequency(s) for s in series) if scaled else 0.0
        proto = cls.__new__(cls)
        proto.x, proto.x0, proto.f_ref = x, x0, f_ref
        mapped = [replace(s, field=proto.to_scaled(s.field, response_frequency(s))) for s in series]
        pod = POD.fit(np.concatenate([m.field for m in mapped]), mask, energy)
        rom = cls.fit(mapped, pod, H, grid, kernel, reference)
        rom.x, rom.x0, rom.f_ref = x, x0, f_ref
        return rom

    @classmethod
    def fit(
        cls,
        series: list[Series],
        pod: POD,
        H: int,
        grid: np.ndarray,
        kernel: str = "matern",
        reference: str = "wake",
    ) -> PhaseAmpROM:
        """Fit per run, then GPs across Ur, then tabulate on ``grid``.

        Each harmonic is interpolated as a magnitude and an angle (unwrapped
        across the runs, ordered by Ur), so that a phase that turns with Ur is
        not mistaken for an amplitude that vanishes. The phase is referenced to
        the POD mode with the largest mean fundamental amplitude (the wake), or
        to y if ``reference`` is "y".
        """
        order = np.argsort([float(s.ur[0]) for s in series])
        series = [series[i] for i in order]
        zs = [pod.encode(s.field) for s in series]
        ref = -1
        if reference == "wake":
            amp = np.zeros(pod.r)
            for s, z in zip(series, zs, strict=True):
                ft0 = fit_run(s, z, 1)
                amp += np.hypot(ft0.coef_z[:, 1], ft0.coef_z[:, 2])
            ref = int(np.argmax(amp))
        fits = [fit_run(s, z, H, ref) for s, z in zip(series, zs, strict=True)]
        ur = np.array([[ft.ur] for ft in fits])
        g = grid[:, None]
        r, _P = pod.r, fits[0].coef_p.shape[0]
        # all signals stacked: POD coefficients, y, probes -> (runs, r + 1 + P, 2H + 1)
        C = np.stack([np.vstack([ft.coef_z, ft.coef_y[None], ft.coef_p]) for ft in fits])
        c0, mag, ang = to_polar(C, H)
        ang = np.unwrap(ang, axis=0)  # continuous across Ur

        def interp(cols: np.ndarray, separate: bool) -> tuple[np.ndarray, np.ndarray]:
            cols = cols.reshape(len(fits), -1)
            mean = np.tile(cols.mean(axis=0), (len(grid), 1))
            std = np.zeros_like(mean)
            keep = cols.std(axis=0) > 1e-12
            if not keep.any():
                return mean, std
            if separate:
                for j_ in np.nonzero(keep)[0]:
                    gp = _gp(kernel).fit(ur, cols[:, j_])
                    mean[:, j_], std[:, j_] = gp.predict(g, return_std=True)
            else:
                gp = _gp(kernel).fit(ur, cols[:, keep])
                m_, sd = gp.predict(g, return_std=True)
                mean[:, keep] = m_.reshape(len(grid), -1)
                std[:, keep] = sd.reshape(len(grid), -1) if sd.ndim == 2 else sd[:, None]
            return mean, std

        n_sig = C.shape[1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            f_m, f_s = interp(np.array([[ft.f] for ft in fits]), True)
            iy = r  # y gets its own GPs; the field and probes share one kernel per quantity
            y_c0 = interp(c0[:, iy : iy + 1], True)
            y_mag = interp(mag[:, iy], True)
            y_ang = interp(ang[:, iy], True)
            o = [i_ for i_ in range(n_sig) if i_ != iy]
            o_c0 = interp(c0[:, o], False)
            o_mag = interp(mag[:, o], False)
            o_ang = interp(ang[:, o], False)
        Gn = len(grid)

        def assemble(yv: tuple, ov: tuple, k: int) -> np.ndarray:
            out = np.empty((Gn, n_sig) + (() if k == 0 else (H,)))
            out[:, iy] = yv[0].reshape(Gn) if k == 0 else yv[0].reshape(Gn, H)
            out[:, o] = ov[0].reshape((Gn, len(o)) + (() if k == 0 else (H,)))
            return out

        mean_c = from_polar(
            assemble(y_c0, o_c0, 0).reshape(Gn, n_sig),
            np.clip(assemble(y_mag, o_mag, 1), 0.0, None),
            assemble(y_ang, o_ang, 1),
        )
        # uncertainty of the Cartesian coefficients from magnitude and angle std (first order)
        sd_m = assemble((y_mag[1],), (o_mag[1],), 1)
        sd_a = assemble((y_ang[1],), (o_ang[1],), 1)
        sd_0 = assemble((y_c0[1],), (o_c0[1],), 0).reshape(Gn, n_sig)
        mag_g = np.clip(assemble(y_mag, o_mag, 1), 0.0, None)
        sd_h = np.hypot(sd_m, mag_g * sd_a)
        std_c = np.empty_like(mean_c)
        std_c[..., 0] = sd_0
        std_c[..., 1::2] = sd_h
        std_c[..., 2::2] = sd_h
        return cls(
            pod=pod,
            H=H,
            grid=grid,
            f=f_m[:, 0],
            f_std=f_s[:, 0],
            cz=mean_c[:, :r],
            cz_std=std_c[:, :r],
            cy=mean_c[:, r],
            cy_std=std_c[:, r],
            cp=mean_c[:, r + 1 :],
            cp_std=std_c[:, r + 1 :],
            train_ur=ur[:, 0],
            resid_y=float(np.mean([ft.resid_y for ft in fits])),
            resid_p=np.mean([ft.resid_p for ft in fits], axis=0),
        )

    # ------------------------------------------------------------------ lookup
    def _idx(self, ur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = np.clip(np.asarray(ur, float), self.grid[0], self.grid[-1])
        x = (u - self.grid[0]) / (self.grid[1] - self.grid[0])
        i = np.clip(np.floor(x).astype(int), 0, len(self.grid) - 2)
        return i, x - i

    def _lerp(self, table: np.ndarray, ur: np.ndarray) -> np.ndarray:
        i, w = self._idx(ur)
        w = w.reshape(w.shape + (1,) * (table.ndim - 1))
        return (1 - w) * table[i] + w * table[i + 1]

    def freq(self, ur: np.ndarray) -> np.ndarray:
        return self._lerp(self.f, ur)

    # ------------------------------------------------------------------ signals
    def signals(
        self, phi: np.ndarray, ur: np.ndarray, alpha: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """y (n,) and probes (n, n_p) at phases phi (n,) and Ur (n,).

        ``alpha`` (n,) scales the fluctuating (non-mean) part.
        """
        X = design(np.asarray(phi, float), self.H)
        cy, cp = self._lerp(self.cy, ur), self._lerp(self.cp, ur)
        if alpha is not None:
            a = np.asarray(alpha, float)
            cy = np.concatenate([cy[:, :1], a[:, None] * cy[:, 1:]], axis=1)
            cp = np.concatenate([cp[..., :1], a[:, None, None] * cp[..., 1:]], axis=2)
        return np.einsum("nk,nk->n", X, cy), np.einsum("nk,npk->np", X, cp)

    def coefficients(
        self, phi: np.ndarray, ur: np.ndarray, alpha: np.ndarray | None = None
    ) -> np.ndarray:
        """POD coefficients (n, r) at phases phi (n,) and Ur (n,)."""
        X = design(np.asarray(phi, float), self.H)
        cz = self._lerp(self.cz, ur)
        if alpha is not None:
            cz = np.concatenate(
                [cz[..., :1], np.asarray(alpha)[:, None, None] * cz[..., 1:]], axis=2
            )
        return np.einsum("nk,nrk->nr", X, cz)

    def fields(self, phi: np.ndarray, ur: np.ndarray, alpha: np.ndarray | None = None):
        """(fields (n, ny, nx), y (n,)) at phases phi and Ur (physical coordinate)."""
        ur = np.asarray(ur, float)
        z = self.coefficients(phi, ur, alpha)
        y, _ = self.signals(phi, ur, alpha)
        f = self.pod.decode(z)
        for u in np.unique(ur):
            sel = ur == u
            f[sel] = self.to_physical(f[sel], float(self.freq(np.array([u]))[0]))
        f[:, self.pod.mask] = 0.0
        return f, y

    # ------------------------------------------------------------------ rollout
    def initial_phase(self, field_w: np.ndarray, y_w: np.ndarray, ur: float, dt: float) -> float:
        """Phase at the last warm-up snapshot that best fits the warm-up window.

        Least squares over the window on the POD coefficients of the (scaled)
        warm-up fields and on y, each normalised by its modelled fluctuation.
        """
        W = len(y_w)
        f = float(self.freq(np.array([ur]))[0])
        z_w = self.pod.encode(self.to_scaled(field_w, f))
        cz = self._lerp(self.cz, np.array([ur]))[0]
        cy = self._lerp(self.cy, np.array([ur]))[0]
        s_field = np.sqrt(np.sum(cz[:, 1:] ** 2) / 2) + 1e-12
        s_y = np.sqrt(np.sum(cy[1:] ** 2) / 2) + 1e-12
        lag = 2 * np.pi * f * dt * (np.arange(W) - (W - 1))
        cand = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        best, best_e = 0.0, np.inf
        for c in cand:
            X = design(c + lag, self.H)
            e = np.sum((z_w - X @ cz.T) ** 2) / s_field**2 + np.sum((y_w - X @ cy) ** 2) / s_y**2
            if e < best_e:
                best, best_e = c, e
        return float(best)

    def rollout_fields(
        self, field_w: np.ndarray, y_w: np.ndarray, ur: float, dt: float, n: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fields (n, ny, nx) and y (n,) for the n snapshots after a warm-up window."""
        phi0 = self.initial_phase(field_w, y_w, ur, dt)
        f = float(self.freq(np.array([ur]))[0])
        phi = phi0 + 2 * np.pi * f * dt * np.arange(1, n + 1)
        return self.fields(phi, np.full(n, ur))

    def reliability(self) -> dict[str, np.ndarray]:
        """GP standard deviations on the grid: frequency (relative) and y fundamental amplitude."""
        A = np.hypot(self.cy[:, 1], self.cy[:, 2])
        A_sd = np.hypot(self.cy_std[:, 1], self.cy_std[:, 2])
        return {
            "ur": self.grid,
            "f": self.f,
            "f_rel_std": self.f_std / np.abs(self.f),
            "A_y": A,
            "A_y_std": A_sd,
        }

    # ------------------------------------------------------------------ io
    def to_npz(self) -> dict[str, np.ndarray]:
        out = {
            k: getattr(self, k)
            for k in (
                "grid",
                "f",
                "f_std",
                "cz",
                "cz_std",
                "cy",
                "cy_std",
                "cp",
                "cp_std",
                "train_ur",
                "resid_p",
            )
        }
        out.update(
            H=np.array(self.H),
            resid_y=np.array(self.resid_y),
            x=self.x if self.x is not None else np.zeros(0),
            x0=np.array(self.x0),
            f_ref=np.array(self.f_ref),
        )
        out.update({f"pod_{k}": v for k, v in self.pod.to_npz().items()})
        return out

    @classmethod
    def from_npz(cls, d) -> PhaseAmpROM:
        pod = POD.from_npz({k[4:]: d[k] for k in d.files if k.startswith("pod_")})
        return cls(
            x=d["x"] if len(d["x"]) else None,
            x0=float(d["x0"]),
            f_ref=float(d["f_ref"]),
            pod=pod,
            H=int(d["H"]),
            grid=d["grid"],
            f=d["f"],
            f_std=d["f_std"],
            cz=d["cz"],
            cz_std=d["cz_std"],
            cy=d["cy"],
            cy_std=d["cy_std"],
            cp=d["cp"],
            cp_std=d["cp_std"],
            train_ur=d["train_ur"],
            resid_y=float(d["resid_y"]),
            resid_p=d["resid_p"],
        )
