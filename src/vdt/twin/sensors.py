"""Synthetic sensors and the observation operator.

Sensors: the displacement y (noise std sigma_y, units of D) and k wake pressure
probes in the cylinder-attached frame (noise std sigma_p = a fraction of the
RMS of each probe's fluctuation about its mean). Noise is Gaussian, white and
drawn from a fixed seed.

The ROM state does not contain pressure, so the probe readings are predicted
from the scaled ROM state x by a learned map: ridge regression on x and the
pairwise products of its leading ``n_quad`` principal components (quadratic
features), fitted on the training split, with the ridge weight chosen on the
validation split. y is read directly from the state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def quad_features(x: np.ndarray, pcs: np.ndarray) -> np.ndarray:
    """[1, x, upper-triangular products of the scores x @ pcs]. x (n, d), pcs (d, q)."""
    s = x @ pcs
    iu = np.triu_indices(s.shape[1])
    q = (s[:, :, None] * s[:, None, :])[:, iu[0], iu[1]]
    return np.hstack([np.ones((len(x), 1)), x, q])


@dataclass
class ProbeOperator:
    """Quadratic ridge map from scaled ROM state to probe pressures.

    Attributes:
        W: (n_features, n_probes) weights; alpha: chosen ridge weight;
        pcs: (n_x, n_quad) leading principal directions of the training states;
        feat_mean, feat_std: feature standardisation (constant column untouched).
        val_r2: (n_probes,) coefficient of determination on the validation split.
    """

    W: np.ndarray
    alpha: float
    pcs: np.ndarray
    feat_mean: np.ndarray
    feat_std: np.ndarray
    val_r2: np.ndarray

    def _phi(self, x: np.ndarray) -> np.ndarray:
        return (quad_features(x, self.pcs) - self.feat_mean) / self.feat_std

    def predict(self, x: np.ndarray) -> np.ndarray:
        """(n, n_x) -> (n, n_probes)."""
        return self._phi(x) @ self.W

    @classmethod
    def fit(
        cls,
        x_tr: np.ndarray,
        p_tr: np.ndarray,
        x_val: np.ndarray,
        p_val: np.ndarray,
        alphas: list[float],
        n_quad: int,
    ) -> ProbeOperator:
        xc = x_tr - x_tr.mean(axis=0)
        _, _, Vt = np.linalg.svd(xc, full_matrices=False)
        pcs = Vt[: min(n_quad, Vt.shape[0])].T
        F = quad_features(x_tr, pcs)
        mu, sd = F.mean(axis=0), F.std(axis=0)
        mu[0], sd[0] = 0.0, 1.0
        sd = np.where(sd < 1e-12, 1.0, sd)
        Ft, Fv = (F - mu) / sd, (quad_features(x_val, pcs) - mu) / sd
        best = None
        for a in alphas:
            reg = a * np.eye(Ft.shape[1])
            reg[0, 0] = 0.0
            W = np.linalg.solve(Ft.T @ Ft + reg, Ft.T @ p_tr)
            res = p_val - Fv @ W
            r2 = 1.0 - (res**2).sum(axis=0) / ((p_val - p_val.mean(axis=0)) ** 2).sum(axis=0)
            score = float(np.mean((res**2).sum(axis=0)))
            if best is None or score < best[0]:
                best = (score, a, W, r2)
        assert best is not None
        _, a, W, r2 = best
        return cls(W=W, alpha=a, pcs=pcs, feat_mean=mu, feat_std=sd, val_r2=r2)

    def to_npz(self) -> dict[str, np.ndarray]:
        return {
            "W": self.W,
            "alpha": np.array(self.alpha),
            "pcs": self.pcs,
            "feat_mean": self.feat_mean,
            "feat_std": self.feat_std,
            "val_r2": self.val_r2,
        }

    @classmethod
    def from_npz(cls, d) -> ProbeOperator:
        return cls(
            W=d["W"],
            alpha=float(d["alpha"]),
            pcs=d["pcs"],
            feat_mean=d["feat_mean"],
            feat_std=d["feat_std"],
            val_r2=d["val_r2"],
        )


@dataclass(frozen=True)
class SensorSet:
    """Which sensors are used. probes: indices into the wake probes; use_y: displacement."""

    probes: tuple[int, ...]
    use_y: bool = True

    @property
    def m(self) -> int:
        return len(self.probes) + int(self.use_y)


def noise_std(
    probes_true: np.ndarray, sensors: SensorSet, sigma_y: float, sigma_p_frac: float
) -> np.ndarray:
    """Observation noise std per observed component, ordered [y?, probes...]. (m,)."""
    sp = [sigma_p_frac * float(np.std(probes_true[:, k])) for k in sensors.probes]
    return np.array(([sigma_y] if sensors.use_y else []) + sp)


def observe(
    y_true: np.ndarray, probes_true: np.ndarray, sensors: SensorSet, sd: np.ndarray, seed: int
) -> np.ndarray:
    """Noisy readings (n, m), ordered [y?, probes...], from a fixed seed."""
    clean = np.column_stack(
        ([y_true] if sensors.use_y else []) + [probes_true[:, k] for k in sensors.probes]
    )
    rng = np.random.default_rng(seed)
    return clean + rng.standard_normal(clean.shape) * sd[None, :]
