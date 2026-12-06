"""Stochastic ensemble Kalman filter (perturbed observations), written out in NumPy.

For an ensemble of N augmented states Z (n, N) with predicted observations
HZ = h(Z) (m, N), observation vector d (m,) and diagonal observation-error
covariance R = diag(r):

    A  = Z  - mean(Z)                 (state anomalies)
    HA = HZ - mean(HZ)                (predicted-observation anomalies)
    P_zy = A HA^T / (N - 1),  P_yy = HA HA^T / (N - 1) + R
    K = P_zy P_yy^{-1}
    Z_a[:, j] = Z[:, j] + K (d + e_j - HZ[:, j]),   e_j ~ N(0, R)

(Burgers, van Leeuwen and Evensen 1998; Evensen 2009). Spread is maintained
either by multiplicative inflation of the forecast anomalies (factor lambda) or
by relaxation of the analysis spread to the prior spread (RTPS, factor alpha).
"""

from __future__ import annotations

import numpy as np


def inflate(Z: np.ndarray, lam: float) -> np.ndarray:
    """Scale the ensemble anomalies by ``lam``. Z: (n, N)."""
    m = Z.mean(axis=1, keepdims=True)
    return m + lam * (Z - m)


def rtps(Za: np.ndarray, Zf: np.ndarray, alpha: float) -> np.ndarray:
    """Relaxation to prior spread (Whitaker and Hamill 2012).

    Each component's analysis anomalies are scaled so that its spread moves a
    fraction ``alpha`` of the way back to the forecast spread:
    sigma <- sigma_a + alpha (sigma_f - sigma_a). Unlike inflating the forecast
    by a constant factor every step, the spread can never exceed the forecast
    spread, so unobserved components cannot grow without bound.

    Args:
        Za: (n, N) analysis ensemble; Zf: (n, N) forecast ensemble; alpha in [0, 1].
    """
    m = Za.mean(axis=1, keepdims=True)
    sa = Za.std(axis=1, ddof=1, keepdims=True)
    sf = Zf.std(axis=1, ddof=1, keepdims=True)
    factor = np.where(sa > 0, 1.0 + alpha * (sf - sa) / np.where(sa > 0, sa, 1.0), 1.0)
    return m + factor * (Za - m)


def kalman_gain(Z: np.ndarray, HZ: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Ensemble Kalman gain (n, m).

    Z: (n, N) states; HZ: (m, N) predicted observations; r: (m,) noise variances.
    """
    N = Z.shape[1]
    A = Z - Z.mean(axis=1, keepdims=True)
    HA = HZ - HZ.mean(axis=1, keepdims=True)
    Pzy = A @ HA.T / (N - 1)
    Pyy = HA @ HA.T / (N - 1) + np.diag(r)
    return np.linalg.solve(Pyy.T, Pzy.T).T


def analysis(
    Z: np.ndarray, HZ: np.ndarray, d: np.ndarray, r: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Stochastic EnKF analysis with perturbed observations. Returns Z_a (n, N)."""
    K = kalman_gain(Z, HZ, r)
    E = rng.standard_normal((len(d), Z.shape[1])) * np.sqrt(r)[:, None]
    return Z + K @ (d[:, None] + E - HZ)


def kalman_filter_step(
    m: np.ndarray, P: np.ndarray, H: np.ndarray, d: np.ndarray, R: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Kalman analysis for a linear-Gaussian model (reference for tests)."""
    S = H @ P @ H.T + R
    K = np.linalg.solve(S.T, (P @ H.T).T).T
    m_a = m + K @ (d - H @ m)
    P_a = (np.eye(len(m)) - K @ H) @ P
    return m_a, P_a
