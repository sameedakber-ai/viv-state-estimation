"""A priori and a posteriori error estimates of PBDW (noise-free data).

Let e = u - u*. The data fix P_W u, so e lies in W^perp. With
mu = 1 / beta(V_n, W_m) (Binev et al. 2017, mu(V, W) = beta^(-1)):

- a priori: ||e||_X <= mu dist_X(u - ubar, V_n) (Binev et al. 2017, eq. 1.6);
- a posteriori: if dist_X(u - ubar, V_n) <= eps, then

      ||e||_X <= Delta = mu (eps^2 - ||eta*||_X^2)^(1/2),

  the radius of the set of states consistent with the data and with the
  background accuracy eps (Binev et al. 2017, Theorem 2.8, arXiv v1). Derivation
  (docs/METHODS.md): eta* lies in W and in V^perp, e lies in W^perp, so
  dist(u, V)^2 = ||eta*||^2 + ||P_{V^perp} e||^2 and ||e|| <= mu ||P_{V^perp} e||.

Delta uses the online data through ||eta*||, and eps, an upper bound on the
background error. Here eps is estimated as the largest background error over
held-out training snapshots, so the bound holds only as far as that estimate
does: at unseen parameters it can fail, which is reported (effectivity < 1).
With noisy data Delta is an indicator, not a bound.
"""

from __future__ import annotations

import numpy as np


def a_priori(beta_: float, dist_v: np.ndarray) -> np.ndarray:
    """mu dist(u, V_n). dist_v: (k,) background errors."""
    return np.asarray(dist_v) / beta_


def a_posteriori(beta_: float, eps: float, eta_norm: np.ndarray) -> np.ndarray:
    """Delta = (eps^2 - ||eta*||^2)_+^(1/2) / beta. (k,)."""
    return np.sqrt(np.maximum(eps**2 - np.asarray(eta_norm) ** 2, 0.0)) / beta_


def effectivity(bound: np.ndarray, err: np.ndarray) -> np.ndarray:
    """bound / true error (>= 1 means the bound holds)."""
    return np.asarray(bound) / np.maximum(np.asarray(err), 1e-300)
