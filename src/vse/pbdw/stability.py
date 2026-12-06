"""Inf-sup stability constant beta(V_n, W_m).

    beta = inf_{v in V_n} sup_{w in W_m} (v, w)_X / (||v||_X ||w||_X)
         = inf_{v in V_n} ||P_W v||_X / ||v||_X.

With Z X-orthonormal and Psi = Q A^(-1/2) an X-orthonormal basis of W_m,
beta = sigma_min(Psi^T M_X Z) = sigma_min(A^(-1/2) B) (B = L Z, since
Q^T M_X Z = L Z by the Riesz property). It is 0 when m < n.
"""

from __future__ import annotations

import numpy as np


def _inv_sqrt(A: np.ndarray) -> np.ndarray:
    lam, V = np.linalg.eigh(A)
    return (V / np.sqrt(lam)) @ V.T


def beta(A: np.ndarray, B: np.ndarray) -> float:
    """beta(V_n, W_m) from A (m, m) = Gram of the representers and B (m, n) = L Z."""
    m, n = B.shape
    if m < n:
        return 0.0
    s = np.linalg.svd(_inv_sqrt(A) @ B, compute_uv=False)
    return float(s[-1])


def least_stable(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Coefficients (n,) of the unit v in V_n with the smallest ||P_W v|| (right singular vector).

    With no sensors (m = 0) the first basis vector is returned.
    """
    m, n = B.shape
    if m == 0:
        e = np.zeros(n)
        e[0] = 1.0
        return e
    C = _inv_sqrt(A) @ B
    G = C.T @ C  # (n, n): ||P_W v||^2 = c^T G c
    _lam, V = np.linalg.eigh(G)
    v = V[:, 0]
    k = int(np.argmax(np.abs(v)))
    return v * np.sign(v[k])  # deterministic sign
