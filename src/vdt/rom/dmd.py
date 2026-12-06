"""Dynamic mode decomposition (DMD) baseline on the scaled ROM state.

For each training run (one Ur) a linear operator A is fitted by least squares
on consecutive scaled states, x_{k+1} = A x_k (exact DMD; Schmid 2010, Tu et
al. 2014), optionally truncated to a rank. At test time the operator of the
training run with the nearest Ur is used (no interpolation of operators).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def fit_operator(x: np.ndarray, rank: int = 0) -> np.ndarray:
    """Least-squares A with x[1:] ~ x[:-1] A^T. x: (n, d). Returns (d, d).

    ``rank`` > 0 truncates the SVD of the input matrix.
    """
    X1, X2 = x[:-1].T, x[1:].T
    U, s, Vt = np.linalg.svd(X1, full_matrices=False)
    if rank and rank < len(s):
        U, s, Vt = U[:, :rank], s[:rank], Vt[:rank]
    keep = s > s[0] * 1e-10
    U, s, Vt = U[:, keep], s[keep], Vt[keep]
    return X2 @ Vt.T @ np.diag(1.0 / s) @ U.T


def eigenvalues(A: np.ndarray) -> np.ndarray:
    return np.linalg.eigvals(A)


@dataclass
class DMDDynamics:
    """One DMD operator per training Ur; nearest-neighbour selection at test time."""

    urs: np.ndarray
    ops: list[np.ndarray]

    @classmethod
    def fit(cls, xs: list[np.ndarray], urs: list[float], rank: int = 0) -> DMDDynamics:
        return cls(urs=np.asarray(urs, float), ops=[fit_operator(x, rank) for x in xs])

    def operator(self, ur: float) -> np.ndarray:
        return self.ops[int(np.argmin(np.abs(self.urs - ur)))]

    def rollout(self, x_warm: np.ndarray, ur: float, n: int) -> np.ndarray:
        """n steps from the last warm-up state. Returns (n, d)."""
        A = self.operator(ur)
        x = x_warm[-1]
        out = np.empty((n, len(x)))
        for k in range(n):
            x = A @ x
            out[k] = x
        return out
