"""PBDW state estimate (Maday, Patera, Penn and Yano 2015).

Given the background ubar + V_n (X-orthonormal basis Z, (N, n)), the update
space W_m spanned by the representers Q (N, m) and readings y (m,), PBDW finds

    (z*, eta*) = argmin_{z in V_n, eta in W_m} ||eta||_X
                 subject to ell_k(ubar + z + eta) = y_k, k = 1..m,

and returns u* = ubar + z* + eta*. With z = Z c and eta = Q a, the optimality
conditions are the saddle-point system

    [ A  B ] [a]   [y - L ubar]
    [ B^T 0] [c] = [    0     ],     A = (q_k, q_l)_X,  B_kj = ell_k(zeta_j),

well posed if and only if beta(V_n, W_m) > 0 (then m >= n). The Tikhonov
variant (Taddei 2017, eq. 19b) replaces A by A + xi m I; see ``regularized.py``.
Since u* is linear in the data, the map y -> u* is assembled once as
u* = ubar + R (y - L ubar) with R = Z S + Q T (N, m).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from vse.pbdw.riesz import gram_w


@dataclass
class PBDW:
    """Assembled PBDW estimator for one (V_n, W_m, xi).

    Attributes:
        ubar: (N,) offset; Z: (N, n) background basis; Q: (N, m) representers;
        L: (m, N) sensor functionals; A: (m, m) Gram of W; B: (m, n);
        S: (n, m) data -> background coefficients; T: (m, m) data -> update coefficients;
        xi: Tikhonov weight (0: interpolatory PBDW).
    """

    ubar: np.ndarray
    Z: np.ndarray
    Q: np.ndarray
    L: sp.csr_matrix
    A: np.ndarray
    B: np.ndarray
    S: np.ndarray
    T: np.ndarray
    xi: float

    @classmethod
    def assemble(
        cls, ubar: np.ndarray, Z: np.ndarray, Q: np.ndarray, L: sp.csr_matrix, xi: float = 0.0
    ) -> PBDW:
        A = gram_w(L, Q)
        B = np.asarray(L @ Z)
        m, n = B.shape
        if n > m:
            raise ValueError(f"PBDW needs m >= n (m = {m}, n = {n})")
        Ar = A + xi * m * np.eye(m)
        K = np.block([[Ar, B], [B.T, np.zeros((n, n))]])
        rhs = np.vstack([np.eye(m), np.zeros((n, m))])
        sol = np.linalg.solve(K, rhs)
        return cls(ubar=ubar, Z=Z, Q=Q, L=L, A=A, B=B, S=sol[m:], T=sol[:m], xi=xi)

    def coefficients(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Background coefficients c (n, k) and update coefficients a (m, k); readings y (m, k)."""
        d = np.atleast_2d(np.asarray(y, float).T).T
        d = d - (self.L @ self.ubar)[:, None]
        return self.S @ d, self.T @ d

    def estimate(self, y: np.ndarray) -> np.ndarray:
        """u* (N, k) for readings y (m,) or (m, k)."""
        c, a = self.coefficients(y)
        return self.ubar[:, None] + self.Z @ c + self.Q @ a

    def update_norm(self, y: np.ndarray) -> np.ndarray:
        """||eta*||_X = sqrt(a^T A a) for each reading vector. (k,)."""
        _, a = self.coefficients(y)
        return np.sqrt(np.maximum(np.sum(a * (self.A @ a), axis=0), 0.0))

    def operator(self) -> np.ndarray:
        """R (N, m) with u* = ubar + R (y - L ubar)."""
        return self.Z @ self.S + self.Q @ self.T
