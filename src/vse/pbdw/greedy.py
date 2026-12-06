"""Greedy stability-maximizing sensor selection.

Worst-case orthogonal matching pursuit (Binev, Cohen, Mula and Nichols 2018,
Section 4.1; the same idea as SGreedy, Maday, Patera, Penn and Yano 2015,
Algorithm 2). With W_{k-1} the current update space:

1. v_k = the unit vector of V_n least captured by W_{k-1}
   (argmin ||P_W v|| = argmax ||v - P_W v||), from an n x n eigenproblem;
2. r_k = v_k - P_{W_{k-1}} v_k;
3. pick the candidate x maximizing |(omega_x, r_k)_X| over the dictionary of
   normalized representers omega_x = q_x / ||q_x||_X (kappa = 1), i.e.
   |ell_x(r_k)| / ||q_x||_X, excluding points already chosen.

The rule is deterministic (ties broken by the lowest candidate index, the
sign of v_k fixed). For m < n the same rule fills the kernel of P_W on V_n.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from vse.pbdw import riesz
from vse.pbdw.sensors import functionals
from vse.pbdw.stability import beta, least_stable
from vse.spaces import GridSpace


def representer_norms(space: GridSpace, Lc: sp.csr_matrix) -> np.ndarray:
    """||q_x||_X = ell_x(q_x)^(1/2) for each candidate row of Lc (L2 only: q_x = g_x)."""
    if space.h1_length != 0:
        raise NotImplementedError("greedy selection is implemented for the L2 product")
    w = space.weights()
    G = Lc.multiply(1.0 / w[None, :])  # rows: g_x on fluid points
    return np.sqrt(np.asarray(Lc.multiply(G).sum(axis=1)).ravel())


def select(
    space: GridSpace,
    Z: np.ndarray,
    candidates: np.ndarray,
    m: int,
    sigma: float,
) -> tuple[np.ndarray, list[float]]:
    """Greedy indices into ``candidates`` (m,) and beta after each pick.

    Z: (N, n) X-orthonormal background basis; candidates: (n_c, 2) centres.
    """
    Lc = functionals(space, candidates, sigma)
    qn = representer_norms(space, Lc)
    LZ = np.asarray(Lc @ Z)  # (n_c, n): ell_x(zeta_j)
    chosen: list[int] = []
    betas: list[float] = []
    for _ in range(m):
        if chosen:
            L = Lc[chosen]
            Q = riesz.representers(space, L)
            A = riesz.gram_w(L, Q)
            B = LZ[chosen]
        else:
            A, B = np.zeros((0, 0)), np.zeros((0, Z.shape[1]))
        c = least_stable(A, B)
        v = Z @ c
        if chosen:
            a = np.linalg.solve(A, np.asarray(L @ v))  # P_W v = Q a
            r = v - Q @ a
        else:
            r = v
        score = np.abs(np.asarray(Lc @ r)) / qn
        score[chosen] = -np.inf
        k = int(np.argmax(score))
        chosen.append(k)
        L = Lc[chosen]
        Q = riesz.representers(space, L)
        betas.append(beta(riesz.gram_w(L, Q), LZ[chosen]))
    return np.asarray(chosen), betas
