"""Riesz representers of the sensor functionals.

For a functional ell on the discrete space X with Gram matrix M_X, the
representer q in X satisfies (q, v)_X = ell(v) for all v, i.e. M_X q = L^T.
In L2 (M_X = diag(w)) this gives q_k = g_k, the kernel itself; in H1 it is a
sparse solve. The update space is W_m = span{q_1, ..., q_m}.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from vse.spaces import GridSpace


def representers(space: GridSpace, L: sp.csr_matrix) -> np.ndarray:
    """Riesz representers Q (N, m) of the rows of L in the inner product of ``space``."""
    M = space.gram()
    Lt = L.T.toarray()
    if space.h1_length == 0:
        return Lt / M.diagonal()[:, None]
    lu = spla.splu(M.tocsc())
    return lu.solve(Lt)


def gram_w(L: sp.csr_matrix, Q: np.ndarray) -> np.ndarray:
    """A_kl = (q_k, q_l)_X = ell_k(q_l). (m, m), symmetric positive definite."""
    A = np.asarray(L @ Q)
    return 0.5 * (A + A.T)
