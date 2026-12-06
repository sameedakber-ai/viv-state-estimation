"""Sensor functionals: point evaluations smoothed by a narrow Gaussian kernel.

Sensor k centred at x_k measures

    ell_k(u) = sum_i w_i g_k(x_i) u_i,   g_k(x) = c_k exp(-|x - x_k|^2 / (2 sigma^2)),

with c_k chosen so that sum_i w_i g_k(x_i) = 1 (a weighted local average; it
tends to u(x_k) as sigma -> 0). The kernel is truncated at ``cutoff`` sigma
and restricted to fluid points. Each ell_k is a bounded linear functional on
the discrete space, so its Riesz representer exists in L2 and in H1.

The functionals are stored as the rows of a sparse matrix L (m, N) with
ell(u) = L u.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from vse.spaces import GridSpace


def functionals(
    space: GridSpace, centres: np.ndarray, sigma: float, cutoff: float = 4.0
) -> sp.csr_matrix:
    """Sparse L (m, N) of Gaussian-smoothed point evaluations at ``centres`` (m, 2), units of D."""
    pts = space.points()
    w = space.weights()
    tree = cKDTree(pts)
    rows, cols, vals = [], [], []
    for k, c in enumerate(np.atleast_2d(centres)):
        nb = np.asarray(tree.query_ball_point(c, cutoff * sigma), dtype=np.int64)
        if len(nb) == 0:
            raise ValueError(f"sensor {k} at {c} has no fluid point within its kernel")
        g = np.exp(-np.sum((pts[nb] - c) ** 2, axis=1) / (2 * sigma**2))
        g = g / np.sum(w[nb] * g)
        rows.append(np.full(len(nb), k))
        cols.append(nb)
        vals.append(w[nb] * g)
    m = len(np.atleast_2d(centres))
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, space.n)
    )


def candidate_points(space: GridSpace, stride: int = 1, margin: float = 0.0) -> np.ndarray:
    """Fluid grid points usable as sensor centres (every ``stride``-th point in x and y).

    ``margin``: excluded band (units of D) next to the outer boundary of the window.
    Returns (n_cand, 2).
    """
    X, Y = np.meshgrid(space.x[::stride], space.y[::stride])
    M = space.mask[::stride, ::stride]
    keep = ~M
    if margin > 0:
        keep &= (X >= space.x[0] + margin) & (X <= space.x[-1] - margin)
        keep &= (Y >= space.y[0] + margin) & (Y <= space.y[-1] - margin)
    return np.column_stack([X[keep], Y[keep]])
