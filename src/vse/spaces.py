"""Inner products, masks and quadrature on a uniform 2D grid with masked points.

A field u is stored as a vector of its values at the N fluid (unmasked) grid
points. The L2 inner product is approximated by the rectangle rule,

    (u, v)_X = sum_i w_i u_i v_i,     w_i = dx dy   (uniform grid),

so ||u||_X / ||v||_X equals the ratio of plain Euclidean norms over fluid
points: relative errors in this norm are the relative errors of v2.

Optionally, an H1 inner product (u, v)_H1 = (u, v)_L2 + ell^2 (grad u, grad v)_L2
uses first differences between neighbouring fluid points (ell: length scale,
units of D). Its Gram matrix is M + ell^2 K with K = G^T W_e G (G: difference
operator over fluid edges, W_e: edge weights).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class GridSpace:
    """Discrete Hilbert space on the fluid points of a uniform grid.

    Attributes:
        x: (nx,) grid abscissae; y: (ny,) ordinates (units of D).
        mask: (ny, nx) True at masked (solid or excluded) points.
        h1_length: 0 for L2; otherwise the length scale ell of the H1 product.
    """

    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    h1_length: float = 0.0

    # ------------------------------------------------------------------ geometry
    @property
    def idx(self) -> np.ndarray:
        """Flat indices (into ny * nx) of the fluid points. (N,)."""
        return np.nonzero(~self.mask.ravel())[0]

    @property
    def n(self) -> int:
        return int((~self.mask).sum())

    @property
    def dx(self) -> float:
        return float(self.x[1] - self.x[0])

    @property
    def dy(self) -> float:
        return float(self.y[1] - self.y[0])

    def points(self) -> np.ndarray:
        """Coordinates of the fluid points. (N, 2)."""
        X, Y = np.meshgrid(self.x, self.y)
        return np.column_stack([X.ravel()[self.idx], Y.ravel()[self.idx]])

    def weights(self) -> np.ndarray:
        """Quadrature weights w_i = dx dy. (N,)."""
        return np.full(self.n, self.dx * self.dy)

    # ------------------------------------------------------------------ vectors
    def to_vec(self, field: np.ndarray) -> np.ndarray:
        """(..., ny, nx) grid fields -> (..., N) fluid-point vectors (float64)."""
        f = np.asarray(field)
        return f.reshape(*f.shape[:-2], -1)[..., self.idx].astype(np.float64)

    def to_field(self, vec: np.ndarray) -> np.ndarray:
        """(..., N) vectors -> (..., ny, nx) float32 fields with zeros at masked points."""
        v = np.asarray(vec)
        out = np.zeros((*v.shape[:-1], self.mask.size), dtype=np.float32)
        out[..., self.idx] = v
        return out.reshape(*v.shape[:-1], *self.mask.shape)

    # ------------------------------------------------------------------ products
    def stiffness(self) -> sp.csr_matrix:
        """K = G^T W_e G over fluid edges (first differences in x and y). (N, N)."""
        ny, nx = self.mask.shape
        lab = -np.ones(ny * nx, dtype=np.int64)
        lab[self.idx] = np.arange(self.n)
        lab = lab.reshape(ny, nx)
        rows, cols, vals, wts = [], [], [], []
        e = 0
        for a, b, h, wperp in (
            (lab[:, :-1], lab[:, 1:], self.dx, self.dy),
            (lab[:-1, :], lab[1:, :], self.dy, self.dx),
        ):
            ok = (a >= 0) & (b >= 0)
            ia, ib = a[ok], b[ok]
            k = len(ia)
            ee = np.arange(e, e + k)
            rows += [ee, ee]
            cols += [ia, ib]
            vals += [np.full(k, -1.0 / h), np.full(k, 1.0 / h)]
            wts.append(np.full(k, h * wperp))
            e += k
        G = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(e, self.n)
        )
        We = sp.diags(np.concatenate(wts))
        return (G.T @ We @ G).tocsr()

    def gram(self) -> sp.csr_matrix:
        """Gram matrix M_X of the inner product: (u, v)_X = u^T M_X v. (N, N) sparse."""
        M = sp.diags(self.weights()).tocsr()
        if self.h1_length > 0:
            M = (M + self.h1_length**2 * self.stiffness()).tocsr()
        return M

    def inner(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """(u, v)_X for vectors (N,) or column stacks (N, k): returns u^T M_X v."""
        return np.asarray(u).T @ (self.gram() @ np.asarray(v))

    def norm(self, u: np.ndarray) -> np.ndarray:
        """||u||_X for (N,) or each column of (N, k)."""
        Mu = self.gram() @ u
        return np.sqrt(np.maximum(np.sum(u * Mu, axis=0), 0.0))
