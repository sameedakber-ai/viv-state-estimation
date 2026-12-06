"""Background spaces V_n: POD in the X inner product, global or local in Ur.

The background is affine: u is approximated near ubar + V_n, where ubar is the
mean of the training snapshots and V_n is spanned by the leading n POD modes
of the centred snapshots, orthonormal in X. POD in X: with M_X = diag(w)
(L2), the modes are the left singular vectors of W^(1/2) (U - ubar) mapped back
by W^(-1/2). For H1 the snapshot Gram matrix (U - ubar)^T M_X (U - ubar) is
diagonalised instead (method of snapshots); both give X-orthonormal modes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vse.spaces import GridSpace


@dataclass
class Background:
    """Affine background: offset ubar (N,), X-orthonormal modes Z (N, n_max), singular values."""

    ubar: np.ndarray
    Z: np.ndarray
    sv: np.ndarray

    def basis(self, n: int) -> np.ndarray:
        """Leading n modes (N, n)."""
        if n > self.Z.shape[1]:
            raise ValueError(f"n = {n} exceeds the {self.Z.shape[1]} stored modes")
        return self.Z[:, :n]

    def projection_error(self, space: GridSpace, U: np.ndarray, n: int) -> np.ndarray:
        """dist_X(u - ubar, V_n) for each column of U (N, s). (s,)."""
        Zn = self.basis(n)
        D = U - self.ubar[:, None]
        M = space.gram()
        c = Zn.T @ (M @ D)
        return space.norm(D - Zn @ c)


def pod(space: GridSpace, U: np.ndarray, n_max: int) -> Background:
    """POD background from snapshots U (N, s) (columns are fluid-point vectors)."""
    ubar = U.mean(axis=1)
    D = U - ubar[:, None]
    if space.h1_length == 0:
        sw = np.sqrt(space.weights())[:, None]
        Uw, s, _ = np.linalg.svd(sw * D, full_matrices=False)
        Z = Uw[:, :n_max] / sw
        return Background(ubar=ubar, Z=Z, sv=s)
    M = space.gram()
    G = D.T @ (M @ D)
    lam, V = np.linalg.eigh(G)
    order = np.argsort(lam)[::-1]
    lam, V = np.clip(lam[order], 0, None), V[:, order]
    s = np.sqrt(lam)
    Z = D @ (V[:, :n_max] / s[:n_max])
    return Background(ubar=ubar, Z=Z, sv=s)
