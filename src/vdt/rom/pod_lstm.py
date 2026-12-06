"""Proper orthogonal decomposition (POD) and the latent ROM wrapper used by every model.

POD: the training snapshots of the masked field (fluid points only) minus their
mean are decomposed by a thin SVD; the leading r modes that hold at least
``energy`` of the fluctuation energy (sum of squared singular values) are kept.

A :class:`LatentROM` couples an encoder (POD or a convolutional autoencoder), a
standardisation of the state x = [latent, y] and a dynamics model (LSTM or DMD).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch

from vdt.rom.data import Scaler, fluid_points
from vdt.rom.training import LSTMDynamics


class Encoder(Protocol):
    r: int

    def encode(self, field: np.ndarray) -> np.ndarray: ...

    def decode(self, z: np.ndarray) -> np.ndarray: ...


@dataclass
class POD:
    """POD basis on the fluid points of a fixed grid.

    Attributes:
        mask: (ny, nx) masked points.
        mean: (m,) mean of the training snapshots (fluid points).
        modes: (m, r) orthonormal spatial modes.
        sv: (n_all,) all singular values of the centred snapshot matrix.
    """

    mask: np.ndarray
    mean: np.ndarray
    modes: np.ndarray
    sv: np.ndarray

    @property
    def r(self) -> int:
        return self.modes.shape[1]

    @classmethod
    def fit(cls, field: np.ndarray, mask: np.ndarray, energy: float, r_max: int = 0) -> POD:
        """Fit on (n, ny, nx) snapshots; keep the fewest modes reaching ``energy``."""
        idx = fluid_points(mask)
        X = field.reshape(len(field), -1)[:, idx].astype(np.float64)
        mean = X.mean(axis=0)
        # thin SVD through the n x n Gram matrix (n snapshots << m points)
        Xc = X - mean
        G = Xc @ Xc.T
        w, V = np.linalg.eigh(G)
        order = np.argsort(w)[::-1]
        w = np.clip(w[order], 0.0, None)
        V = V[:, order]
        sv = np.sqrt(w)
        cum = np.cumsum(w) / w.sum()
        r = int(np.searchsorted(cum, energy) + 1)
        if r_max:
            r = min(r, r_max)
        modes = Xc.T @ (V[:, :r] / sv[:r])
        return cls(mask=mask, mean=mean, modes=modes, sv=sv)

    def energy_fraction(self) -> np.ndarray:
        e = self.sv**2
        return np.cumsum(e) / e.sum()

    def encode(self, field: np.ndarray) -> np.ndarray:
        idx = fluid_points(self.mask)
        X = field.reshape(len(field), -1)[:, idx].astype(np.float64)
        return (X - self.mean) @ self.modes

    def decode(self, z: np.ndarray) -> np.ndarray:
        idx = fluid_points(self.mask)
        X = self.mean + z @ self.modes.T
        out = np.zeros((len(z), self.mask.size), dtype=np.float32)
        out[:, idx] = X
        return out.reshape(len(z), *self.mask.shape)

    def to_npz(self) -> dict[str, np.ndarray]:
        return {"mask": self.mask, "mean": self.mean, "modes": self.modes, "sv": self.sv}

    @classmethod
    def from_npz(cls, d: Any) -> POD:
        return cls(mask=d["mask"], mean=d["mean"], modes=d["modes"], sv=d["sv"])


class LatentROM:
    """Encoder + scaler + dynamics. The scaled state is x = scaler([z, y])."""

    def __init__(self, name: str, encoder: Encoder, scaler: Scaler, dynamics: Any) -> None:
        self.name = name
        self.encoder = encoder
        self.scaler = scaler
        self.dynamics = dynamics

    @property
    def n_x(self) -> int:
        return self.encoder.r + 1

    def to_x(self, field: np.ndarray, y: np.ndarray) -> np.ndarray:
        """(n, ny, nx), (n,) -> (n, n_x) scaled state."""
        z = self.encoder.encode(field)
        return self.scaler.fwd(np.column_stack([z, y]))

    def from_x(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(n, n_x) scaled state -> fields (n, ny, nx), y (n,)."""
        zy = self.scaler.inv(x)
        return self.encoder.decode(zy[:, :-1]), zy[:, -1]

    def y_of(self, x: np.ndarray) -> np.ndarray:
        """Displacement from scaled states (..., n_x)."""
        return x[..., -1] * self.scaler.std[-1] + self.scaler.mean[-1]

    def rollout(
        self, x_warm: np.ndarray, ur: float, n: int, ur_future: np.ndarray | None = None
    ) -> np.ndarray:
        """Teacher-forced warm-up on x_warm (W, n_x), then n closed-loop steps. Returns (n, n_x)."""
        if isinstance(self.dynamics, LSTMDynamics):
            with torch.no_grad():
                xw = torch.tensor(x_warm[None], dtype=torch.float32)
                uf = (
                    None
                    if ur_future is None
                    else torch.tensor(ur_future[None], dtype=torch.float32)
                )
                out = self.dynamics.rollout(xw, torch.tensor([ur], dtype=torch.float32), n, uf)
            return out[0].numpy().astype(np.float64)
        return self.dynamics.rollout(x_warm, ur, n)
