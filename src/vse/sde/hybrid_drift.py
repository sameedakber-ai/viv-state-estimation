"""Hybrid drift: a known (partially correct) model plus a learned correction.

    f_theta(z, u) = f_known(z, u) + g_phi(z, u),

where g_phi is a small network whose last layer starts at zero, so training
starts from the known model. ``active`` restricts g_phi to the components
whose equations are incomplete; the others are known exactly (for example a
kinematic equation dx = v dt). Without this restriction a correction in a
known equation can absorb a change of latent coordinates, and the missing
term is not identifiable. The correction is regularized by

    lambda_g * E_q[ ||g_phi(z, u)||^2 ]

(added to the negative ELBO, inside the same time and state expectation as the
path KL) and by weight decay on phi. The penalty makes the known physics carry
whatever it can explain; lambda_g is chosen on training data only.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from vse.sde.latent import MLP

KnownDrift = Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]


class HybridDrift(nn.Module):
    """f(z, u) = known(z, u) + correction(z, u); ``use_correction=False`` gives the known part."""

    def __init__(
        self,
        known: KnownDrift,
        d: int,
        n_u: int,
        width: int,
        depth: int,
        features: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None,
        n_feat: int | None = None,
        active: list[int] | None = None,
    ):
        super().__init__()
        self.known = known
        self.n_u = n_u
        self.features = features
        n_in = n_feat if features is not None else d + n_u
        self.correction_net = MLP(n_in, d, width, depth, zero_last=True)
        self.use_correction = True
        # components the correction may act on (the others are known exactly)
        m = torch.zeros(d)
        m[list(range(d)) if active is None else active] = 1.0
        self.register_buffer("active", m)

    def correction(self, z: torch.Tensor, u: torch.Tensor | None) -> torch.Tensor:
        if self.features is not None:
            x = self.features(z, u)
        elif self.n_u:
            x = torch.cat([z, u.expand(*z.shape[:-1], self.n_u)], dim=-1)
        else:
            x = z
        return self.correction_net(x) * self.active

    def forward(self, z: torch.Tensor, u: torch.Tensor | None) -> torch.Tensor:
        f = self.known(z, u)
        if self.use_correction:
            f = f + self.correction(z, u)
        return f

    def penalty(self, z: torch.Tensor, u: torch.Tensor | None) -> torch.Tensor:
        """||g(z, u)||^2, (...,)."""
        return (self.correction(z, u) ** 2).sum(dim=-1)
