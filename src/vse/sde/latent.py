"""Latent SDE prior and Gaussian Markov variational posterior.

Prior (generative model), for a latent z(t) in R^d with conditioning u (Ur):

    dz = f_theta(z, u) dt + diag(sigma) dW,

with a learned drift f_theta and a learned diagonal diffusion sigma (d,).

Variational posterior on a window [0, T_w]: a Gaussian Markov process with
marginals q(z(t)) = N(m(t), diag(s(t)^2)), where m and rho = log s are cubic
B-splines (uniform knots) whose coefficients come from an encoder
(amortization). The linear SDE with these marginals and diffusion sigma is

    dz = f_q(z, t) dt + diag(sigma) dW,
    f_q(z, t) = m'(t) + (rho'(t) - sigma^2 / (2 s(t)^2)) * (z - m(t)),

since for a diagonal linear SDE dz = (a z + b) dt + sigma dW the marginal
variance obeys S' = 2 a S + sigma^2 (S = s^2). By Girsanov's theorem the KL
divergence between the two path measures on the window is

    KL = KL(q(z(0)) || p(z(0))) + int_0^T_w E_q(z(t)) [ 1/2 || (f_theta - f_q) / sigma ||^2 ] dt,

and, because q has known Gaussian marginals, the integral is estimated without
solving any SDE: draw t ~ U(0, T_w) and z = m(t) + s(t) eps (reparametrization),
as in Course and Nair (NeurIPS 2023, "amortized reparametrization").
"""

from __future__ import annotations

import math

import torch
from torch import nn


class MLP(nn.Module):
    """Fully connected network with tanh activations."""

    def __init__(self, n_in: int, n_out: int, width: int, depth: int, zero_last: bool = False):
        super().__init__()
        layers: list[nn.Module] = []
        d = n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        last = nn.Linear(d, n_out)
        if zero_last:
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Diffusion(nn.Module):
    """Diagonal constant diffusion sigma (d,), parametrized by its log."""

    def __init__(self, d: int, init: float, learn: bool = True):
        super().__init__()
        p = torch.full((d,), math.log(init))
        self.log_sigma = nn.Parameter(p) if learn else nn.Parameter(p, requires_grad=False)

    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_sigma)


class NeuralDrift(nn.Module):
    """Fully learned drift f_theta(z, u) = net([z, u]) (u may be absent: n_u = 0)."""

    def __init__(self, d: int, n_u: int, width: int, depth: int):
        super().__init__()
        self.n_u = n_u
        self.net = MLP(d + n_u, d, width, depth)

    def forward(self, z: torch.Tensor, u: torch.Tensor | None) -> torch.Tensor:
        x = z if self.n_u == 0 else torch.cat([z, u.expand(*z.shape[:-1], self.n_u)], dim=-1)
        return self.net(x)


# ---------------------------------------------------------------------- B-splines
def bspline_basis(t: torch.Tensor, T: float, n_coef: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniform cubic B-spline basis on [0, T] with ``n_coef`` coefficients.

    Returns (Phi, dPhi), each (..., n_coef): values and time derivatives of the
    basis functions at times t (...,). Knot spacing h = T / (n_coef - 3).
    """
    n_int = n_coef - 3
    h = T / n_int
    x = torch.clamp(t / h, 0.0, float(n_int))
    j = torch.clamp(torch.floor(x), max=n_int - 1)
    s = x - j
    b = torch.stack(
        [
            (1 - s) ** 3 / 6,
            (3 * s**3 - 6 * s**2 + 4) / 6,
            (-3 * s**3 + 3 * s**2 + 3 * s + 1) / 6,
            s**3 / 6,
        ],
        dim=-1,
    )
    db = (
        torch.stack(
            [-((1 - s) ** 2) / 2, (9 * s**2 - 12 * s) / 6, (-9 * s**2 + 6 * s + 3) / 6, s**2 / 2],
            dim=-1,
        )
        / h
    )
    idx = j.long().unsqueeze(-1) + torch.arange(4, device=t.device)
    Phi = torch.zeros(*t.shape, n_coef, dtype=t.dtype, device=t.device)
    dPhi = torch.zeros_like(Phi)
    Phi.scatter_(-1, idx, b)
    dPhi.scatter_(-1, idx, db)
    return Phi, dPhi


def marginals(
    coef_m: torch.Tensor, coef_r: torch.Tensor, t: torch.Tensor, T: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """m, m', rho = log s, rho' at times t.

    coef_m, coef_r: (B, K, d) spline coefficients; t: (B, n_t) times in [0, T].
    Returns four tensors (B, n_t, d).
    """
    Phi, dPhi = bspline_basis(t, T, coef_m.shape[1])
    m = torch.einsum("btk,bkd->btd", Phi, coef_m)
    dm = torch.einsum("btk,bkd->btd", dPhi, coef_m)
    r = torch.einsum("btk,bkd->btd", Phi, coef_r)
    dr = torch.einsum("btk,bkd->btd", dPhi, coef_r)
    return m, dm, r, dr


def posterior_drift(
    z: torch.Tensor,
    m: torch.Tensor,
    dm: torch.Tensor,
    r: torch.Tensor,
    dr: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """f_q(z, t) = m' + (rho' - sigma^2 / (2 s^2)) (z - m). Shapes broadcast; sigma (d,)."""
    return dm + (dr - sigma**2 / (2 * torch.exp(2 * r))) * (z - m)
