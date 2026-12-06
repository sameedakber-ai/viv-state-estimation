"""Smoothing over windows and forecasting with a trained latent SDE.

A long record is cut into overlapping windows of n_t samples with stride
n_t / 2; the encoder gives q on every window, and each time takes the
marginal of the window in which it is most central (the first and last
quarter of interior windows are discarded, where the posterior of a window
sees data on one side only). Forecasts start from samples of q at the end
of a window and integrate the prior SDE with Euler-Maruyama.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from vse.sde.latent import marginals


def window_starts(n: int, n_t: int) -> list[int]:
    """Start indices of overlapping windows (stride n_t // 2) covering 0..n-1."""
    if n <= n_t:
        return [0]
    s = list(range(0, n - n_t + 1, n_t // 2))
    if s[-1] != n - n_t:
        s.append(n - n_t)
    return s


def stitch_marginals(
    n: int, n_t: int, starts: list[int], m: np.ndarray, s: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Combine per-window marginals m, s (W, n_t, d) into (n, d) by most-central window."""
    d = m.shape[-1]
    best = np.full(n, np.inf)
    M, S = np.zeros((n, d)), np.zeros((n, d))
    centre = (n_t - 1) / 2
    for w, a in enumerate(starts):
        for i in range(n_t):
            k = a + i
            dist = abs(i - centre)
            if dist < best[k]:
                best[k] = dist
                M[k], S[k] = m[w, i], s[w, i]
    return M, S


@torch.no_grad()
def smooth(
    encoder: torch.nn.Module,
    y: np.ndarray,
    mask: np.ndarray,
    n_t: int,
    T: float,
) -> dict[str, np.ndarray]:
    """Posterior marginals (n, d) mean and std over a record y, mask (n, d_obs).

    If the encoder infers a static u, its per-window mean and std are returned
    on the same time grid ("u_mean", "u_std").
    """
    n = len(y)
    starts = window_starts(n, n_t)
    Y = torch.tensor(np.stack([y[a : a + n_t] for a in starts]), dtype=torch.float32)
    Mk = torch.tensor(np.stack([mask[a : a + n_t] for a in starts]), dtype=torch.float32)
    cm, cr, st = encoder(Y, Mk)
    t = torch.linspace(0, T, n_t).unsqueeze(0).expand(len(starts), n_t)
    m, _, r, _ = marginals(cm, cr, t, T)
    M, S = stitch_marginals(n, n_t, starts, m.numpy(), np.exp(r.numpy()))
    out = {"mean": M, "std": S}
    if st is not None:
        um = st[:, :1].numpy()[:, None, :].repeat(n_t, axis=1)
        us = np.exp(st[:, 1:2].numpy())[:, None, :].repeat(n_t, axis=1)
        U, Us = stitch_marginals(n, n_t, starts, um, us)
        out["u_mean"], out["u_std"] = U[:, 0], Us[:, 0]
    return out


@torch.no_grad()
def simulate(
    drift: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    sigma: torch.Tensor,
    z0: torch.Tensor,
    u: torch.Tensor | None,
    dt: float,
    n_steps: int,
    substeps: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Euler-Maruyama paths from z0 (S, d); returns (n_steps + 1, S, d) at spacing dt."""
    h = dt / substeps
    z = z0.clone()
    out = [z.clone()]
    for _ in range(n_steps):
        for _ in range(substeps):
            eps = torch.randn(z.shape, generator=generator, dtype=z.dtype)
            z = z + drift(z, u) * h + sigma * (h**0.5) * eps
        out.append(z.clone())
    return torch.stack(out)
