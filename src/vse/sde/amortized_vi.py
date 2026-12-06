"""Amortized stochastic variational inference for latent SDEs.

Data are windows of observations y_i at times t_i in [0, T_w] (uniform grid of
n_t points), with a mask for missing channels and a conditioning u (Ur, known
during training; optionally latent, see ``static``). The encoder (a
bidirectional GRU over the window) outputs the B-spline coefficients of the
posterior mean m(t) and log standard deviation rho(t) of every window at once,
so inference cost is shared across windows (amortization).

ELBO of one window (Course and Nair, NeurIPS 2023, with a Gaussian Markov q):

    L = sum_i E_q[log p(y_i | z(t_i))]
        - KL(q(z(0)) || N(0, s0^2 I))
        - T_w E_{t ~ U(0, T_w)} E_{q(z(t))} [1/2 ||(f_theta(z, u) - f_q(z, t)) / sigma||^2]
        - [KL(q(u) || p(u)) if u is latent],

each expectation estimated by Monte Carlo with reparametrized samples
z = m + s eps. The estimator is unbiased for L, and its gradient for the
gradient of L, with respect to the encoder, drift, diffusion and decoder
parameters. Windows are treated as independent (each has its own initial
prior), so the objective is a sum of per-window bounds.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from vse.sde.latent import marginals, posterior_drift

Decoder = Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]


class Encoder(nn.Module):
    """Window of observations -> spline coefficients of q (and optionally q(u)).

    Input (B, n_t, d_obs) observations and (B, n_t, d_obs) mask. Output coef_m,
    coef_r (B, K, d); if ``static``, also the mean and log std (B, 1) of u.
    The GRU states at the knot times are read out by a linear layer.
    """

    def __init__(
        self,
        d_obs: int,
        d: int,
        n_t: int,
        n_coef: int,
        hidden: int,
        static: bool = False,
        init_log_s: float = -1.0,
    ):
        super().__init__()
        self.d, self.n_coef, self.static = d, n_coef, static
        self.gru = nn.GRU(2 * d_obs, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, 2 * d)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[d:] = init_log_s
        # knot readout positions: spline coefficient k peaks at knot k - 1 (clipped)
        n_int = n_coef - 3
        pos = torch.clamp((torch.arange(n_coef) - 1).float() / n_int, 0.0, 1.0) * (n_t - 1)
        self.register_buffer("pos", pos.round().long())
        if static:
            self.static_head = nn.Linear(2 * hidden, 2)

    def forward(self, y: torch.Tensor, mask: torch.Tensor):
        x = torch.cat([torch.where(mask > 0, y, torch.zeros_like(y)), mask], dim=-1)
        h, _ = self.gru(x)  # (B, n_t, 2 hidden)
        out = self.head(h[:, self.pos])  # (B, K, 2 d)
        coef_m, coef_r = out[..., : self.d], out[..., self.d :]
        if not self.static:
            return coef_m, coef_r, None
        st = self.static_head(h.mean(dim=1))
        return coef_m, coef_r, st


@dataclass
class ELBOSettings:
    """Monte Carlo sizes and prior scales.

    n_mc: samples of z per observation time; n_tau: random times per window for
    the KL integral; s0: std of the initial-state prior; u_prior: (mean, std) of
    u when it is latent (normalized units).
    """

    n_mc: int = 1
    n_tau: int = 32
    s0: float = 3.0
    u_prior: tuple[float, float] = (0.0, 1.0)


def gauss_loglik(y: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor, mask: torch.Tensor):
    """Masked sum of log N(y | mu, sd^2) over the last two axes. Returns (...,)."""
    ll = -0.5 * ((y - mu) / sd) ** 2 - torch.log(sd) - 0.5 * torch.log(torch.tensor(2 * torch.pi))
    return (ll * mask).sum(dim=(-1, -2))


def elbo(
    drift: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    sigma: torch.Tensor,
    decoder: Decoder,
    obs_sd: torch.Tensor,
    coef_m: torch.Tensor,
    coef_r: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    t_obs: torch.Tensor,
    T: float,
    u: torch.Tensor | None,
    st: ELBOSettings,
    eps_obs: torch.Tensor | None = None,
    tau: torch.Tensor | None = None,
    eps_tau: torch.Tensor | None = None,
    u_q: torch.Tensor | None = None,
    eps_u: torch.Tensor | None = None,
    penalty: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Per-window ELBO terms (B,).

    Args:
        drift: f_theta(z, u), z (..., d), u (..., n_u) or None.
        sigma: (d,) diffusion; decoder: h(z, u) -> (..., d_obs); obs_sd: (d_obs,).
        coef_m, coef_r: (B, K, d); y, mask: (B, n_t, d_obs); t_obs: (n_t,) in [0, T].
        u: (B, 1) known conditioning, or None when ``u_q`` (B, 2: mean, log std) is given.
        eps_obs (n_mc, B, n_t, d), tau (B, n_tau), eps_tau (B, n_tau, d), eps_u (n_mc, B, 1):
            optional fixed random draws (for deterministic gradient tests).
        penalty: optional g(z, u) -> (...,) added inside the KL expectation as an
            extra cost (for the regularized hybrid correction); its mean is returned.

    Returns dict with "elbo", "loglik", "kl_path", "kl0", "kl_u", "penalty" (each (B,)).
    """
    B, n_t, _ = y.shape
    d = coef_m.shape[-1]
    dev, dt_ = y.device, y.dtype
    # ---- latent u
    kl_u = torch.zeros(B, dtype=dt_, device=dev)
    if u_q is not None:
        mu_u, ls_u = u_q[:, :1], u_q[:, 1:2]
        if eps_u is None:
            eps_u = torch.randn(st.n_mc, B, 1, dtype=dt_, device=dev)
        u_s = mu_u + torch.exp(ls_u) * eps_u  # (n_mc, B, 1)
        p_m, p_s = st.u_prior
        kl_u = (
            torch.log(torch.tensor(p_s, dtype=dt_))
            - ls_u
            + (torch.exp(2 * ls_u) + (mu_u - p_m) ** 2) / (2 * p_s**2)
            - 0.5
        )[:, 0]
    else:
        u_s = None if u is None else u.unsqueeze(0).expand(st.n_mc, B, u.shape[-1])
    # ---- likelihood at the observation times
    tt = t_obs.unsqueeze(0).expand(B, n_t)
    m, _, r, _ = marginals(coef_m, coef_r, tt, T)
    if eps_obs is None:
        eps_obs = torch.randn(st.n_mc, B, n_t, d, dtype=dt_, device=dev)
    z = m.unsqueeze(0) + torch.exp(r).unsqueeze(0) * eps_obs  # (n_mc, B, n_t, d)
    u_obs = None if u_s is None else u_s.unsqueeze(2).expand(st.n_mc, B, n_t, u_s.shape[-1])
    mu_y = decoder(z, u_obs)
    loglik = gauss_loglik(y.unsqueeze(0), mu_y, obs_sd, mask.unsqueeze(0)).mean(dim=0)
    # ---- initial state KL against N(0, s0^2 I)
    m0, r0 = m[:, 0], r[:, 0]
    kl0 = (
        torch.log(torch.tensor(st.s0, dtype=dt_))
        - r0
        + (torch.exp(2 * r0) + m0**2) / (2 * st.s0**2)
        - 0.5
    ).sum(dim=-1)
    # ---- path KL by reparametrization at random times
    if tau is None:
        tau = torch.rand(B, st.n_tau, dtype=dt_, device=dev) * T
    if eps_tau is None:
        eps_tau = torch.randn(B, tau.shape[1], d, dtype=dt_, device=dev)
    mt, dmt, rt, drt = marginals(coef_m, coef_r, tau, T)
    zt = mt + torch.exp(rt) * eps_tau
    u_t = None if u_s is None else u_s[0].unsqueeze(1).expand(B, tau.shape[1], u_s.shape[-1])
    f_p = drift(zt, u_t)
    f_q = posterior_drift(zt, mt, dmt, rt, drt, sigma)
    kl_path = T * (0.5 * (((f_p - f_q) / sigma) ** 2).sum(dim=-1)).mean(dim=-1)
    pen = torch.zeros(B, dtype=dt_, device=dev)
    if penalty is not None:
        pen = T * penalty(zt, u_t).mean(dim=-1)
    total = loglik - kl0 - kl_path - kl_u
    return {
        "elbo": total,
        "loglik": loglik,
        "kl_path": kl_path,
        "kl0": kl0,
        "kl_u": kl_u,
        "penalty": pen,
    }


@dataclass
class FitSettings:
    """Optimizer settings. kl_warmup: iterations over which the KL weight rises from 0 to 1
    (the reported objective is the full ELBO); penalty: weight of the correction penalty."""

    iters: int = 3000
    batch: int = 64
    lr: float = 3e-3
    lr_final: float = 3e-4
    weight_decay: float = 0.0
    kl_warmup: int = 500
    penalty: float = 0.0
    seed: int = 0
    log_every: int = 250


def fit(
    encoder: nn.Module,
    drift: nn.Module,
    diffusion: nn.Module,
    decoder: Decoder,
    obs_sd: Callable[[], torch.Tensor],
    Y: torch.Tensor,
    M: torch.Tensor,
    U: torch.Tensor | None,
    t_obs: torch.Tensor,
    T: float,
    est: ELBOSettings,
    fs: FitSettings,
    extra_params: list[nn.Parameter] | None = None,
    penalty_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None,
    log: Callable[[str], None] = print,
) -> list[dict[str, float]]:
    """Maximize the mean per-window ELBO over windows Y, M (W, n_t, d_obs), U (W, n_u) or None.

    If the encoder is ``static`` (u latent), U is ignored and q(u) is used.
    Returns the training history (every ``log_every`` iterations).
    """
    torch.manual_seed(fs.seed)
    g = torch.Generator().manual_seed(fs.seed)
    params = [p for p in encoder.parameters() if p.requires_grad]
    params += [p for p in drift.parameters() if p.requires_grad]
    params += [p for p in diffusion.parameters() if p.requires_grad]
    params += list(extra_params or [])
    opt = torch.optim.AdamW(params, lr=fs.lr, weight_decay=fs.weight_decay)
    gamma = (fs.lr_final / fs.lr) ** (1.0 / max(fs.iters, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    W, n_t, _ = Y.shape
    hist = []
    for it in range(fs.iters):
        idx = torch.randint(0, W, (min(fs.batch, W),), generator=g)
        cm, cr, uq = encoder(Y[idx], M[idx])
        static = getattr(encoder, "static", False)
        sd = obs_sd()
        if sd.dim() == 3:  # per-window observation std (W, 1, d_obs)
            sd = sd[idx]
        terms = elbo(
            drift,
            diffusion(),
            decoder,
            sd,
            cm,
            cr,
            Y[idx],
            M[idx],
            t_obs,
            T,
            None if (U is None or static) else U[idx],
            est,
            u_q=uq if static else None,
            penalty=penalty_fn,
        )
        w_kl = min(1.0, (it + 1) / fs.kl_warmup) if fs.kl_warmup else 1.0
        obj = terms["loglik"] - w_kl * (terms["kl0"] + terms["kl_path"] + terms["kl_u"])
        loss = -(obj.mean() - fs.penalty * terms["penalty"].mean()) / n_t
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        sched.step()
        if it % fs.log_every == 0 or it == fs.iters - 1:
            row = {k: float(v.detach().mean()) for k, v in terms.items()} | {"iter": it}
            hist.append(row)
            log(
                f"it {it:5d} elbo/n {row['elbo'] / n_t:9.3f} loglik/n {row['loglik'] / n_t:8.3f} "
                f"klpath/n {row['kl_path'] / n_t:8.3f} pen {row['penalty']:.3g}"
            )
    return hist
