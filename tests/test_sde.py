import numpy as np
import torch

from vse.sde import amortized_vi as avi
from vse.sde.hybrid_drift import HybridDrift
from vse.sde.latent import MLP, bspline_basis, marginals, posterior_drift


def test_bspline_partition_and_derivative():
    t = torch.linspace(0, 2.0, 101, dtype=torch.float64)
    Phi, dPhi = bspline_basis(t, 2.0, 9)
    np.testing.assert_allclose(Phi.sum(-1).numpy(), 1.0, atol=1e-12)
    h = 1e-6
    P2, _ = bspline_basis(t[1:-1] + h, 2.0, 9)
    P1, _ = bspline_basis(t[1:-1] - h, 2.0, 9)
    np.testing.assert_allclose(((P2 - P1) / (2 * h)).numpy(), dPhi[1:-1].numpy(), atol=1e-5)


def test_posterior_drift_matches_stationary_ou():
    # prior dz = -a z dt + sigma dW; q = its stationary law N(0, sigma^2 / (2a)) -> f_q = -a z
    a, sigma = 0.7, torch.tensor([0.5], dtype=torch.float64)
    s = sigma / np.sqrt(2 * a)
    z = torch.linspace(-2, 2, 11, dtype=torch.float64)[:, None]
    m = torch.zeros_like(z)
    fq = posterior_drift(z, m, m, torch.log(s).expand_as(z), m, sigma)
    np.testing.assert_allclose(fq.numpy(), (-a * z).numpy(), atol=1e-12)


def test_hybrid_equals_known_when_correction_zero():
    def known(z, u):
        return -(z**3) + u

    h = HybridDrift(known, 3, 1, 8, 2)
    z, u = torch.randn(5, 3), torch.randn(5, 1)
    torch.testing.assert_close(h(z, u), known(z, u))  # zero-initialized last layer
    with torch.no_grad():
        for p in h.correction_net.parameters():
            p.normal_()
    h.use_correction = False
    torch.testing.assert_close(h(z, u), known(z, u))
    assert torch.all(h.penalty(z, u) >= 0)


def test_elbo_gradient_finite_differences():
    torch.manual_seed(0)
    dt = torch.float64
    B, n_t, K, d = 2, 6, 5, 2
    T = 1.0
    drift = MLP(d, d, 4, 1).double()
    log_sig = torch.tensor([-0.5, -0.3], dtype=dt, requires_grad=True)
    cm = torch.randn(B, K, d, dtype=dt, requires_grad=True)
    cr = (0.1 * torch.randn(B, K, d, dtype=dt) - 1).requires_grad_(True)
    y = torch.randn(B, n_t, 1, dtype=dt)
    mask = torch.ones_like(y)
    t_obs = torch.linspace(0, T, n_t, dtype=dt)
    st = avi.ELBOSettings(n_mc=2, n_tau=4)
    eps_obs = torch.randn(2, B, n_t, d, dtype=dt)
    tau = torch.rand(B, 4, dtype=dt) * T
    eps_tau = torch.randn(B, 4, d, dtype=dt)
    obs_sd = torch.tensor([0.3], dtype=dt)

    def f():
        out = avi.elbo(
            lambda z, u: drift(z),
            torch.exp(log_sig),
            lambda z, u: z[..., :1],
            obs_sd,
            cm,
            cr,
            y,
            mask,
            t_obs,
            T,
            None,
            st,
            eps_obs=eps_obs,
            tau=tau,
            eps_tau=eps_tau,
        )
        return out["elbo"].sum()

    params = [cm, cr, log_sig, *drift.parameters()]
    grads = torch.autograd.grad(f(), params)
    h = 1e-6
    for p, g in zip(params, grads, strict=True):
        flat = p.data.view(-1)
        for i in range(0, flat.numel(), max(1, flat.numel() // 4)):
            old = flat[i].item()
            flat[i] = old + h
            fp = f().item()
            flat[i] = old - h
            fm = f().item()
            flat[i] = old
            fd = (fp - fm) / (2 * h)
            assert abs(fd - g.view(-1)[i].item()) <= 1e-6 * max(1.0, abs(fd))


def test_marginals_shapes():
    cm = torch.zeros(3, 7, 2)
    m, _dm, _r, dr = marginals(cm, cm, torch.rand(3, 5), 1.0)
    assert m.shape == (3, 5, 2) and dr.shape == (3, 5, 2)
