"""The VIV latent decoder and known drift reproduce the v2 phase-amplitude model."""

import numpy as np
import torch

from vdt.rom.phase_amp import PhaseAmpROM
from vdt.rom.pod_lstm import POD
from vse.sde import viv


def fake_rom(seed: int = 0) -> PhaseAmpROM:
    rng = np.random.default_rng(seed)
    H, P, r, G = 3, 4, 5, 41
    grid = np.linspace(3.0, 11.0, G)
    mask = np.zeros((4, 6), bool)
    pod = POD(
        mask=mask,
        mean=rng.standard_normal(24),
        modes=np.linalg.qr(rng.standard_normal((24, r)))[0],
        sv=np.ones(r),
    )
    sm = lambda *s: rng.standard_normal(s).cumsum(axis=0) * 0.05 + rng.standard_normal(s[1:])  # noqa: E731
    return PhaseAmpROM(
        pod=pod,
        H=H,
        grid=grid,
        f=0.15 + 0.02 * np.sin(grid),
        f_std=np.zeros(G),
        cz=sm(G, r, 2 * H + 1),
        cz_std=np.zeros((G, r, 2 * H + 1)),
        cy=sm(G, 2 * H + 1),
        cy_std=np.zeros((G, 2 * H + 1)),
        cp=sm(G, P, 2 * H + 1),
        cp_std=np.zeros((G, P, 2 * H + 1)),
        train_ur=grid[::10],
        resid_y=0.01,
        resid_p=np.full(P, 0.01),
    )


def test_decoder_matches_v2_signals_when_locked():
    rom = fake_rom()
    K = 3
    dec = viv.VIVDecoder(viv.PATables(rom, K))
    rng = np.random.default_rng(1)
    phi, a, ur = (
        rng.uniform(-np.pi, np.pi, 20),
        rng.uniform(0.3, 1.4, 20),
        rng.uniform(3.2, 10.8, 20),
    )
    z = np.column_stack(
        [
            a * np.cos(phi),
            a * np.sin(phi),
            a * np.cos(phi),
            a * np.sin(phi),
            rng.standard_normal((20, 2)),
        ]
    )
    out = (
        dec(torch.tensor(z, dtype=torch.float32), torch.tensor(ur, dtype=torch.float32))
        .detach()
        .numpy()
    )
    y, p = rom.signals(phi, ur, a)
    c = rom.coefficients(phi, ur, a)[:, :K]
    np.testing.assert_allclose(out[:, 0], y, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out[:, 1 : 1 + p.shape[1]], p, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out[:, 1 + p.shape[1] :], c, rtol=1e-4, atol=1e-4)  # R = 0 at init
    # numpy helper used for fields agrees with the decoder's POD coefficients
    np.testing.assert_allclose(
        viv.pod_coefficients(rom, np.zeros((K, 2)), z, ur)[:, :K], c, atol=1e-10
    )


def test_known_drift_is_v2_dynamics_and_hybrid_starts_there():
    rom = fake_rom()
    t = viv.PATables(rom, 2)
    kappa = 0.03
    known = viv.KnownDrift(t, kappa)
    ur = torch.tensor([5.0, 7.0])
    phi = torch.tensor([0.4, -2.0])
    a = torch.tensor([0.7, 1.3])
    z = torch.stack(
        [
            a * torch.cos(phi),
            a * torch.sin(phi),
            a * torch.cos(phi),
            a * torch.sin(phi),
            torch.zeros(2),
            torch.ones(2),
        ],
        dim=-1,
    )
    f = known(z, ur)
    om = 2 * np.pi * rom.freq(ur.numpy())
    rates = viv.corotating_features  # noqa: F841
    # in polar form: d alpha / dt = -kappa (alpha - 1), d phi / dt = omega(Ur)
    da = (f[:, 0] * torch.cos(phi) + f[:, 1] * torch.sin(phi)).numpy()
    dphi = ((-f[:, 0] * torch.sin(phi) + f[:, 1] * torch.cos(phi)) / a).numpy()
    np.testing.assert_allclose(da, -kappa * (a.numpy() - 1), atol=1e-5)
    np.testing.assert_allclose(dphi, om, rtol=1e-5)
    np.testing.assert_allclose(f[:, 4:].numpy(), -kappa * z[:, 4:].numpy(), atol=1e-7)
    hyb = viv.VIVDrift("hybrid", t, kappa, 8, 2, 6.5, 1.5)
    torch.testing.assert_close(hyb(z, ur), f)
    assert torch.all(hyb.penalty(z, ur) == 0)


def test_corotating_net_is_phase_equivariant():
    rom = fake_rom()
    net = viv.VIVDrift("learned", viv.PATables(rom, 2), 0.03, 8, 2, 6.5, 1.5)
    z = torch.randn(5, 6)
    ur = torch.full((5,), 6.0)
    th = 0.9
    Rm = torch.tensor([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=torch.float32)
    zr = z.clone()
    zr[:, 0:2], zr[:, 2:4] = z[:, 0:2] @ Rm.T, z[:, 2:4] @ Rm.T
    f, fr = net(z, ur), net(zr, ur)
    torch.testing.assert_close(fr[:, 0:2], f[:, 0:2] @ Rm.T, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fr[:, 4:], f[:, 4:], atol=1e-5, rtol=1e-5)
