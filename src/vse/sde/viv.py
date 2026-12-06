"""Interpretable latent coordinates for VIV, decoded through the v2 phase-amplitude ROM.

Latent state z = (w1, w2, v1, v2, r1, r2), d = 6:

- wake oscillator w = alpha_w (cos phi_w, sin phi_w): phase of the shedding
  and amplitude factor of the wake (alpha = 1 on the v2 limit cycle);
- structure oscillator v = alpha_y (cos phi_y, sin phi_y): phase and amplitude
  factor of the displacement y;
- residual coordinates r: coefficients of a learned linear map onto the
  leading v2 POD coefficients (what the periodic model misses in the field).

Decoder (fixed v2 tables, interpolated linearly in Ur on the v2 grid):

    y      = c0_y(Ur) + alpha_y sum_h [a_h cos(h phi_y) + b_h sin(h phi_y)]       (v2 y harmonics)
    p_k    = same form with the probe-k harmonics, at (phi_w, alpha_w)
    zeta_j = same form with the POD-coefficient-j harmonics at (phi_w, alpha_w) + (R r)_j

so with phi_y = phi_w and alpha_y = alpha_w the decoder is exactly the v2
model at amplitude factor alpha. Known drift (v2 dynamics written in these
coordinates): both oscillators turn at omega(Ur) = 2 pi f(Ur) (v2 GP table),
their amplitude factors relax to 1 at the v2 rate kappa = -ln(alpha_rho) / dt,
and r relaxes to 0 at the same rate:

    dw/dt = omega J w - kappa (|w| - 1) w / |w|,   dv/dt = same,   dr/dt = -kappa r.

What v2 hard-wires (phi_y = phi_w at every time) is absent: the relative phase
of structure and wake is neutral in the known drift, and its dynamics
(locking, slip, beating) and the amplitude growth after a change are left to
the learned correction.

The correction and the fully learned drift are written in the co-rotating
frame of each oscillator: features (alpha_w, alpha_y, cos dphi, sin dphi, r,
u), with dphi = phi_y - phi_w and u = normalized Ur; outputs radial and
tangential rates for each oscillator and rates for r. This makes them
equivariant to a shift of the absolute phase (time-translation symmetry of
the periodic flow).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from vdt.rom.phase_amp import PhaseAmpROM
from vse.sde.latent import MLP

D_LATENT = 6
EPS = 1e-6


def ur_norm(ur: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    return (ur - mean) / std


class PATables(nn.Module):
    """v2 phase-amplitude tables as torch buffers, with linear interpolation in Ur.

    Signals stacked as [y, probes (P), POD coefficients (K)], each (G, 2H + 1).
    """

    def __init__(self, rom: PhaseAmpROM, n_pod: int):
        super().__init__()
        self.H, self.P, self.K = rom.H, rom.cp.shape[1], n_pod
        C = np.concatenate([rom.cy[:, None], rom.cp, rom.cz[:, :n_pod]], axis=1)
        self.register_buffer("C", torch.tensor(C, dtype=torch.float32))
        self.register_buffer("f", torch.tensor(rom.f, dtype=torch.float32))
        self.g0, self.dg, self.G = (
            float(rom.grid[0]),
            float(rom.grid[1] - rom.grid[0]),
            len(rom.grid),
        )

    def _w(self, ur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.clamp((ur - self.g0) / self.dg, 0.0, self.G - 1.0 - 1e-4)
        i = torch.floor(x).long()
        return i, (x - i)

    def coef(self, ur: torch.Tensor) -> torch.Tensor:
        """(..., 1 + P + K, 2H + 1) coefficients at Ur (...,)."""
        i, w = self._w(ur)
        w = w[..., None, None]
        return (1 - w) * self.C[i] + w * self.C[i + 1]

    def omega(self, ur: torch.Tensor) -> torch.Tensor:
        """2 pi f(Ur), rad per D/U. (...,)."""
        i, w = self._w(ur)
        return 2 * math.pi * ((1 - w) * self.f[i] + w * self.f[i + 1])


def polar(o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Amplitude and unit vector (cos, sin) of 2D oscillator coordinates o (..., 2)."""
    a = torch.sqrt((o**2).sum(dim=-1) + EPS**2)
    return a, o[..., 0] / a, o[..., 1] / a


def harmonics(c: torch.Tensor, s: torch.Tensor, H: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos(h phi), sin(h phi) for h = 1..H from cos(phi), sin(phi). Each (..., H)."""
    e = torch.complex(c, s)
    p = torch.stack([e**h for h in range(1, H + 1)], dim=-1)
    return p.real, p.imag


def periodic(coef: torch.Tensor, alpha: torch.Tensor, c: torch.Tensor, s: torch.Tensor, H: int):
    """c0 + alpha sum_h (a_h cos h phi + b_h sin h phi). coef (..., S, 2H + 1) -> (..., S)."""
    ch, sh = harmonics(c, s, H)
    osc = (coef[..., 1::2] * ch[..., None, :] + coef[..., 2::2] * sh[..., None, :]).sum(dim=-1)
    return coef[..., 0] + alpha[..., None] * osc


class VIVDecoder(nn.Module):
    """z (..., 6), Ur (...,) -> [y, probes (P), POD coefficients (K)] (..., 1 + P + K)."""

    def __init__(self, tables: PATables):
        super().__init__()
        self.t = tables
        self.R = nn.Parameter(torch.zeros(tables.K, 2))  # residual map onto POD coefficients

    def forward(self, z: torch.Tensor, ur: torch.Tensor) -> torch.Tensor:
        t = self.t
        C = t.coef(ur)  # (..., 1 + P + K, 2H + 1)
        aw, cw, sw = polar(z[..., 0:2])
        ay, cy, sy = polar(z[..., 2:4])
        y = periodic(C[..., :1, :], ay, cy, sy, t.H)
        wake = periodic(C[..., 1:, :], aw, cw, sw, t.H)
        pod = wake[..., t.P :] + z[..., 4:6] @ self.R.T
        return torch.cat([y, wake[..., : t.P], pod], dim=-1)


class KnownDrift(nn.Module):
    """v2 dynamics in the latent coordinates (see module docstring). u: physical Ur."""

    def __init__(self, tables: PATables, kappa: float):
        super().__init__()
        self.t, self.kappa = tables, kappa

    def forward(self, z: torch.Tensor, ur: torch.Tensor) -> torch.Tensor:
        om = self.t.omega(ur)[..., None]
        out = []
        for k in (0, 2):
            o = z[..., k : k + 2]
            a, _, _ = polar(o)
            rot = torch.stack([-o[..., 1], o[..., 0]], dim=-1) * om
            out.append(rot - self.kappa * ((a - 1.0) / a)[..., None] * o)
        out.append(-self.kappa * z[..., 4:6])
        return torch.cat(out, dim=-1)


def corotating_features(z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """(alpha_w, alpha_y, cos dphi, sin dphi, r1, r2, u) with dphi = phi_y - phi_w. (..., 7)."""
    aw, cw, sw = polar(z[..., 0:2])
    ay, cy, sy = polar(z[..., 2:4])
    cd = cy * cw + sy * sw
    sd = sy * cw - cy * sw
    return torch.stack([aw, ay, cd, sd, z[..., 4], z[..., 5], u], dim=-1)


def corotating_vector(z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Map co-rotating rates g (..., 6) = (rad_w, tan_w, rad_y, tan_y, r1', r2') to Cartesian."""
    out = []
    for k, j in ((0, 0), (2, 2)):
        _, c, s = polar(z[..., k : k + 2])
        rad, tan = g[..., j], g[..., j + 1]
        out.append(torch.stack([rad * c - tan * s, rad * s + tan * c], dim=-1))
    out.append(g[..., 4:6])
    return torch.cat(out, dim=-1)


class CorotatingNet(nn.Module):
    """Phase-equivariant network g(z, u): co-rotating features -> co-rotating rates -> Cartesian."""

    def __init__(self, width: int, depth: int, ur_mean: float, ur_std: float, zero_last: bool):
        super().__init__()
        self.net = MLP(7, D_LATENT, width, depth, zero_last=zero_last)
        self.ur_mean, self.ur_std = ur_mean, ur_std

    def rates(self, z: torch.Tensor, ur: torch.Tensor) -> torch.Tensor:
        """Co-rotating rates (..., 6): radial and tangential speeds of w and v, and r'."""
        u = ur_norm(ur, self.ur_mean, self.ur_std)
        return self.net(corotating_features(z, u))

    def forward(self, z: torch.Tensor, ur: torch.Tensor) -> torch.Tensor:
        return corotating_vector(z, self.rates(z, ur))


class VIVDrift(nn.Module):
    """Drift for the VIV latent: known part (or none) plus a co-rotating network.

    mode "hybrid": known v2 drift + correction (zero at initialization, penalized);
    mode "learned": the co-rotating network alone (fully learned drift);
    mode "known": the v2 drift alone.
    """

    def __init__(
        self,
        mode: str,
        tables: PATables,
        kappa: float,
        width: int,
        depth: int,
        ur_mean: float,
        ur_std: float,
    ):
        super().__init__()
        self.mode = mode
        self.known = KnownDrift(tables, kappa)
        self.net = CorotatingNet(width, depth, ur_mean, ur_std, zero_last=(mode == "hybrid"))
        if mode == "learned":
            # start from a rotation at the mean training frequency so phases turn from the start
            with torch.no_grad():
                last = self.net.net.net[-1]
                last.bias[1] = float(tables.omega(torch.tensor(ur_mean)))
                last.bias[3] = float(tables.omega(torch.tensor(ur_mean)))

    def forward(self, z: torch.Tensor, ur: torch.Tensor) -> torch.Tensor:
        if self.mode == "known":
            return self.known(z, ur)
        g = self.net(z, ur)
        return g if self.mode == "learned" else self.known(z, ur) + g

    def correction(self, z: torch.Tensor, ur: torch.Tensor) -> torch.Tensor:
        return self.net(z, ur)

    def penalty(self, z: torch.Tensor, ur: torch.Tensor) -> torch.Tensor:
        if self.mode != "hybrid":
            return torch.zeros(z.shape[:-1])
        return (self.net(z, ur) ** 2).sum(dim=-1)


# ---------------------------------------------------------------------- numpy helpers
def oscillators(Z: np.ndarray) -> dict[str, np.ndarray]:
    """Amplitude factors and phases of the wake and structure oscillators. Z (..., 6)."""
    return {
        "alpha_w": np.hypot(Z[..., 0], Z[..., 1]),
        "phi_w": np.arctan2(Z[..., 1], Z[..., 0]),
        "alpha_y": np.hypot(Z[..., 2], Z[..., 3]),
        "phi_y": np.arctan2(Z[..., 3], Z[..., 2]),
    }


def pod_coefficients(rom: PhaseAmpROM, R: np.ndarray, Z: np.ndarray, ur: np.ndarray) -> np.ndarray:
    """All v2 POD coefficients (N, r) decoded from latent states Z (N, 6) at Ur (N,)."""
    o = oscillators(Z)
    c = rom.coefficients(o["phi_w"], np.asarray(ur, float), o["alpha_w"])
    c[:, : R.shape[0]] += Z[:, 4:6] @ R.T
    return c


def field_from_latent(rom: PhaseAmpROM, R: np.ndarray, Z: np.ndarray, ur: np.ndarray) -> np.ndarray:
    """Ensemble-mean field (ny, nx), physical coordinate, masked points zero.

    The POD decoder is affine, so the mean of the decoded fields in the scaled
    coordinate is the decoding of the mean coefficients; the map back to the
    physical coordinate uses the ensemble-mean Ur (as v2 does).
    """
    c = pod_coefficients(rom, R, Z, ur).mean(axis=0, keepdims=True)
    f = rom.pod.decode(c)
    u = float(np.mean(ur))
    f = rom.to_physical(f, float(rom.freq(np.array([u]))[0]))
    f[:, rom.pod.mask] = 0.0
    return f[0]


def fields_from_latent(
    rom: PhaseAmpROM, R: np.ndarray, Z: np.ndarray, ur: np.ndarray
) -> np.ndarray:
    """Field of each member (S, ny, nx) (for uncertainty bands)."""
    c = pod_coefficients(rom, R, Z, ur)
    f = rom.pod.decode(c)
    for i in range(len(Z)):
        f[i] = rom.to_physical(f[i : i + 1], float(rom.freq(np.array([ur[i]]))[0]))[0]
    f[:, rom.pod.mask] = 0.0
    return f
