"""Non-dimensional groups of the elastically mounted cylinder and their inverses.

Definitions (structural mass m per span L_z, diameter D, free-stream speed U,
fluid density rho, kinematic viscosity nu, spring stiffness k, damping c):

- Reynolds number           Re = U D / nu
- mass ratio                m* = m / (rho pi D^2 L_z / 4)
- natural frequency in vacuum  f_n = sqrt(k / m) / (2 pi)
- reduced velocity          Ur = U / (f_n D)
- damping ratio             zeta = c / (2 sqrt(k m))

All functions are pure and work on floats or NumPy arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ArrayLike = float | np.ndarray


def structural_mass(mass_ratio: float, rho: float, diameter: float, depth: float) -> float:
    """Structural mass m = m* rho pi D^2 L_z / 4, kg."""
    return mass_ratio * rho * math.pi * diameter**2 * depth / 4.0


def mass_ratio(mass: float, rho: float, diameter: float, depth: float) -> float:
    """Mass ratio m* = m / (rho pi D^2 L_z / 4)."""
    return mass / (rho * math.pi * diameter**2 * depth / 4.0)


def natural_frequency(stiffness: ArrayLike, mass: float) -> ArrayLike:
    """f_n = sqrt(k/m) / (2 pi), Hz."""
    return np.sqrt(stiffness / mass) / (2.0 * math.pi)


def stiffness_from_frequency(f_n: ArrayLike, mass: float) -> ArrayLike:
    """k = m (2 pi f_n)^2, N/m."""
    return mass * (2.0 * math.pi * f_n) ** 2


def reduced_velocity(u: ArrayLike, f_n: ArrayLike, diameter: float) -> ArrayLike:
    """Ur = U / (f_n D)."""
    return u / (f_n * diameter)


def frequency_from_ur(ur: ArrayLike, u: float, diameter: float) -> ArrayLike:
    """f_n = U / (Ur D), Hz."""
    return u / (ur * diameter)


def damping_coefficient(zeta: float, stiffness: ArrayLike, mass: float) -> ArrayLike:
    """c = 2 zeta sqrt(k m), N s/m."""
    return 2.0 * zeta * np.sqrt(stiffness * mass)


def damping_ratio(c: ArrayLike, stiffness: ArrayLike, mass: float) -> ArrayLike:
    """zeta = c / (2 sqrt(k m))."""
    return c / (2.0 * np.sqrt(stiffness * mass))


def viscosity(re: float, u: float, diameter: float) -> float:
    """nu = U D / Re, m^2/s."""
    return u * diameter / re


@dataclass(frozen=True)
class Structure:
    """Dimensional structural parameters for one reduced velocity.

    Attributes:
        mass: structural mass per span depth L_z, kg.
        stiffness: spring stiffness, N/m.
        damping: viscous damping coefficient, N s/m.
        f_n: natural frequency in vacuum, Hz.
    """

    mass: float
    stiffness: float
    damping: float
    f_n: float


def structure_for(
    ur: float,
    mass_ratio_: float,
    zeta: float,
    u: float,
    rho: float,
    diameter: float,
    depth: float,
) -> Structure:
    """Spring, mass and damper that give (Ur, m*, zeta) at free-stream speed U."""
    m = structural_mass(mass_ratio_, rho, diameter, depth)
    f_n = float(frequency_from_ur(ur, u, diameter))
    k = float(stiffness_from_frequency(f_n, m))
    c = float(damping_coefficient(zeta, k, m))
    return Structure(mass=m, stiffness=k, damping=c, f_n=f_n)


def nondim_from_structure(
    s: Structure, u: float, rho: float, diameter: float, depth: float
) -> tuple[float, float, float]:
    """Inverse of :func:`structure_for`: returns (Ur, m*, zeta)."""
    f_n = float(natural_frequency(s.stiffness, s.mass))
    return (
        float(reduced_velocity(u, f_n, diameter)),
        mass_ratio(s.mass, rho, diameter, depth),
        float(damping_ratio(s.damping, s.stiffness, s.mass)),
    )
