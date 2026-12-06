"""Block-structured O-grid mesh of a 2D cylinder in a rectangular domain.

Pure functions that turn the mesh section of the configuration into the
numbers a ``blockMeshDict`` template needs: vertex coordinates, cell counts and
simple-grading ratios. Lengths are in units of the cylinder diameter D (the
cases use D = 1 m).

Layout (12 blocks): a square of half-width ``a`` around the cylinder holds a
4-block O-grid (cylinder arc to square side); 8 rectangular blocks fill the
rest of the domain ``[x_up, x_down] x [-h, h]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq


@dataclass(frozen=True)
class MeshSpec:
    """Mesh inputs in units of D.

    Attributes:
        upstream: distance from the cylinder centre to the inlet.
        downstream: distance from the cylinder centre to the outlet.
        half_height: distance from the centre to the top and bottom boundaries.
        square: half-width ``a`` of the O-grid square.
        n_quarter: cells along a quarter of the circumference (and a square side).
        n_radial: cells from the cylinder to the square.
        first_cell: radial size of the first cell at the wall.
        outer_growth_limit: largest cell size allowed at the far boundaries.
        n_upstream, n_downstream, n_lateral: cells in the outer blocks.
        depth: thickness of the one-cell-deep slab (z).
    """

    upstream: float
    downstream: float
    half_height: float
    square: float
    n_quarter: int
    n_radial: int
    first_cell: float
    n_upstream: int
    n_downstream: int
    n_lateral: int
    depth: float


def geometric_ratio(length: float, n: int, first: float) -> float:
    """Cell-to-cell ratio q of n cells that start at size ``first`` and sum to ``length``.

    Returns 1 when ``first * n == length``. Raises ValueError if no q in
    (1e-3, 10) fits.
    """
    if n < 1 or length <= 0 or first <= 0:
        raise ValueError("need n >= 1, length > 0, first > 0")
    if abs(first * n - length) < 1e-12 * length:
        return 1.0

    def total(q: float) -> float:
        if abs(q - 1.0) < 1e-12:
            return first * n - length
        return first * (q**n - 1.0) / (q - 1.0) - length

    return brentq(total, 1e-3, 10.0, xtol=1e-14)


def expansion(length: float, n: int, first: float) -> float:
    """blockMesh expansion ratio (last cell / first cell) for the geometric series above."""
    return geometric_ratio(length, n, first) ** (n - 1)


def last_cell(length: float, n: int, first: float) -> float:
    """Size of the last cell of the series."""
    return first * expansion(length, n, first)


def block_mesh_context(spec: MeshSpec) -> dict:
    """Everything the ``blockMeshDict`` template needs (pure function).

    Grading convention: blockMesh ``simpleGrading`` gives last/first along the
    local axis. Every outer block starts at the O-grid square with cells of the
    square-side size ``2a / n_quarter`` so that sizes match across block faces.
    """
    a = spec.square
    r = 0.5
    c = r / math.sqrt(2.0)
    side = 2.0 * a / spec.n_quarter
    radial_len = a - r  # along the axes; the diagonal is longer, blockMesh distributes
    g_radial = expansion(radial_len, spec.n_radial, spec.first_cell)
    up_len = spec.upstream - a
    down_len = spec.downstream - a
    lat_len = spec.half_height - a
    g_up = expansion(up_len, spec.n_upstream, side)
    g_down = expansion(down_len, spec.n_downstream, side)
    g_lat = expansion(lat_len, spec.n_lateral, side)
    xs = (-spec.upstream, -a, a, spec.downstream)
    ys = (-spec.half_height, -a, a, spec.half_height)
    grid = [(x, y) for y in ys for x in xs]  # index j*4 + i
    cyl = [(-c, -c), (c, -c), (c, c), (-c, c)]
    vertices = grid + cyl
    n_cells = (
        4 * spec.n_quarter * spec.n_radial
        + (spec.n_upstream + spec.n_downstream + spec.n_quarter) * (2 * spec.n_lateral)
        + (spec.n_upstream + spec.n_downstream) * spec.n_quarter
    )
    return {
        "vertices": vertices,
        "depth": spec.depth,
        "radius": r,
        "n_quarter": spec.n_quarter,
        "n_radial": spec.n_radial,
        "n_up": spec.n_upstream,
        "n_down": spec.n_downstream,
        "n_lat": spec.n_lateral,
        # O-grid: local y runs from the square to the cylinder, so cells shrink
        "g_radial": 1.0 / g_radial,
        "g_up": 1.0 / g_up,  # upstream blocks: local x runs inlet -> square
        "g_down": g_down,  # downstream blocks: square -> outlet
        "g_lat": g_lat,  # top blocks: square -> top
        "g_lat_inv": 1.0 / g_lat,  # bottom blocks: bottom -> square
        "n_cells": n_cells,
        "sizes": {
            "wall_first": spec.first_cell,
            "square_side": side,
            "radial_last": spec.first_cell * g_radial,
            "inlet": last_cell(up_len, spec.n_upstream, side),
            "outlet": last_cell(down_len, spec.n_downstream, side),
            "lateral": last_cell(lat_len, spec.n_lateral, side),
        },
    }


def cell_size_at(x: float, spec: MeshSpec) -> float:
    """Streamwise cell size of the downstream blocks at distance x (units of D) from the centre."""
    a = spec.square
    if x <= a:
        return 2.0 * a / spec.n_quarter
    side = 2.0 * a / spec.n_quarter
    q = geometric_ratio(spec.downstream - a, spec.n_downstream, side)
    if abs(q - 1.0) < 1e-12:
        return side
    # position of the start of cell k: side (q^k - 1)/(q - 1)
    k = math.log(1.0 + (x - a) * (q - 1.0) / side) / math.log(q)
    return side * q ** math.floor(k)
