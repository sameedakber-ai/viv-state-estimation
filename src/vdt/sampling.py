"""Field sampling on a fixed Cartesian grid in the cylinder-attached frame.

At every sample time the solver writes p, U, vorticity and the cell centres.
Each snapshot is interpolated (linear, on the Delaunay triangulation of the
cell centres) directly at the body-frame grid points, which sit in the lab frame
at

    (x, y_b + y_c(t)),

where y_c(t) is the cylinder displacement. Body-frame points inside
``mask_radius`` of the cylinder centre are masked.

The lab-frame grid with a margin and the 1D shift (``shift_to_body``) are kept
for a solver-side sampler; the production pipeline uses ``sample_body_frame``.

Coordinates are in units of D; arrays are indexed ``[j, i]`` = ``[y, x]``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay

FIELDS = ("p", "u", "v", "vorticity")


@dataclass(frozen=True)
class Grid:
    """Body-frame grid and its lab-frame extension.

    Attributes:
        x: (nx,) x coordinates.
        y: (ny,) body-frame y coordinates.
        y_lab: (ny_lab,) lab-frame y coordinates (body range plus margin).
        mask: (ny, nx) True where the body-frame point is masked.
    """

    x: np.ndarray
    y: np.ndarray
    y_lab: np.ndarray
    mask: np.ndarray

    @property
    def dx(self) -> float:
        return float(self.x[1] - self.x[0])

    @property
    def dy(self) -> float:
        return float(self.y[1] - self.y[0])

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.y), len(self.x))

    @property
    def n_margin(self) -> int:
        return (len(self.y_lab) - len(self.y)) // 2

    def lab_points(self) -> np.ndarray:
        """(ny_lab * nx, 2) lab-frame sample points, row by row, x fastest."""
        xx, yy = np.meshgrid(self.x, self.y_lab)
        return np.column_stack([xx.ravel(), yy.ravel()])


def make_grid(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    nx: int,
    ny: int,
    margin: float,
    mask_radius: float,
) -> Grid:
    """Build the body-frame grid and the lab-frame grid with ``margin`` rows added (pure)."""
    x = np.linspace(x0, x1, nx)
    y = np.linspace(y0, y1, ny)
    dy = (y1 - y0) / (ny - 1)
    n_extra = int(np.ceil(margin / dy - 1e-9))
    y_lab = y0 - n_extra * dy + dy * np.arange(ny + 2 * n_extra)
    xx, yy = np.meshgrid(x, y)
    mask = np.hypot(xx, yy) < mask_radius
    return Grid(x=x, y=y, y_lab=y_lab, mask=mask)


def grid_from_config(s, margin: float) -> Grid:  # s: SamplingConfig
    return make_grid(s.x0, s.x1, s.y0, s.y1, s.nx, s.ny, margin, s.mask_radius)


def scatter_to_lab(grid: Grid, xy: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Place sampled values on the lab grid by rounding coordinates to the nearest node.

    Args:
        xy: (m, 2) sample coordinates written by the solver (points outside the
            fluid are absent).
        values: (m, k) sampled values.

    Returns:
        (k, ny_lab, nx) array, NaN where no sample exists.
    """
    i = np.rint((xy[:, 0] - grid.x[0]) / grid.dx).astype(int)
    j = np.rint((xy[:, 1] - grid.y_lab[0]) / grid.dy).astype(int)
    ok = (i >= 0) & (i < len(grid.x)) & (j >= 0) & (j < len(grid.y_lab))
    out = np.full((values.shape[1], len(grid.y_lab), len(grid.x)), np.nan)
    out[:, j[ok], i[ok]] = values[ok].T
    return out


def shift_to_body(grid: Grid, lab: np.ndarray, y_c: float) -> np.ndarray:
    """Shift lab-frame fields into the body frame (linear interpolation in y).

    Args:
        lab: (k, ny_lab, nx) lab-frame fields.
        y_c: cylinder displacement, units of D. Must satisfy |y_c| <= margin.

    Returns:
        (k, ny, nx) body-frame fields; masked points are set to 0.
    """
    n_m = grid.n_margin
    if abs(y_c) > n_m * grid.dy + 1e-9:
        raise ValueError(f"displacement {y_c:.3f} exceeds the sampling margin")
    s = y_c / grid.dy  # shift in grid rows
    k0 = int(np.floor(s))
    w = s - k0
    lo = lab[:, n_m + k0 : n_m + k0 + len(grid.y), :]
    hi = lab[:, n_m + k0 + 1 : n_m + k0 + 1 + len(grid.y), :]
    if w < 1e-12:
        body = lo.copy()
    else:
        body = (1.0 - w) * lo + w * hi
    body[:, grid.mask] = 0.0
    return body


def bilinear(grid: Grid, field: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of body-frame fields at points.

    Args:
        field: (..., ny, nx) fields on the body grid.
        points: (n, 2) body-frame coordinates inside the grid.

    Returns:
        (..., n) interpolated values.
    """
    fx = (points[:, 0] - grid.x[0]) / grid.dx
    fy = (points[:, 1] - grid.y[0]) / grid.dy
    i0 = np.clip(np.floor(fx).astype(int), 0, len(grid.x) - 2)
    j0 = np.clip(np.floor(fy).astype(int), 0, len(grid.y) - 2)
    tx = fx - i0
    ty = fy - j0
    f00 = field[..., j0, i0]
    f10 = field[..., j0, i0 + 1]
    f01 = field[..., j0 + 1, i0]
    f11 = field[..., j0 + 1, i0 + 1]
    return (1 - tx) * (1 - ty) * f00 + tx * (1 - ty) * f10 + (1 - tx) * ty * f01 + tx * ty * f11


def parse_raw_set(text: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Parse an OpenFOAM raw set file with an ``xyz`` axis.

    Returns:
        xy: (m, 2) coordinates; values: (m, k) columns after x, y, z; names: k column names.
    """
    lines = text.splitlines()
    header = next((ln for ln in lines if ln.startswith("#")), None)
    if header is None:
        raise ValueError("raw set file has no header line")
    names = header.lstrip("#").split()
    data = np.loadtxt([ln for ln in lines if ln and not ln.startswith("#")], ndmin=2)
    if data.shape[1] != len(names):
        raise ValueError("column count does not match the header")
    return data[:, :2], data[:, 3:], names[3:]


def select_columns(values: np.ndarray, names: list[str]) -> np.ndarray:
    """Pick (p, u, v, vorticity_z) from parsed set columns. Returns (m, 4)."""
    want = ("p", "U_x", "U_y", "vorticity_z")
    idx = [names.index(n) for n in want]
    return values[:, idx]


def sample_body_frame(
    grid: Grid, centres: np.ndarray, values: np.ndarray, y_c: float, pad: float = 1.5
) -> np.ndarray:
    """Interpolate cell data at the body-frame grid points.

    Args:
        centres: (n, 2) lab-frame cell centres at the sample time.
        values: (n, k) cell values.
        y_c: cylinder displacement at the sample time, units of D.
        pad: cells farther than this outside the window are ignored (speed).

    Returns:
        (k, ny, nx) body-frame fields; masked points are 0, points outside the
        triangulation are NaN.
    """
    x0, x1 = grid.x[0] - pad, grid.x[-1] + pad
    y0, y1 = grid.y[0] + y_c - pad, grid.y[-1] + y_c + pad
    keep = (
        (centres[:, 0] >= x0)
        & (centres[:, 0] <= x1)
        & (centres[:, 1] >= y0)
        & (centres[:, 1] <= y1)
    )
    tri = Delaunay(centres[keep])
    xx, yy = np.meshgrid(grid.x, grid.y + y_c)
    q = np.column_stack([xx.ravel(), yy.ravel()])
    out = LinearNDInterpolator(tri, values[keep])(q)  # (ny * nx, k)
    body = out.T.reshape(values.shape[1], *grid.shape)
    body[:, grid.mask] = 0.0
    return body


_INTERNAL = re.compile(rb"internalField\s+nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\(")


def read_internal_field(path: Path) -> np.ndarray:
    """Internal field of an OpenFOAM volScalarField or volVectorField file (ascii or binary).

    Returns (n,) for scalars and (n, 3) for vectors (double precision).
    """
    raw = Path(path).read_bytes()
    m = _INTERNAL.search(raw)
    if m is None:
        raise ValueError(f"no nonuniform internalField in {path}")
    ncomp = 1 if m.group(1) == b"scalar" else 3
    n = int(m.group(2))
    start = m.end()
    binary = b"format      binary" in raw[:2000] or b"format binary" in raw[:2000]
    if binary:
        arr = np.frombuffer(raw, dtype="<f8", count=n * ncomp, offset=start)
    else:
        end = raw.index(b"\n)", start)
        txt = raw[start:end].replace(b"(", b" ").replace(b")", b" ")
        arr = np.array(txt.split(), dtype=float)
    return arr.reshape(n, ncomp) if ncomp == 3 else arr.copy()
