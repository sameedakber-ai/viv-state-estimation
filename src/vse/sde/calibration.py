"""Calibration: coverage of central intervals (the v2 definition is reused)."""

from __future__ import annotations

import numpy as np

from vdt.twin.metrics import coverage  # v2 definition: fraction with lo <= truth <= hi


def central_interval(
    samples: np.ndarray, level: float, axis: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper quantiles of the central ``level`` interval of samples along ``axis``."""
    lo, hi = np.quantile(samples, [0.5 - level / 2, 0.5 + level / 2], axis=axis)
    return lo, hi


def gaussian_interval(
    mean: np.ndarray, sd: np.ndarray, level: float
) -> tuple[np.ndarray, np.ndarray]:
    """Central interval of N(mean, sd^2)."""
    from scipy.stats import norm

    k = norm.ppf(0.5 + level / 2)
    return mean - k * sd, mean + k * sd


__all__ = ["central_interval", "coverage", "gaussian_interval"]
