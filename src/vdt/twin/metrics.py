"""Twin metrics: windows in cycles, coverage, convergence and re-convergence lag."""

from __future__ import annotations

import numpy as np


def coverage(truth: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Fraction of entries with lo <= truth <= hi (NaN entries ignored)."""
    ok = ~(np.isnan(truth) | np.isnan(lo) | np.isnan(hi))
    if not ok.any():
        return float("nan")
    return float(np.mean((truth[ok] >= lo[ok]) & (truth[ok] <= hi[ok])))


def window(ts: np.ndarray, t0: float, period: float, a: float, b: float) -> np.ndarray:
    """Boolean mask of times in [t0 + a T, t0 + b T)."""
    return (ts >= t0 + a * period - 1e-9) & (ts < t0 + b * period - 1e-9)


def window_mean(x: np.ndarray, m: np.ndarray) -> float:
    return float(np.nanmean(x[m])) if m.any() else float("nan")


def reconvergence_lag(
    ts: np.ndarray, est: np.ndarray, target: float, t_change: float, rel_tol: float
) -> float:
    """Time after ``t_change`` from which |est - target| <= rel_tol |target| holds to the end.

    Returns NaN if the estimate is outside the tolerance at the last time.
    """
    after = ts >= t_change - 1e-9
    ok = np.abs(est - target) <= rel_tol * abs(target)
    idx = np.nonzero(after)[0]
    if not ok[idx[-1]]:
        return float("nan")
    bad = idx[~ok[idx]]
    if len(bad) == 0:
        return 0.0
    j = bad[-1] + 1
    return float(ts[j] - t_change)
