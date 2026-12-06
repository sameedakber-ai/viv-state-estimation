import numpy as np

from vse.sde.calibration import central_interval, coverage, gaussian_interval


def test_coverage_counts_and_ignores_nan():
    t = np.array([0.0, 1.0, 2.0, np.nan])
    assert coverage(t, np.array([-1, 1.5, 1.0, 0]), np.array([1, 2.0, 3.0, 1])) == 2 / 3


def test_gaussian_interval_nominal():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200_000)
    lo, hi = gaussian_interval(np.zeros_like(x), np.ones_like(x), 0.9)
    assert abs(coverage(x, lo, hi) - 0.9) < 0.005
    s = rng.standard_normal((4000, 3))
    lo, hi = central_interval(s, 0.9)
    np.testing.assert_allclose(lo, -1.645, atol=0.08)
    np.testing.assert_allclose(hi, 1.645, atol=0.08)
