"""fork_map returns the serial result, in order, with closures over local data."""

import numpy as np

from vse.experiments.common import fork_map


def test_fork_map_matches_serial():
    data = np.arange(10.0)

    def f(i: int) -> float:
        return float(np.random.default_rng(i).normal() + data[i])

    items = list(range(10))
    assert fork_map(f, items, 3) == [f(i) for i in items]
    assert fork_map(f, items, 1) == [f(i) for i in items]
