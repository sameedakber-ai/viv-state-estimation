"""Tikhonov-regularized PBDW for noisy data (Taddei 2017, eqs. 7 and 19b).

    (z*, eta*) = argmin xi ||eta||_X^2 + (1/m) sum_k (ell_k(ubar + z + eta) - y_k)^2,

whose optimality system is the PBDW saddle point with A replaced by
A + xi m I. xi = 0 recovers interpolatory PBDW; xi -> infinity gives the least
squares fit of the background alone. xi is chosen by holdout validation on
training data only (Taddei 2017 uses holdout validation).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence


def select_xi(xis: Sequence[float], error_of: Callable[[float], float]) -> tuple[float, list]:
    """The xi in ``xis`` with the smallest validation error; returns (xi, [(xi, error), ...])."""
    rows = [(float(x), float(error_of(float(x)))) for x in xis]
    best = min(rows, key=lambda r: r[1])
    return best[0], rows
