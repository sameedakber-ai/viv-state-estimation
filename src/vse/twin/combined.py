"""Combined twin: a dynamic background field from a filter, corrected in space by PBDW.

At step k the filter (v2 phase-amplitude EnKF or latent-SDE EnKF) gives a
background field ubar_k (the field of its analysis ensemble). PBDW with a
fixed background space V_n (POD of the training snapshots, E1) and m field
sensors corrects it:

    u*_k = ubar_k + Z c_k + Q a_k,    [c_k; a_k] from the readings y_k - L ubar_k,

i.e. the E1 estimator with the time-varying offset ubar_k in place of the
training mean. The correction does not feed back into the filter. Applying
the same map to the fields of individual ensemble members gives the spread
of the corrected field (uncertainty propagation through PBDW, which is affine
in the background).

The v2 twin does not expose its field: ``capture_v2_fields`` records the
analysis field that ``vdt.twin.pa_twin.run_pa_twin`` passes to its error
function, without changing the v2 code or its results.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import numpy as np

import vdt.twin.pa_twin as pa_twin
from vse.pbdw.solve import PBDW


@contextlib.contextmanager
def capture_v2_fields(store: list[np.ndarray]) -> Iterator[None]:
    """Record the analysis field of each v2 twin step into ``store``.

    ``run_pa_twin`` calls ``relative_errors`` three times per step: (analysis
    field), (analysis field, ref_mean), (forecast field). The first call of
    each step is the analysis field.
    """
    orig = pa_twin.relative_errors
    count = {"i": 0}

    def wrapped(pred, true, mask, ref_mean=None):
        if count["i"] % 3 == 0:
            store.append(np.asarray(pred[0], dtype=np.float32).copy())
        count["i"] += 1
        return orig(pred, true, mask, ref_mean)

    pa_twin.relative_errors = wrapped
    try:
        yield
    finally:
        pa_twin.relative_errors = orig


def correct(est: PBDW, background: np.ndarray, readings: np.ndarray) -> np.ndarray:
    """PBDW with offset: background (N, k) fluid-point vectors, readings (m, k). Returns (N, k)."""
    d = readings - np.asarray(est.L @ background)
    return background + est.Z @ (est.S @ d) + est.Q @ (est.T @ d)
