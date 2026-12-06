"""Closed-loop rollout evaluation of a ROM against a held-out run.

Every model starts from the same warm-up window: the first ``warm`` snapshots of
the run, encoded by the model's own encoder and fed with teacher forcing. After
the warm-up the model runs on its own predictions to the end of the run.

Metrics (frozen before training; see docs/DECISIONS.md):

- field error e(t) = ||w_pred(t) - w(t)||_2 / ||w(t)||_2 over fluid points
  (full-field normalisation; the fluctuation-normalised error, with w - mean(w)
  in the denominator, is reported alongside);
- error at horizon h cycles: mean of e(t) over the cycle (h - 1, h], with the
  cycle length set by the run's measured response period;
- y amplitude and frequency errors over the first ``n_cycles`` cycles of the
  rollout (per-cycle amplitude and mean-crossing frequency);
- phase drift of y at horizon h (Hilbert phase difference, cycles).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vdt.postprocess import cycles, phase_drift_cycles


@dataclass
class Rollout:
    """Prediction and truth after the warm-up window.

    Attributes:
        field_pred, field_true: (n, ny, nx).
        y_pred, y_true: (n,).
        dt: snapshot interval; steps_per_cycle: response period / dt.
    """

    field_pred: np.ndarray
    field_true: np.ndarray
    y_pred: np.ndarray
    y_true: np.ndarray
    dt: float
    steps_per_cycle: float


def relative_errors(
    pred: np.ndarray, true: np.ndarray, mask: np.ndarray, ref_mean: np.ndarray | None = None
) -> np.ndarray:
    """Per-snapshot relative L2 error on fluid points. (n,).

    With ``ref_mean`` (ny, nx) the denominator is ||true - ref_mean|| instead of ||true||.
    """
    keep = ~mask
    num = np.linalg.norm((pred - true)[:, keep], axis=1)
    den_f = true if ref_mean is None else true - ref_mean[None]
    den = np.linalg.norm(den_f[:, keep], axis=1)
    return num / np.maximum(den, 1e-30)


def at_horizons(e: np.ndarray, steps_per_cycle: float, horizons: list[int]) -> dict[int, float]:
    """Mean of e over the cycle (h - 1, h] for each horizon h (NaN if the run is too short)."""
    out = {}
    for h in horizons:
        a, b = round((h - 1) * steps_per_cycle), round(h * steps_per_cycle)
        out[h] = float(np.mean(e[a:b])) if b <= len(e) and b > a else float("nan")
    return out


def aligned_errors(
    pred: np.ndarray,
    true: np.ndarray,
    mask: np.ndarray,
    steps_per_cycle: float,
    horizons: list[int],
) -> dict[int, float]:
    """Phase-aligned field error at each horizon (cycle (h - 1, h]).

    Within each evaluation cycle the prediction is shifted by the lag l (at
    most half a cycle either way) that minimises the mean relative error over
    the cycle: min_l mean_t ||pred(t + l) - true(t)|| / ||true(t)||. This
    removes a phase drift and keeps the error of shape and amplitude. Reported
    next to the raw error, not instead of it.
    """
    keep = ~mask
    P, T = pred[:, keep], true[:, keep]
    tn = np.linalg.norm(T, axis=1)
    L = round(steps_per_cycle / 2)
    out = {}
    for h in horizons:
        a, b = round((h - 1) * steps_per_cycle), round(h * steps_per_cycle)
        if b > len(T) or b <= a:
            out[h] = float("nan")
            continue
        best = np.inf
        for lag in range(-L, L + 1):
            lo, hi = max(a, -lag), min(b, len(P) - lag)
            if hi - lo < (b - a) // 2:
                continue
            t = np.arange(lo, hi)
            e = np.linalg.norm(P[t + lag] - T[t], axis=1) / np.maximum(tn[t], 1e-30)
            best = min(best, float(e.mean()))
        out[h] = best
    return out


def amp_freq_errors(
    y_pred: np.ndarray, y_true: np.ndarray, dt: float, n_steps: int
) -> dict[str, float]:
    """Relative errors of the mean cycle amplitude and crossing frequency over the first n_steps."""
    t = dt * np.arange(min(n_steps, len(y_true)))
    yp, yt = y_pred[: len(t)], y_true[: len(t)]
    level = float(np.mean(yt))
    cp, ct = cycles(t, yp, level=level), cycles(t, yt, level=level)
    if len(ct) < 2:
        return {
            "amp_err": float("nan"),
            "freq_err": float("nan"),
            "A_true": float("nan"),
            "A_pred": float("nan"),
            "f_true": float("nan"),
            "f_pred": float("nan"),
        }
    A_t, f_t = float(np.mean(ct.amplitude)), float(1.0 / np.mean(ct.period))
    A_p = float(np.mean(cp.amplitude)) if len(cp) >= 1 else 0.0
    f_p = float(1.0 / np.mean(cp.period)) if len(cp) >= 1 else 0.0
    return {
        "amp_err": abs(A_p - A_t) / A_t,
        "freq_err": abs(f_p - f_t) / f_t if f_p > 0 else 1.0,
        "A_true": A_t,
        "A_pred": A_p,
        "f_true": f_t,
        "f_pred": f_p,
    }


def phase_at_horizons(
    y_pred: np.ndarray, y_true: np.ndarray, steps_per_cycle: float, horizons: list[int]
) -> dict[int, float]:
    """|phase drift| of y in cycles, averaged over the cycle (h - 1, h]."""
    d = np.abs(phase_drift_cycles(y_pred, y_true))
    return at_horizons(d, steps_per_cycle, horizons)


def evaluate(r: Rollout, mask: np.ndarray, horizons: list[int], amp_cycles: int) -> dict:
    """All rollout metrics for one model on one run."""
    e_full = relative_errors(r.field_pred, r.field_true, mask)
    e_fluct = relative_errors(r.field_pred, r.field_true, mask, r.field_true.mean(axis=0))
    n_amp = round(amp_cycles * r.steps_per_cycle)
    return {
        "e_full": e_full,
        "e_fluct": e_fluct,
        "field_err": at_horizons(e_full, r.steps_per_cycle, horizons),
        "field_err_fluct": at_horizons(e_fluct, r.steps_per_cycle, horizons),
        "field_err_aligned": aligned_errors(
            r.field_pred, r.field_true, mask, r.steps_per_cycle, horizons
        ),
        "y": amp_freq_errors(r.y_pred, r.y_true, r.dt, n_amp),
        "phase_drift": phase_at_horizons(r.y_pred, r.y_true, r.steps_per_cycle, horizons),
    }
