"""Signal analysis of time series: cycles, amplitudes, settling, frequencies, force statistics.

All functions are pure. Times and lengths are non-dimensional (units of D/U and D).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.signal import hilbert


@dataclass(frozen=True)
class Cycles:
    """Per-cycle summary of an oscillating signal.

    Cycles are the intervals between successive upward crossings of the signal
    mean (taken over the analysed window).

    Attributes:
        t_start: (n,) start time of each cycle.
        period: (n,) duration of each cycle.
        amplitude: (n,) half of (max - min) within each cycle.
        mean: (n,) mean of the signal within each cycle.
    """

    t_start: np.ndarray
    period: np.ndarray
    amplitude: np.ndarray
    mean: np.ndarray

    def __len__(self) -> int:
        return len(self.period)


def upward_crossings(t: np.ndarray, x: np.ndarray, level: float) -> np.ndarray:
    """Times at which x crosses ``level`` upwards, by linear interpolation. Shape (m,)."""
    s = x - level
    idx = np.nonzero((s[:-1] < 0.0) & (s[1:] >= 0.0))[0]
    frac = -s[idx] / (s[idx + 1] - s[idx])
    return t[idx] + frac * (t[idx + 1] - t[idx])


def cycles(t: np.ndarray, x: np.ndarray, level: float | None = None) -> Cycles:
    """Split a signal into cycles at upward crossings of ``level`` (default: its mean)."""
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    lvl = float(np.mean(x)) if level is None else level
    tc = upward_crossings(t, x, lvl)
    if len(tc) < 2:
        empty = np.zeros(0)
        return Cycles(empty, empty, empty, empty)
    amps, means = [], []
    for a, b in itertools.pairwise(tc):
        m = (t >= a) & (t < b)
        seg = x[m]
        amps.append(0.5 * (seg.max() - seg.min()) if seg.size else 0.0)
        means.append(seg.mean() if seg.size else lvl)
    return Cycles(
        t_start=tc[:-1],
        period=np.diff(tc),
        amplitude=np.asarray(amps),
        mean=np.asarray(means),
    )


def is_settled(amplitude: np.ndarray, window: int, rel_tol: float, abs_tol: float) -> bool:
    """True if the last ``window + 1`` cycle amplitudes vary by less than the tolerance.

    The spread (max - min) of the amplitudes over the last ``window`` cycles must be
    below ``max(rel_tol * mean amplitude, abs_tol)``. The absolute floor handles
    responses so small that cycle-to-cycle noise exceeds 1 % of the amplitude.
    """
    a = np.asarray(amplitude, dtype=float)
    if len(a) < window + 1:
        return False
    last = a[-(window + 1) :]
    spread = float(last.max() - last.min())
    return spread <= max(rel_tol * float(last.mean()), abs_tol)


def settle_time(c: Cycles, window: int, rel_tol: float, abs_tol: float) -> float | None:
    """Earliest cycle start time from which the settling criterion holds (None if never)."""
    for i in range(window + 1, len(c) + 1):
        if is_settled(c.amplitude[:i], window, rel_tol, abs_tol):
            return float(c.t_start[i - window - 1])
    return None


def crossing_frequency(t: np.ndarray, x: np.ndarray) -> float:
    """Mean frequency from upward mean crossings (1 / mean period); NaN if < 2 crossings."""
    c = cycles(t, x)
    if len(c) == 0:
        return float("nan")
    return float(1.0 / np.mean(c.period))


def spectral_peak(t: np.ndarray, x: np.ndarray, pad: int = 8) -> float:
    """Frequency of the largest peak of the Hann-windowed, zero-padded spectrum.

    The peak location is refined by a parabola through the three highest bins.
    ``t`` must be uniformly spaced.
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float) - np.mean(x)
    dt = float(np.mean(np.diff(t)))
    n = len(x) * pad
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=n))
    freqs = np.fft.rfftfreq(n, dt)
    k = int(np.argmax(spec[1:]) + 1)
    if 1 <= k < len(spec) - 1:
        a, b, c = np.log(spec[k - 1 : k + 2] + 1e-300)
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
        return float(freqs[k] + shift * (freqs[1] - freqs[0]))
    return float(freqs[k])


@dataclass(frozen=True)
class ForceStats:
    """Statistics of the force coefficients over a window.

    Attributes:
        CD_mean: mean drag coefficient.
        CL_rms: root-mean-square of the lift coefficient about its mean.
        CL_amp: mean per-cycle lift amplitude.
        St: Strouhal number f_L D / U from the lift crossing frequency.
        n_cycles: number of lift cycles in the window.
    """

    CD_mean: float
    CL_rms: float
    CL_amp: float
    St: float
    n_cycles: int


def force_stats(t: np.ndarray, cd: np.ndarray, cl: np.ndarray) -> ForceStats:
    """Force statistics of the given window (U = D = 1, so f_L is the Strouhal number)."""
    c = cycles(t, cl)
    return ForceStats(
        CD_mean=float(np.mean(cd)),
        CL_rms=float(np.std(cl)),
        CL_amp=float(np.mean(c.amplitude)) if len(c) else float("nan"),
        St=float(1.0 / np.mean(c.period)) if len(c) else float("nan"),
        n_cycles=len(c),
    )


@dataclass(frozen=True)
class ResponseStats:
    """Statistics of the transverse displacement over a window.

    Attributes:
        A_mean: mean per-cycle amplitude A/D.
        A_max: largest per-cycle amplitude A/D.
        A_rms_sqrt2: sqrt(2) times the RMS of y about its mean (equals A for a sinusoid).
        f: response frequency (crossing frequency) f D / U.
        f_ratio: f / f_n.
        n_cycles: number of cycles in the window.
    """

    A_mean: float
    A_max: float
    A_rms_sqrt2: float
    f: float
    f_ratio: float
    n_cycles: int


def response_stats(t: np.ndarray, y: np.ndarray, f_n: float) -> ResponseStats:
    """Displacement statistics of the given window."""
    c = cycles(t, y)
    f = float(1.0 / np.mean(c.period)) if len(c) else float("nan")
    return ResponseStats(
        A_mean=float(np.mean(c.amplitude)) if len(c) else 0.0,
        A_max=float(np.max(c.amplitude)) if len(c) else 0.0,
        A_rms_sqrt2=float(np.sqrt(2.0) * np.std(y)),
        f=f,
        f_ratio=f / f_n,
        n_cycles=len(c),
    )


def instantaneous_phase(x: np.ndarray) -> np.ndarray:
    """Unwrapped phase of the analytic signal of x - mean(x), radians. Shape like x."""
    x = np.asarray(x, dtype=float)
    return np.unwrap(np.angle(hilbert(x - np.mean(x))))


def phase_drift_cycles(x_pred: np.ndarray, x_true: np.ndarray) -> np.ndarray:
    """Phase of the prediction minus phase of the truth, in cycles, over time.

    Both signals must share the same uniform time grid. Hilbert-transform end
    effects make the first and last few samples less reliable.
    """
    return (instantaneous_phase(x_pred) - instantaneous_phase(x_true)) / (2.0 * np.pi)
