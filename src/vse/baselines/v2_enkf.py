"""Thin wrapper around the imported v2 phase-amplitude ROM and its EnKF twin.

Everything numerical comes from ``vdt`` (unchanged copy of viv-digital-twin v2):
``build_phase_amp`` and ``pa_rollout`` (v2 E1), ``tune``, ``Twins.pa_settings``,
``run_pa_twin``, ``spinup_mask``, ``coverages``, ``reconvergence_lag`` and
``window``/``window_mean`` (v2 E2). This module only composes them in the order
of ``vdt.experiments.e2_v2.run`` for the phase-amplitude twin, so that the v2
numbers are recomputed with v2 code on the imported data.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

import vdt.experiments.e2_v2 as e2v2
from vdt.config import Config as V2Config
from vdt.experiments.e1_v2 import build_phase_amp, pa_rollout
from vdt.experiments.e2_twin import spinup_mask
from vdt.rom.data import Series
from vdt.rom.phase_amp import PhaseAmpROM
from vdt.rom.rollout import evaluate
from vdt.twin.pa_twin import PASettings, pa_open_loop, run_pa_twin
from vdt.twin.scenarios import TwinOutput
from vdt.twin.sensors import SensorSet


def fit_rom(v2: V2Config, train: list[Series], mask: np.ndarray) -> PhaseAmpROM:
    """The v2 phase-amplitude ROM fitted on the training split of ``train`` (v2 E1 code).

    ``mask``: (ny, nx) masked grid points (the sampling mask stored with the runs).
    """
    return build_phase_amp(v2, sorted(train, key=lambda s: float(s.ur[0])), mask)


def settings(v2: V2Config, train_ur: list[float], N: int, q: float, a: float) -> PASettings:
    """v2 filter settings (``Twins.pa_settings`` of v2, called with the v2 config)."""
    host = SimpleNamespace(cfg=v2, urs=list(train_ur))
    return e2v2.Twins.pa_settings(host, N, q, a)  # type: ignore[arg-type]


class _PAOnly:
    """Duck-typed stand-in for ``e2_v2.Twins`` that runs only the phase-amplitude twin."""

    def __init__(self, v2: V2Config, rom: PhaseAmpROM, train_ur: list[float]) -> None:
        self.v2, self.rom, self.urs = v2, rom, train_ur

    def run(
        self, kind: str, truth: Series, sensors: SensorSet, N: int, seed: int, q: float, a: float
    ) -> TwinOutput:
        assert kind == "pa"
        return run_pa_twin(self.rom, truth, sensors, settings(self.v2, self.urs, N, q, a), seed)


def tune(v2: V2Config, rom: PhaseAmpROM, train: list[Series]) -> dict[str, Any]:
    """v2 tuning of (Ur random-walk step, RTPS) on the stitched training step (v2 ``tune``)."""
    urs = [float(s.ur[0]) for s in train]
    kinds = e2v2.KINDS
    try:
        e2v2.KINDS = ("pa",)
        return e2v2.tune(v2, _PAOnly(v2, rom, urs), train)["pa"]  # type: ignore[arg-type]
    finally:
        e2v2.KINDS = kinds


def rom_rollouts(v2: V2Config, rom: PhaseAmpROM, cases: list[Series]) -> list[dict[str, Any]]:
    """v2 E1 closed-loop protocol for each case: warm-up window, then free run to the end."""
    W, H = v2.rom.warmup_steps, v2.rom.horizons_cycles
    out = []
    for s in cases:
        ro = pa_rollout(rom, s, W)
        ev = evaluate(ro, rom.pod.mask, H, v2.rom.amp_cycles)
        out.append(
            {
                "label": s.label,
                "ur": float(s.ur[0]),
                "field_err": ev["field_err"],
                "field_err_aligned": ev["field_err_aligned"],
                "y": ev["y"],
                "y_pred": ro.y_pred,
                "y_true": ro.y_true,
            }
        )
    return out


def run_twin(
    v2: V2Config,
    rom: PhaseAmpROM,
    train_ur: list[float],
    truth: Series,
    sensors: SensorSet,
    seed: int,
    q: float,
    a: float,
    N: int | None = None,
) -> TwinOutput:
    """One run of the v2 phase-amplitude twin (v2 ``run_pa_twin``)."""
    N = v2.twin_v2.ensemble if N is None else N
    return run_pa_twin(rom, truth, sensors, settings(v2, train_ur, N, q, a), seed)


def truth_seed(v2: V2Config, i: int) -> int:
    """Seed of the i-th truth repetition (v2 ``e2_v2.run``)."""
    return v2.seed + 104729 * i + 3


def evaluate_truth(
    v2: V2Config,
    rom: PhaseAmpROM,
    train_ur: list[float],
    truths: dict[str, Series],
    q: float,
    a: float,
    keep: int = 1,
) -> dict[str, Any]:
    """v2 E2 evaluation of the phase-amplitude twin on T1 to T3 (20 seeds, default sensors)."""
    from vse.twin.scenarios import evaluate_scenarios

    res = evaluate_scenarios(
        v2,
        truths,
        lambda s, sens, seed: run_twin(v2, rom, train_ur, s, sens, seed, q, a),
        keep=keep,
    )
    for name in ("T1", "T2", "T3"):
        s = truths[name]
        ol = pa_open_loop(rom, s, v2.rom.warmup_steps, float(s.ur[0]))
        o = res["_outputs"][name][0]
        res[name]["field_err_open"] = float(
            np.nanmean(ol["field_err"][spinup_mask(o, s.period, v2.twin.spinup_cycles)])
        )
    return res
