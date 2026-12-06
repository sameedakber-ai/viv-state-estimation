"""E1 v2: the phase-amplitude ROM against the v1 baselines on one closed-loop protocol.

Every model starts from the same warm-up window (the first ``warmup_steps``
snapshots of the run) and then runs without data to the end of the run. The
v1 models (DMD, POD-LSTM, CAE-LSTM) are the frozen v1 weights. Reported per
model and group: raw, phase-aligned and fluctuation-normalised field errors
against horizon, y amplitude and frequency errors, and the phase drift of y.
Rollouts at the training Ur (held-out end of each training run) are labelled
post hoc for the v1 models (added after v1 results were seen).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from vdt.config import Config
from vdt.experiments.common import Paths, write_json
from vdt.experiments.e1_rom import ALL_MODELS, fit_or_load, load_group, rollout_case, train_val
from vdt.rom.data import Series
from vdt.rom.phase_amp import PhaseAmpROM
from vdt.rom.rollout import Rollout, evaluate

log = logging.getLogger(__name__)
MODELS = (*ALL_MODELS, "phase_amp")


def build_phase_amp(cfg: Config, train: list[Series], mask: np.ndarray) -> PhaseAmpROM:
    """Phase-amplitude ROM fitted on the training split of the given training runs."""
    tr, _ = train_val(cfg, train)
    c = cfg.rom_v2
    x = np.linspace(cfg.sampling.x0, cfg.sampling.x1, cfg.sampling.nx)
    return PhaseAmpROM.build(
        tr, mask, x, cfg.rom.pod_energy, c.harmonics, c.ur_grid(), c.kernel, c.reference, c.scaled
    )


def pa_rollout(rom: PhaseAmpROM, s: Series, warm: int) -> Rollout:
    f, y = rom.rollout_fields(s.field[:warm], s.y[:warm], float(s.ur[0]), s.dt, len(s) - warm)
    return Rollout(
        field_pred=f,
        field_true=s.field[warm:],
        y_pred=y,
        y_true=s.y[warm:],
        dt=s.dt,
        steps_per_cycle=s.steps_per_cycle(),
    )


def _metrics(ev: dict[str, Any]) -> dict[str, Any]:
    return {
        k: ev[k] for k in ("field_err", "field_err_aligned", "field_err_fluct", "y", "phase_drift")
    }


def _median(v: list[float]) -> float:
    a = [x for x in v if np.isfinite(x)]
    return float(np.median(a)) if a else float("nan")


def summarise(cases: list[dict[str, Any]], H: list[int], models: list[str]) -> dict[str, Any]:
    out = {}
    for m in models:
        out[m] = {
            q: {h: _median([c["models"][m][q][h] for c in cases]) for h in H}
            for q in ("field_err", "field_err_aligned", "field_err_fluct", "phase_drift")
        }
        out[m]["amp_err"] = _median([c["models"][m]["y"]["amp_err"] for c in cases])
        out[m]["freq_err"] = _median([c["models"][m]["y"]["freq_err"] for c in cases])
    return out


def run(
    cfg: Config,
    paths: Paths,
    tag: str = "v2_8ur",
    train: list[Series] | None = None,
    models: dict[str, Any] | None = None,
    with_cae: bool = True,
) -> dict[str, Any]:
    """Evaluate all models; ``tag`` names the output (results/v2/e1_<tag>.json)."""
    train = train if train is not None else load_group(cfg, paths, "train")
    v1 = models if models is not None else fit_or_load(cfg, paths, train, with_cae)["roms"]
    mask = v1["pod_lstm"].encoder.mask
    models = [m for m in ALL_MODELS if m in v1] + ["phase_amp"]
    t0 = time.time()
    pa = build_phase_amp(cfg, train, mask)
    fit_s = time.time() - t0
    out_dir = paths.models
    np.savez_compressed(out_dir / f"phase_amp_{tag}.npz", **pa.to_npz())
    W, H = cfg.rom.warmup_steps, cfg.rom.horizons_cycles
    res: dict[str, Any] = {
        "tag": tag,
        "train_ur": [float(s.ur[0]) for s in train],
        "phase_amp": {"fit_seconds": fit_s, "pod_r": pa.pod.r, "resid_y": pa.resid_y},
    }
    rel = pa.reliability()
    res["reliability"] = {k: np.asarray(v)[::20].tolist() for k, v in rel.items()}

    def roll(name: str, s: Series) -> Rollout:
        return pa_rollout(pa, s, W) if name == "phase_amp" else rollout_case(v1[name], s, W)

    cases: dict[str, list[dict[str, Any]]] = {"interp": [], "extrap": []}
    for group in ("interp", "extrap"):
        for s in load_group(cfg, paths, group):
            case = {"label": s.label, "ur": float(s.ur[0]), "models": {}}
            for name in models:
                t1 = time.perf_counter()
                ro = roll(name, s)
                ev = evaluate(ro, mask, H, cfg.rom.amp_cycles)
                case["models"][name] = _metrics(ev) | {
                    "wall_per_step": (time.perf_counter() - t1) / len(ro.y_pred),
                    "e_full": ev["e_full"][::2].tolist(),
                }
            cases[group].append(case)
    # in distribution: held-out end of each training run
    _, va = train_val(cfg, train)
    hv = [h for h in H if h <= 5]
    val_cases = []
    for s, v in zip(train, va, strict=True):
        sv = s.slice(len(s) - len(v) - W, len(s))
        case = {"label": s.label, "ur": float(s.ur[0]), "models": {}}
        for name in models:
            case["models"][name] = _metrics(evaluate(roll(name, sv), mask, hv, 5))
        val_cases.append(case)
    res["cases"] = cases
    res["summary"] = {g: summarise(c, H, models) for g, c in cases.items()}
    res["summary"]["train_heldout"] = summarise(val_cases, hv, models)
    res["train_heldout_note"] = "post hoc for the v1 models"
    t = cfg.targets
    gates = {}
    for m in models:
        b = res["summary"]["interp"][m]
        gates[m] = {
            "field_err_5": b["field_err"][5],
            "field_err_5_aligned": b["field_err_aligned"][5],
            "amp_err": b["amp_err"],
            "freq_err_10": b["freq_err"],
            "pass": bool(
                b["field_err"][5] <= t.rom_field_err_5
                and b["amp_err"] <= t.rom_amp_err
                and b["freq_err"] <= t.rom_freq_err_10
            ),
        }
    res["gates"] = gates
    write_json(paths.results / "v2" / f"e1_{tag}.json", res)
    log.info("E1 v2 (%s) gates %s", tag, gates)
    return res
