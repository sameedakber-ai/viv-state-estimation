"""E0: data provenance, v2 reproduction gate and toy validations.

1. SHA-256 of the imported data against data/MANIFEST.sha256.
2. v2 recomputed with the imported v2 code on the imported data, for both v2
   training sets (8 and 12 values of Ur): phase-amplitude ROM fit, closed-loop
   rollouts at the interpolation Ur, filter tuning on the stitched training
   step, the twin on T1 to T3 (20 seeds) and virtual sensing with 8 probes.
   Gate: the median amplitude error at unseen Ur and the T2 lag match the
   values stored by v2 (data/v2_stored.json) within 1 % relative.
3. PBDW toy and latent-SDE VI toy (toys/).

The recomputed v2 results are the baseline of E1 to E3 (results/v2_baseline_*.json).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from toys import pbdw_toy, vdp_sde_toy
from vdt.experiments.e2_twin import spinup_mask
from vdt.rom.phase_amp import PhaseAmpROM
from vdt.twin.sensors import SensorSet
from vse import io
from vse.baselines import v2_enkf as B
from vse.experiments.common import ROOT, Context, log, read_json, write_json

TAGS = {"v2_8ur": "train_ur", "v2_12ur": "all"}


def v2_rom(ctx: Context, tag: str) -> tuple[PhaseAmpROM, list]:
    """The v2 ROM of one training set, fitted once and cached (results/cache)."""
    train = ctx.train()
    if tag == "v2_8ur":
        keep = {round(u, 4) for u in ctx.v2.cases.train_ur}
        train = [s for s in train if round(float(s.ur[0]), 4) in keep]
    path = ctx.cache_dir / f"phase_amp_{tag}.npz"
    if path.exists():
        with np.load(path) as z:
            return PhaseAmpROM.from_npz(z), train
    rom = B.fit_rom(ctx.v2, train, ctx.mask)
    np.savez_compressed(path, **rom.to_npz())
    return rom, train


def v2_baseline(ctx: Context, tag: str) -> dict[str, Any]:
    """Recompute the v2 phase-amplitude results of one training set (cached JSON)."""
    out_path = ctx.results / f"v2_baseline_{tag}.json"
    if out_path.exists():
        return read_json(out_path)
    v2 = ctx.v2
    t0 = time.time()
    rom, train = v2_rom(ctx, tag)
    urs = [float(s.ur[0]) for s in train]
    cases = [ctx.series(lab) for lab in ctx.groups.interp]
    ro = B.rom_rollouts(v2, rom, cases)
    res: dict[str, Any] = {"tag": tag, "train_ur": urs}
    res["rollouts"] = [
        {k: r[k] for k in ("label", "ur", "field_err", "field_err_aligned", "y")} for r in ro
    ]
    res["amp_err_median"] = float(np.median([r["y"]["amp_err"] for r in ro]))
    res["field_err_5_median"] = float(np.median([r["field_err"][5] for r in ro]))
    log.info("v2 %s rollouts: amp err median %.5f", tag, res["amp_err_median"])
    tu_path = ctx.cache_dir / f"v2_tune_{tag}.json"
    if tu_path.exists():
        tu = read_json(tu_path)
    else:
        tu = B.tune(v2, rom, train)
        write_json(tu_path, tu)
    q, a = tu["chosen"]["ur_noise"], tu["chosen"]["rtps"]
    res["tuning"] = tu
    truths = {n: ctx.series(n) for n in ("T1", "T2", "T3")}
    ev = B.evaluate_truth(v2, rom, urs, truths, q, a)
    outs = ev.pop("_outputs")
    res["truth"] = ev
    series = {}
    for name, lst in outs.items():
        o = lst[0]
        for f in (
            "ts",
            "ur_true",
            "ur_mean",
            "ur_lo",
            "ur_hi",
            "y_true",
            "y_mean",
            "obs",
            "pred_lo",
            "pred_hi",
            "field_err",
        ):
            series[f"{name}_{f}"] = getattr(o, f)
    np.savez_compressed(ctx.results / f"v2_baseline_{tag}_series.npz", **series)
    # virtual sensing with 8 probes (T1, probes only; v2 seeds and window)
    tw = v2.twin
    s1 = truths["T1"]
    sens = SensorSet(probes=tuple(tw.sensor_order[:8]), use_y=False)
    errs = []
    for i in range(tw.study_seeds):
        o = B.run_twin(v2, rom, urs, s1, sens, v2.seed + 15485863 * 9 + i, q, a)
        errs.append(float(np.mean(o.field_err[spinup_mask(o, s1.period, tw.t1_window[0])])))
    res["virtual_sensing_k8"] = float(np.median(errs))
    res["seconds"] = time.time() - t0
    write_json(out_path, res)
    return res


def _job(cfg_path: str, job: str) -> Any:
    """One E0 job in a single-threaded worker process."""
    import torch
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    torch.set_num_threads(1)
    ctx = Context(Path(cfg_path))
    t0 = time.time()
    if job in TAGS:
        return v2_baseline(ctx, job)
    path = ctx.cache_dir / f"{job}.json"
    if path.exists():
        return read_json(path)
    out = (pbdw_toy.run() if job == "pbdw_toy" else vdp_sde_toy.run()) | {
        "seconds": time.time() - t0
    }
    write_json(path, out)
    return out


def run(ctx: Context) -> dict[str, Any]:
    cfg = ctx.cfg
    jobs = ["v2_8ur", "v2_12ur", "vdp_toy", "pbdw_toy"]
    workers = int(cfg.compute.threads)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
        futs = {j: ex.submit(_job, str(ctx.cfg_path), j) for j in jobs}
        done = {j: f.result() for j, f in futs.items()}
    out: dict[str, Any] = {}
    bad = io.verify_manifest(ctx.data, ROOT / "data" / "MANIFEST.sha256")
    out["manifest_mismatches"] = bad
    if bad:
        raise RuntimeError(f"imported data do not match the manifest: {bad}")
    stored = read_json(ROOT / "data" / "v2_stored.json")["values"]
    tol = cfg.e0.repro_rel_tol
    repro = {}
    for tag in TAGS:
        b = done[tag]
        s = stored[tag]
        pairs = {
            "amp_err_median": (b["amp_err_median"], s["e1_phase_amp_interp_amp_err_median"]),
            "T2_lag_median_cycles": (
                b["truth"]["T2"]["lag_median_cycles"],
                s["e2_pa_T2_lag_median_cycles"],
            ),
            "field_err_5_median": (
                b["field_err_5_median"],
                s["e1_phase_amp_interp_field_err_5_median"],
            ),
            "T1_cov_y": (b["truth"]["T1"]["coverage"]["y"], s["e2_pa_coverage_y"]["T1"]),
            "T2_cov_y": (b["truth"]["T2"]["coverage"]["y"], s["e2_pa_coverage_y"]["T2"]),
            "T3_ur_track_err": (
                b["truth"]["T3"]["ur_track_err_median"],
                s["e2_pa_T3_ur_track_err_median"],
            ),
            "virtual_sensing_k8": (b["virtual_sensing_k8"], s["e2_pa_virtual_sensing_k8"]),
        }
        repro[tag] = {
            k: {"recomputed": v, "stored": w, "rel_diff": abs(v - w) / abs(w)}
            for k, (v, w) in pairs.items()
        }
    out["v2_repro"] = repro
    g12 = repro["v2_12ur"]
    out["gates"] = {
        "v2_amp_err": g12["amp_err_median"]["rel_diff"] <= tol,
        "v2_T2_lag": g12["T2_lag_median_cycles"]["rel_diff"] <= tol,
    }
    pt, vt = done["pbdw_toy"], done["vdp_toy"]
    out["pbdw_toy"], out["vdp_toy"] = pt, vt
    out["gates"] |= {f"pbdw_{k}": bool(v) for k, v in pt["gates"].items()}
    out["gates"] |= {f"vdp_{k}": bool(v) for k, v in vt["pass"].items()}
    out["all_pass"] = all(out["gates"].values())
    write_json(ctx.results / "e0.json", out)
    log.info("E0 gates: %s", out["gates"])
    return out
