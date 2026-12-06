"""E1: reduced-order models trained across Ur and judged on closed-loop rollouts.

Models (all predict the masked vorticity field and y, conditioned on Ur):
- DMD: one linear operator per training Ur on the POD state, nearest Ur at test time;
- POD-LSTM: POD (>= ``pod_energy`` of the fluctuation energy) + LSTM;
- CAE-LSTM: convolutional autoencoder (latent size chosen on validation) + LSTM.

Training uses the first part of each training run; the rest (by time) is the
validation split. Interpolation and extrapolation runs are used only here, for
evaluation, from the same warm-up window for every model.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import numpy as np
import torch

from vdt.cache import hash_payload
from vdt.config import Config, to_dict
from vdt.experiments.common import Paths, campaign_specs, make_simulator, write_json
from vdt.rom.cae_lstm import CAEEncoder, ConvAE, choose_latent, train_cae
from vdt.rom.data import Scaler, Series, series_from_run, split_by_time
from vdt.rom.dmd import DMDDynamics
from vdt.rom.pod_lstm import POD, LatentROM
from vdt.rom.rollout import Rollout, evaluate
from vdt.rom.training import LSTMDynamics, TrainSet, train_lstm

log = logging.getLogger(__name__)

DL_MODELS = ("pod_lstm", "cae_lstm")
ALL_MODELS = ("dmd", "pod_lstm", "cae_lstm")


# --------------------------------------------------------------------------- data


def load_group(cfg: Config, paths: Paths, group: str) -> list[Series]:
    sim = make_simulator(cfg, paths)
    out = []
    for spec in campaign_specs(cfg)[group]:
        res = sim.run(spec)  # cached
        data = sim.load_data(res, (cfg.rom.field,))
        out.append(series_from_run(res, data, cfg.rom.field))
    return out


def train_val(cfg: Config, train: list[Series]) -> tuple[list[Series], list[Series]]:
    pairs = [split_by_time(s, cfg.rom.val_fraction) for s in train]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _val_with_warmup(x_tr: np.ndarray, x_val: np.ndarray, warm: int) -> np.ndarray:
    """Validation sequence preceded by the last ``warm`` training states (teacher forcing)."""
    return np.vstack([x_tr[-warm:], x_val])


# --------------------------------------------------------------------------- models


def manifest_key(cfg: Config, train: list[Series]) -> str:
    return hash_payload(
        {
            "rom": to_dict(cfg.rom),
            "seed": cfg.seed,
            "data": [(s.label, len(s), float(s.field[::50].sum())) for s in train],
        }
    )


def _lstm(cfg: Config, n_x: int, urs: list[float]) -> LSTMDynamics:
    lc = cfg.rom.lstm
    return LSTMDynamics(n_x, lc.hidden, lc.layers, float(np.mean(urs)), float(np.std(urs)))


def _train_dyn(
    cfg: Config, xs_tr: list[np.ndarray], xs_val: list[np.ndarray], urs: list[float], seed: int
) -> tuple[LSTMDynamics, dict]:
    lc, W = cfg.rom.lstm, cfg.rom.warmup_steps
    model = _lstm(cfg, xs_tr[0].shape[1], urs)
    val = TrainSet([_val_with_warmup(a, b, W) for a, b in zip(xs_tr, xs_val, strict=True)], urs)
    t0 = time.time()
    tl = train_lstm(
        model,
        TrainSet(xs_tr, urs),
        val,
        lr=lc.lr,
        batch=lc.batch,
        tf_epochs=lc.tf_epochs,
        ss_epochs=lc.ss_epochs,
        seq_len=lc.seq_len,
        rollout_max=lc.rollout_max,
        warm=W,
        weight_decay=lc.weight_decay,
        grad_clip=lc.grad_clip,
        batches_per_epoch=lc.batches_per_epoch,
        input_noise=lc.input_noise,
        val_every=lc.val_every,
        val_steps=lc.val_steps,
        seed=seed,
    )
    info = {
        "tf_loss": tl.tf_loss,
        "ro_loss": tl.ro_loss,
        "val": tl.val,
        "best_epoch": tl.best_epoch,
        "best_val": tl.best_val,
        "train_seconds": time.time() - t0,
    }
    return model, info


def fit_or_load(
    cfg: Config, paths: Paths, train: list[Series], with_cae: bool = True
) -> dict[str, Any]:
    """Train every model (or load the saved weights if the manifest matches).

    ``with_cae`` False skips the autoencoder (v2 data ablation).
    """
    torch.set_num_threads(cfg.compute.torch_threads)
    d = paths.models
    d.mkdir(parents=True, exist_ok=True)
    key = manifest_key(cfg, train)
    man_path = d / "manifest.json"
    tr, va = train_val(cfg, train)
    urs = [float(s.ur[0]) for s in train]
    mask = _mask_of(paths, cfg, train)
    have = man_path.exists() and json.loads(man_path.read_text()).get("key") == key
    info: dict[str, Any] = json.loads(man_path.read_text()) if have else {"key": key}

    # ---- POD
    if have:
        with np.load(d / "pod.npz") as z:
            pod = POD.from_npz(z)
    else:
        t0 = time.time()
        pod = POD.fit(np.concatenate([s.field for s in tr]), mask, cfg.rom.pod_energy)
        np.savez_compressed(d / "pod.npz", **pod.to_npz())
        info["pod"] = {"r": pod.r, "seconds": time.time() - t0}
    sc_pod = _scaler(
        d / "scaler_pod.json", have, lambda: _fit_scaler(pod, tr, cfg.rom.pod_common_scale)
    )
    xs_tr_pod = [sc_pod.fwd(np.column_stack([pod.encode(s.field), s.y])) for s in tr]
    xs_va_pod = [sc_pod.fwd(np.column_stack([pod.encode(s.field), s.y])) for s in va]

    # ---- DMD
    dmd = DMDDynamics.fit(xs_tr_pod, urs, cfg.rom.dmd.rank)

    # ---- POD-LSTM
    if have:
        dyn_pod = _lstm(cfg, pod.r + 1, urs)
        dyn_pod.load_state_dict(torch.load(d / "pod_lstm.pt"))
        dyn_pod.eval()
    else:
        dyn_pod, info["pod_lstm"] = _train_dyn(cfg, xs_tr_pod, xs_va_pod, urs, cfg.seed + 1)
        torch.save(dyn_pod.state_dict(), d / "pod_lstm.pt")

    if not with_cae:
        if not have:
            man_path.write_text(json.dumps(info, indent=1))
        roms = {
            "dmd": LatentROM("dmd", pod, sc_pod, dmd),
            "pod_lstm": LatentROM("pod_lstm", pod, sc_pod, dyn_pod),
        }
        return {"roms": roms, "info": info, "pod": pod, "train_x": {"pod": xs_tr_pod}}
    # ---- CAE
    cc = cfg.rom.cae
    if have:
        lat = int(info["cae"]["latent"])
        cae_state = torch.load(d / "cae.pt")
        model = ConvAE(*mask.shape, cc.channels, lat)
        model.load_state_dict(cae_state["model"])
        model.eval()
        cae = CAEEncoder(
            model=model, mask=mask, mean=cae_state["mean"].numpy(), std=float(cae_state["std"])
        )
    else:
        f_tr = np.concatenate([s.field[:: cc.snapshot_stride] for s in tr])
        f_va = np.concatenate([s.field for s in va])
        cands, errs = {}, {}
        for lat in cc.latent_candidates:
            t0 = time.time()
            enc, lg = train_cae(
                f_tr, f_va, mask, cc.channels, lat, cc.epochs, cc.lr, cc.batch, cfg.seed + 10 + lat
            )
            cands[lat] = enc
            errs[lat] = lg["val_rel_err"]
            info.setdefault("cae_candidates", {})[str(lat)] = {
                "val_rel_err": lg["val_rel_err"],
                "best_val_mse": lg["best_val_mse"],
                "seconds": time.time() - t0,
                "history": lg["history"],
            }
        lat = choose_latent(errs, cc.latent_slack)
        cae = cands[lat]
        info["cae"] = {"latent": lat}
        torch.save(
            {
                "model": cae.model.state_dict(),
                "mean": torch.tensor(cae.mean),
                "std": torch.tensor(cae.std),
            },
            d / "cae.pt",
        )
    sc_cae = _scaler(d / "scaler_cae.json", have, lambda: _fit_scaler(cae, tr))
    xs_tr_cae = [sc_cae.fwd(np.column_stack([cae.encode(s.field), s.y])) for s in tr]
    xs_va_cae = [sc_cae.fwd(np.column_stack([cae.encode(s.field), s.y])) for s in va]
    if have:
        dyn_cae = _lstm(cfg, cae.r + 1, urs)
        dyn_cae.load_state_dict(torch.load(d / "cae_lstm.pt"))
        dyn_cae.eval()
    else:
        dyn_cae, info["cae_lstm"] = _train_dyn(cfg, xs_tr_cae, xs_va_cae, urs, cfg.seed + 2)
        torch.save(dyn_cae.state_dict(), d / "cae_lstm.pt")
    if not have:
        man_path.write_text(json.dumps(info, indent=1))
    roms = {
        "dmd": LatentROM("dmd", pod, sc_pod, dmd),
        "pod_lstm": LatentROM("pod_lstm", pod, sc_pod, dyn_pod),
        "cae_lstm": LatentROM("cae_lstm", cae, sc_cae, dyn_cae),
    }
    return {"roms": roms, "info": info, "pod": pod, "train_x": {"pod": xs_tr_pod, "cae": xs_tr_cae}}


def _mask_of(paths: Paths, cfg: Config, train: list[Series]) -> np.ndarray:
    sim = make_simulator(cfg, paths)
    return sim.grid.mask


def _fit_scaler(enc: Any, tr: list[Series], common: bool = False) -> Scaler:
    """Scaler of [latent, y]; POD coefficients share one scale (energy weighting)."""
    x = np.vstack([np.column_stack([enc.encode(s.field), s.y]) for s in tr])
    return Scaler.fit(x, common=enc.r if common else 0)


def _scaler(path, have: bool, fit) -> Scaler:
    if have and path.exists():
        return Scaler.from_json(json.loads(path.read_text()))
    sc = fit()
    path.write_text(json.dumps(sc.to_json()))
    return sc


# --------------------------------------------------------------------------- evaluation


def rollout_case(rom: LatentROM, s: Series, warm: int) -> Rollout:
    x_true = rom.to_x(s.field, s.y)
    pred = rom.rollout(x_true[:warm], float(s.ur[0]), len(s) - warm)
    f, y = rom.from_x(pred)
    return Rollout(
        field_pred=f,
        field_true=s.field[warm:],
        y_pred=y,
        y_true=s.y[warm:],
        dt=s.dt,
        steps_per_cycle=s.steps_per_cycle(),
    )


def validation_rollouts(
    cfg: Config, train: list[Series], roms: dict[str, LatentROM]
) -> dict[str, Any]:
    """Post hoc: closed-loop rollouts on the validation split of each training run.

    Added after the test results were seen. Each rollout starts from the last
    ``warmup_steps`` training snapshots of the run and covers its validation
    part (the Ur was seen in training, the time window was not). Median over runs.
    """
    W = cfg.rom.warmup_steps
    _, va = train_val(cfg, train)
    horizons = [h for h in cfg.rom.horizons_cycles if h <= 5]
    out: dict[str, Any] = {"note": "post hoc", "horizons": horizons}
    for name in ALL_MODELS:
        errs: dict[int, list[float]] = {h: [] for h in horizons}
        amp, freq = [], []
        for s, v in zip(train, va, strict=True):
            sv = s.slice(len(s) - len(v) - W, len(s))
            ev = evaluate(rollout_case(roms[name], sv, W), roms[name].encoder.mask, horizons, 5)
            for h in horizons:
                errs[h].append(ev["field_err"][h])
            amp.append(ev["y"]["amp_err"])
            freq.append(ev["y"]["freq_err"])
        out[name] = {
            "field_err": {h: _median(errs[h]) for h in horizons},
            "amp_err": _median(amp),
            "freq_err": _median(freq),
        }
    return out


def _median(vals: list[float]) -> float:
    v = [x for x in vals if np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    train = load_group(cfg, paths, "train")
    models = fit_or_load(cfg, paths, train)
    roms: dict[str, LatentROM] = models["roms"]
    mask = roms["pod_lstm"].encoder.mask
    W, H = cfg.rom.warmup_steps, cfg.rom.horizons_cycles
    res: dict[str, Any] = {"cases": {}, "info": _strip(models["info"])}
    pod: POD = models["pod"]
    res["pod"] = {"r": pod.r, "energy": pod.energy_fraction()[:300].tolist()}
    showcase: dict[str, Any] = {}
    for group in ("interp", "extrap"):
        for s in load_group(cfg, paths, group):
            case = {"group": group, "ur": float(s.ur[0]), "period": s.period, "models": {}}
            for name in ALL_MODELS:
                t0 = time.perf_counter()
                ro = rollout_case(roms[name], s, W)
                wall = (time.perf_counter() - t0) / max(1, len(ro.y_pred))
                ev = evaluate(ro, mask, H, cfg.rom.amp_cycles)
                case["models"][name] = {
                    "field_err": ev["field_err"],
                    "field_err_fluct": ev["field_err_fluct"],
                    "y": ev["y"],
                    "phase_drift": ev["phase_drift"],
                    "e_full": ev["e_full"][::2].tolist(),
                    "wall_per_step": wall,
                }
                if group == "interp" and not showcase.get(name):
                    showcase[name] = {"label": s.label, "y_pred": ro.y_pred, "y_true": ro.y_true}
                    n5, n20 = (round(h * ro.steps_per_cycle) - 1 for h in (5, 20))
                    n20 = min(n20, len(ro.field_true) - 1)
                    showcase[name]["fields"] = np.stack([ro.field_pred[n5], ro.field_pred[n20]])
                    showcase["truth_fields"] = np.stack([ro.field_true[n5], ro.field_true[n20]])
                    showcase["dt"] = ro.dt
                    showcase["spc"] = ro.steps_per_cycle
            res["cases"][s.label] = case
    # ---- summaries and gates (interpolation cases, median over cases)
    summ: dict[str, Any] = {}
    for group in ("interp", "extrap"):
        cs = [c for c in res["cases"].values() if c["group"] == group]
        summ[group] = {
            name: {
                "field_err": {
                    h: _median([c["models"][name]["field_err"][h] for c in cs]) for h in H
                },
                "field_err_fluct": {
                    h: _median([c["models"][name]["field_err_fluct"][h] for c in cs]) for h in H
                },
                "amp_err": _median([c["models"][name]["y"]["amp_err"] for c in cs]),
                "freq_err": _median([c["models"][name]["y"]["freq_err"] for c in cs]),
                "phase_drift": {
                    h: _median([c["models"][name]["phase_drift"][h] for c in cs]) for h in H
                },
            }
            for name in ALL_MODELS
        }
    res["summary"] = summ
    res["post_hoc_validation"] = validation_rollouts(cfg, train, roms)
    best = min(DL_MODELS, key=lambda m: summ["interp"][m]["field_err"][5])
    t = cfg.targets
    b = summ["interp"][best]
    res["best_dl"] = best
    res["gates"] = {
        "field_err_5": {
            "value": b["field_err"][5],
            "target": t.rom_field_err_5,
            "pass": b["field_err"][5] <= t.rom_field_err_5,
        },
        "amp_err": {
            "value": b["amp_err"],
            "target": t.rom_amp_err,
            "pass": b["amp_err"] <= t.rom_amp_err,
        },
        "freq_err_10": {
            "value": b["freq_err"],
            "target": t.rom_freq_err_10,
            "pass": b["freq_err"] <= t.rom_freq_err_10,
        },
    }
    write_json(paths.results / "e1_rom.json", res)
    np.savez_compressed(
        paths.results / "e1_showcase.npz",
        **{
            f"{k}_{kk}": vv
            for k, v in showcase.items()
            if isinstance(v, dict)
            for kk, vv in v.items()
            if kk != "label"
        },
        truth_fields=showcase.get("truth_fields", np.zeros(0)),
        dt=showcase.get("dt", 0.0),
        spc=showcase.get("spc", 0.0),
        label=np.array(showcase.get("pod_lstm", {}).get("label", "")),
    )
    log.info("E1 best DL-ROM %s gates %s", best, res["gates"])
    return res


def _strip(info: dict[str, Any]) -> dict[str, Any]:
    """Manifest without long histories (they stay in data/models/manifest.json)."""
    out = {}
    for k, v in info.items():
        if isinstance(v, dict):
            out[k] = {kk: vv for kk, vv in v.items() if kk not in ("history", "tf_loss", "ro_loss")}
        else:
            out[k] = v
    return out
