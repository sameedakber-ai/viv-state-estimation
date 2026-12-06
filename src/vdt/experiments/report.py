"""Figures, results/summary.json and the generated documents.

README.md and docs/RESULTS_SUMMARY.md are rendered from Jinja2 templates in
docs/templates/ with the values of results/summary.json, so every number they
quote comes from the results. ``check_docs`` re-renders them, compares with
the files on disk and rejects numbers typed into the templates by hand.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import jinja2
import numpy as np

from vdt import plotting
from vdt.config import Config
from vdt.experiments.common import Paths, campaign_specs, make_simulator, read_json, write_json
from vdt.experiments.e0_verify import response_checks

log = logging.getLogger(__name__)

TEMPLATES = {"README.md": "README.md.j2", "docs/RESULTS_SUMMARY.md": "RESULTS_SUMMARY.md.j2"}
NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
# numbers that may appear in template prose: years, section numbers, small counts, fixed inputs
ALLOWED_NUMBERS = {str(n) for n in range(0, 13)} | {
    "100",
    "1996",
    "1997",
    "1999",
    "2004",
    "2006",
    "2009",
    "2010",
    "2013",
    "2014",
    "2015",
    "2021",
    "2022",
    "2023",
    "108354",
    "191",
    "12",
    "2D",
    "3D",
    "90",
    "20",
    "40",
    "50",
}


def _maybe(path: Path) -> Any:
    return read_json(path) if path.exists() else None


def gate(id_: str, name: str, target: str, value: str, passed: bool | None) -> dict[str, Any]:
    return {
        "id": id_,
        "name": name,
        "target": target,
        "value": value,
        "status": "n/a" if passed is None else ("pass" if passed else "FAIL"),
    }


def pct(v: float | None, nd: int = 1) -> str:
    return "n/a" if v is None or not np.isfinite(v) else f"{100 * v:.{nd}f} %"


def response_rows(cfg: Config, paths: Paths) -> dict[str, Any]:
    sim = make_simulator(cfg, paths)
    sp = campaign_specs(cfg)
    rows = []
    for g in ("train", "interp", "extrap"):
        for s in sp[g]:
            r = sim.cache.get(sim.cache_key(s))
            if r is not None:
                rows.append((g, r))
    rc = response_checks(cfg, [r for g, r in rows if g == "train"])
    allrows = []
    for g, r in rows:
        allrows.append(
            {
                "group": g,
                "ur": r.spec.ur,
                "A_mean": r.stats["A_mean"],
                "A_max": r.stats["A_max"],
                "f_ratio": r.stats["f_ratio"],
                "St_lift": r.stats.get("St_lift", float("nan")),
                "settled": r.settled,
                "label": r.spec.label,
                "wall_time": r.wall_time,
                "n_steps": r.n_steps,
                "t_record": r.t_record,
            }
        )
    rc["rows_all"] = sorted(allrows, key=lambda d: d["ur"])
    return rc


def build_summary(cfg: Config, paths: Paths) -> dict[str, Any]:
    e0 = _maybe(paths.results / "e0_verify.json")
    e1 = _maybe(paths.results / "e1_rom.json")
    e2 = _maybe(paths.results / "e2_twin.json")
    camp = _maybe(paths.results / "campaign.json")
    resp = response_rows(cfg, paths)
    s: dict[str, Any] = {
        "config": {
            "Re": cfg.flow.Re,
            "m_star": cfg.structure.mass_ratio,
            "zeta": cfg.structure.damping_ratio,
            "train_ur": cfg.cases.train_ur,
            "interp_ur": cfg.cases.interp_ur,
            "extrap_ur": cfg.cases.extrap_ur,
            "mesh": cfg.mesh.production,
            "dt": cfg.time.levels[cfg.time.production],
            "sample_interval": cfg.protocol.sample_interval,
        }
    }
    gates = []
    v, t = cfg.verification, cfg.targets
    if e0:
        b = e0["benchmark"]
        for k, lab in (("St", "St"), ("CD_mean", "mean CD"), ("CL_rms", "RMS CL")):
            gates.append(
                gate(
                    f"E0-{k}",
                    f"fixed cylinder {lab} vs reference {b[k]['ref']}",
                    f"within {pct(b[k]['tol'], 0)}",
                    f"{b[k]['value']:.4f} ({pct(b[k]['rel_err'])})",
                    b[k]["pass"],
                )
            )
        for key, lab in (
            ("fixed_mesh", "fixed, mesh"),
            ("fixed_time", "fixed, time step"),
            ("free_mesh", "free, mesh"),
            ("free_time", "free, time step"),
        ):
            for q, d in e0["checks"][key].items():
                gates.append(
                    gate(
                        f"E0-{key}-{q}",
                        f"{lab}: change in {q}",
                        f"< {pct(d['tol'], 0)}",
                        pct(d["rel_change"], 2),
                        d["pass"],
                    )
                )
        mq = e0["moving_mesh_quality"]
        gates.append(
            gate(
                "E0-mesh-quality",
                "moving mesh at peak displacement",
                f"non-orth <= {v.max_non_orth:g}, skewness <= {v.max_skewness:g}",
                f"{mq.get('max_non_orth', float('nan')):.1f}, "
                f"{mq.get('max_skewness', float('nan')):.2f}",
                mq["pass"],
            )
        )
        s["e0"] = e0
    if resp["rows"]:
        lo, hi = resp["A_peak_range"]
        gates.append(
            gate(
                "E0-lockin",
                "lock-in band exists (f/f_n near 1)",
                f"|f/f_n - 1| <= {v.lockin_ratio_tol:g} on >= 2 Ur",
                str(resp["lockin_band"]),
                resp["lockin_exists"],
            )
        )
        gates.append(
            gate(
                "E0-peak",
                "peak A/D vs literature",
                f"{lo:g} to {hi:g}",
                f"{resp['A_peak']:.3f} at Ur = {resp['ur_peak']:g}",
                resp["A_peak_pass"],
            )
        )
    s["response"] = resp
    if e1:
        g = e1["gates"]
        gates += [
            gate(
                "E1-field5",
                f"field error at 5 cycles ({e1['best_dl']}, interp, median)",
                f"<= {pct(t.rom_field_err_5, 0)}",
                pct(g["field_err_5"]["value"]),
                g["field_err_5"]["pass"],
            ),
            gate(
                "E1-amp",
                "y amplitude error (first 10 cycles)",
                f"<= {pct(t.rom_amp_err, 0)}",
                pct(g["amp_err"]["value"]),
                g["amp_err"]["pass"],
            ),
            gate(
                "E1-freq",
                "y frequency error (first 10 cycles)",
                f"<= {pct(t.rom_freq_err_10, 0)}",
                pct(g["freq_err_10"]["value"], 2),
                g["freq_err_10"]["pass"],
            ),
        ]
        s["e1"] = {
            k: e1[k] for k in ("summary", "gates", "best_dl", "pod", "post_hoc_validation")
        } | {"info": e1["info"]}
    if e2:
        g = e2["gates"]
        gates += [
            gate(
                "E2-T1-ratio",
                "T1: EnKF / open-loop field error, cycle 10 to 11",
                f"<= {t.twin_ratio_10:g}",
                f"{g['T1_ratio_10']['value']:.3f}",
                g["T1_ratio_10"]["pass"],
            ),
            gate(
                "E2-T1-ur",
                "T1: Ur error, cycle 10 to 11",
                f"<= {pct(t.twin_ur_err_10, 0)}",
                pct(g["T1_ur_err_10"]["value"], 2),
                g["T1_ur_err_10"]["pass"],
            ),
            gate(
                "E2-T1-cover",
                "T1: 90 % Ur interval contains truth at 10 cycles",
                f">= {pct(t.twin_ur_cover, 0)} of seeds",
                pct(g["T1_ur_contains"]["value"], 0),
                g["T1_ur_contains"]["pass"],
            ),
            gate(
                "E2-T2-lag",
                "T2: re-convergence to within 5 % of the new Ur",
                f"<= {t.twin_step_cycles:g} cycles",
                (
                    f"{g['T2_lag_cycles']['value']:.1f} cycles"
                    if np.isfinite(g["T2_lag_cycles"]["value"])
                    else "not re-converged (median over seeds)"
                ),
                g["T2_lag_cycles"]["pass"],
            ),
            gate(
                "E2-cover-y",
                "coverage of y, 90 % nominal (T1, 20 seeds)",
                f"{pct(t.twin_cover_lo, 0)} to {pct(t.twin_cover_hi, 0)}",
                pct(g["coverage_y"]["value"]),
                g["coverage_y"]["pass"],
            ),
        ]
        s["e2"] = {
            k: e2[k]
            for k in (
                "rom",
                "probe_operator",
                "tuning",
                "virtual_sensing",
                "ensemble_size",
                "speed",
                "gates",
            )
        }
        for n in ("T1", "T2", "T3"):
            s["e2"][n] = {
                k: e2[n][k] for k in ("summary", "coverage", "coverage_curve", "period", "ur0")
            }
            # field error after the spin-up: twin (median over seeds) and open loop
            s["e2"][n]["field_err_twin"] = float(
                np.median([r["field_err_after_spinup"] for r in e2[n]["rows"]])
            )
            s["e2"][n]["field_err_open"] = e2[n]["open_loop_field_err_after_spinup"]
    s["gates"] = gates
    s["runtimes"] = runtime_table(cfg, paths, resp, camp, e1, e2)
    s["v2"] = build_v2(cfg, paths, gates)
    return s


def _gate_e1(e1v2: dict[str, Any], model: str, t: Any) -> dict[str, Any]:
    g = e1v2["gates"][model]
    return {
        "E1-field5": (pct(g["field_err_5"]), g["field_err_5"] <= t.rom_field_err_5),
        "E1-amp": (pct(g["amp_err"]), g["amp_err"] <= t.rom_amp_err),
        "E1-freq": (pct(g["freq_err_10"], 2), g["freq_err_10"] <= t.rom_freq_err_10),
    }


def _gate_e2(e2k: dict[str, Any]) -> dict[str, Any]:
    g = e2k["gates"]
    lag = g["T2_lag_cycles"]["value"]
    return {
        "E2-T1-ratio": (f"{g['T1_ratio_10']['value']:.3f}", g["T1_ratio_10"]["pass"]),
        "E2-T1-ur": (pct(g["T1_ur_err_10"]["value"], 2), g["T1_ur_err_10"]["pass"]),
        "E2-T1-cover": (pct(g["T1_ur_contains"]["value"], 0), g["T1_ur_contains"]["pass"]),
        "E2-T2-lag": (
            f"{lag:.1f} cycles" if np.isfinite(lag) else "not re-converged",
            g["T2_lag_cycles"]["pass"],
        ),
        "E2-cover-y": (pct(g["coverage_y"]["value"]), g["coverage_y"]["pass"]),
    }


def build_v2(cfg: Config, paths: Paths, gates_now: list[dict[str, Any]]) -> dict[str, Any]:
    """v2 results, the v1 to v2 gate table and the data-against-method ablation."""
    d = paths.results / "v2"
    v1 = _maybe(paths.results / "v1" / "summary.json")
    e1 = {k: _maybe(d / f"e1_{k}.json") for k in ("v2_8ur", "v2_12ur")}
    e2 = {k: _maybe(d / f"e2_{k}.json") for k in ("v2_8ur", "v2_12ur")}
    out: dict[str, Any] = {"available": bool(e1["v2_8ur"] and e2["v2_8ur"])}
    if not v1 or not out["available"]:
        return out
    t = cfg.targets
    cols = {
        "v2": (e1["v2_8ur"], e2["v2_8ur"]),
        "v2_12": (e1["v2_12ur"], e2["v2_12ur"]),
    }
    rows = []
    for g in v1["gates"]:
        row = {
            "id": g["id"],
            "name": g["name"],
            "target": g["target"],
            "v1_value": g["value"],
            "v1_status": g["status"],
        }
        for col, (a, b) in cols.items():
            val, st = g["value"], g["status"]  # E0: same CFD, unchanged
            if a and g["id"].startswith("E1"):
                val, ok = _gate_e1(a, "phase_amp", t)[g["id"]]
                st = "pass" if ok else "FAIL"
            if b and g["id"].startswith("E2"):
                val, ok = _gate_e2(b["pa"])[g["id"]]
                st = "pass" if ok else "FAIL"
            if (a is None and g["id"].startswith("E1")) or (b is None and g["id"].startswith("E2")):
                val, st = "n/a", "n/a"
            row[f"{col}_value"], row[f"{col}_status"] = val, st
        rows.append(row)
    out["gate_table"] = rows
    out["has_12"] = bool(e1["v2_12ur"] and e2["v2_12ur"])
    out["train_ur_extra"] = cfg.cases.train_ur_extra
    # ROM and twin numbers for the text
    out["e1"] = {
        k: (
            {m: v for m, v in a["summary"].items()}
            | {
                "gates": a["gates"],
                "reliability": a["reliability"],
                "train_ur": a["train_ur"],
                "pod_r": a["phase_amp"]["pod_r"],
            }
        )
        for k, a in e1.items()
        if a
    }
    out["e1_cases"] = {
        k: [
            {
                "label": c["label"],
                "ur": c["ur"],
                "field_err_5": {m: v["field_err"]["5"] for m, v in c["models"].items()},
                "field_err_5_aligned": {
                    m: v["field_err_aligned"]["5"] for m, v in c["models"].items()
                },
            }
            for c in a["cases"]["interp"]
        ]
        for k, a in e1.items()
        if a
    }
    out["e2"] = {}
    for k, b in e2.items():
        if not b:
            continue
        out["e2"][k] = {"tuning": {kind: b["tuning"][kind]["chosen"] for kind in ("lstm", "pa")}}
        for kind in ("lstm", "pa"):
            r = b[kind]
            out["e2"][k][kind] = {
                "gates": r["gates"],
                "virtual_sensing": r["virtual_sensing"],
                "ensemble_size": r["ensemble_size"],
                "speed": r["speed"],
            } | {
                n: {
                    q: r[n][q]
                    for q in (
                        "summary",
                        "coverage",
                        "coverage_curve",
                        "field_err_twin",
                        "field_err_open",
                    )
                }
                for n in ("T1", "T2", "T3")
            }
    # ablation: interpolation ROM error and twin metrics for each (method, data) cell
    abl = []
    v1e2 = _maybe(paths.results / "v1" / "e2_twin.json")
    v1e1 = _maybe(paths.results / "v1" / "e1_rom.json")
    if v1e1 and v1e2:
        abl.append(
            {
                "label": "v1: POD-LSTM, v1 filter, 8 values",
                "field5": v1e1["summary"]["interp"]["pod_lstm"]["field_err"]["5"],
                "ratio": v1e2["T1"]["summary"]["ratio_median"],
                "ur_err": v1e2["T1"]["summary"]["ur_err_median"],
                "lag": v1e2["T2"]["summary"]["lag_median_cycles"],
                "t2_track": v1e2["T2"]["summary"]["ur_track_err_median"],
                "cov_y": v1e2["T1"]["coverage"]["y"],
            }
        )
    for k, nlab in (("v2_8ur", "8 values"), ("v2_12ur", "12 values")):
        if not (e1[k] and e2[k]):
            continue
        for kind, rom, lab in (
            ("lstm", "pod_lstm", "POD-LSTM"),
            ("pa", "phase_amp", "phase-amplitude"),
        ):
            r = e2[k][kind]
            abl.append(
                {
                    "label": f"{lab}, v2 filter, {nlab}",
                    "field5": e1[k]["summary"]["interp"][rom]["field_err"]["5"],
                    "ratio": r["T1"]["summary"]["ratio_median"],
                    "ur_err": r["T1"]["summary"]["ur_err_median"],
                    "lag": r["T2"]["summary"]["lag_median_cycles"],
                    "t2_track": r["T2"]["summary"]["ur_track_err_median"],
                    "cov_y": r["T1"]["coverage"]["y"],
                }
            )
    out["ablation"] = abl
    # post hoc: strong-coupling check at the E0 production case
    tight = [
        read_json(f)
        for f in (paths.data).glob("*.json")
        if read_json(f)["spec"]["label"] == "posthoc_ur5.40_tight"
    ]
    e0 = _maybe(paths.results / "e0_verify.json")
    if tight and e0:
        a_l1 = e0["checks"]["free_time"]["A_mean"]["coarse"]  # loose, production dt
        a_l2 = e0["checks"]["free_time"]["A_mean"]["fine"]  # loose, half dt
        a_t = tight[0]["stats"]["A_mean"]
        dt1 = cfg.time.levels[cfg.time.production]
        dt2 = cfg.time.levels[cfg.verification.check_time_level]
        a_0 = a_l2 + (a_l2 - a_l1) * dt2 / (dt1 - dt2)  # linear in dt, post hoc
        out["tight"] = {
            "A_tight": a_t,
            "A_loose": a_l1,
            "A_loose_half": a_l2,
            "A_loose_dt0": a_0,
            "change_loose_to_tight": abs(a_l1 - a_t) / a_t,
            "dt0_vs_tight": abs(a_0 - a_t) / a_t,
            "solver_hours": tight[0]["wall_time"] / 3600,
        }
    return out


def runtime_table(
    cfg: Config, paths: Paths, resp: dict[str, Any], camp: Any, e1: Any, e2: Any
) -> dict[str, Any]:
    rows = resp.get("rows_all", [])
    walls = [r["wall_time"] for r in rows if r["wall_time"]]
    out: dict[str, Any] = {
        "cfd_runs": len(walls),
        "cfd_wall_mean_min": float(np.mean(walls) / 60) if walls else float("nan"),
        "cfd_wall_max_min": float(np.max(walls) / 60) if walls else float("nan"),
        "cfd_wall_total_h": float(np.sum(walls) / 3600) if walls else float("nan"),
    }
    if camp:
        ws = [r["wall_time"] for r in camp["runs"] if r.get("wall_time")]
        ns = [r["n_steps"] for r in camp["runs"] if r.get("n_steps")]
        out["cfd_wall_per_step"] = float(np.sum(ws) / np.sum(ns)) if ns else float("nan")
    if e1:
        inf = e1["info"]
        out["train_pod_lstm_min"] = inf.get("pod_lstm", {}).get("train_seconds", float("nan")) / 60
        out["train_cae_lstm_min"] = inf.get("cae_lstm", {}).get("train_seconds", float("nan")) / 60
        out["train_cae_min"] = (
            sum(c.get("seconds", 0.0) for c in inf.get("cae_candidates", {}).values()) / 60
        )
    if e2:
        dt = e2["speed"]["dt_snapshot"]
        tw = e2["speed"]["twin_wall_per_step"]
        out["twin_wall_per_step"] = tw
        out["twin_rtf"] = dt / tw
        if "cfd_wall_per_step" in out:
            steps = dt / cfg.time.levels[cfg.time.production]
            out["cfd_wall_per_snapshot"] = out["cfd_wall_per_step"] * steps
            out["cfd_rtf"] = dt / out["cfd_wall_per_snapshot"]
        if e1:
            best = e2["rom"]
            ws = (
                [c["models"][best]["wall_per_step"] for c in e1["cases"].values()]
                if "cases" in e1
                else []
            )
            out["rom_wall_per_step"] = float(np.median(ws)) if ws else float("nan")
            out["rom_rtf"] = dt / out["rom_wall_per_step"]
    return out


def make_figures(cfg: Config, paths: Paths, s: dict[str, Any]) -> list[Path]:
    plotting.style()
    out, dpi = paths.figures, cfg.plotting.dpi
    files: list[Path] = []
    d = cfg.domain
    files += plotting.fig_schematic(
        {
            "upstream": d.upstream,
            "downstream": d.downstream,
            "half_height": d.half_height,
            "sampling": {
                "x0": cfg.sampling.x0,
                "x1": cfg.sampling.x1,
                "y0": cfg.sampling.y0,
                "y1": cfg.sampling.y1,
            },
        },
        out,
        dpi,
    )
    sim = make_simulator(cfg, paths)
    grid = sim.grid
    if "e0" in s and s["response"]["rows"]:
        e0 = dict(s["e0"])
        e0["fsi_ur"] = cfg.verification.fsi_ur
        resp = {
            "rows": s["response"]["rows_all"],
            "lockin_band": s["response"]["lockin_band"],
            "St_fixed": e0["benchmark"]["St"]["value"],
        }
        files += plotting.fig_e0(
            e0, resp, {"A_peak_range": cfg.verification.A_peak_range}, out, dpi
        )
    # the snapshots come from the CFD arrays (a release asset); a copy is kept in
    # results/ so that the figure can be redrawn from a clone without the arrays
    snap_file = paths.results / "fig3_snapshots.npz"
    try:
        snaps = _snapshots(cfg, paths, sim, s)
        if snaps:
            np.savez_compressed(
                snap_file,
                fields=np.stack([sn["field"] for sn in snaps]),
                titles=np.array([sn["title"] for sn in snaps]),
            )
    except FileNotFoundError:
        snaps = []
        if snap_file.exists():
            with np.load(snap_file) as z:
                snaps = [
                    {"field": f, "title": str(t)}
                    for f, t in zip(z["fields"], z["titles"], strict=True)
                ]
    if snaps:
        files += plotting.fig_vorticity(snaps, grid.x, grid.y, grid.mask, out, dpi)
    e1 = _maybe(paths.results / "e1_rom.json")
    shp = paths.results / "e1_showcase.npz"
    if e1 and shp.exists():
        with np.load(shp) as z:
            show = {k: z[k] for k in z.files}
        show["label"] = str(show["label"])
        files += plotting.fig_e1(e1, show, grid.x, grid.y, grid.mask, out, dpi)
    e2 = _maybe(paths.results / "e2_twin.json")
    srp = paths.results / "e2_series.npz"
    if e2 and srp.exists():
        with np.load(srp) as z:
            sr = {k: z[k] for k in z.files}
        spec = {sp.label: sp for sp in campaign_specs(cfg)["truth"]}
        pr = cfg.sampling.wake_probes[cfg.twin.probes_default[0]]
        for name in ("T2", "T3"):
            t_change = sr[f"{name}_ts"][0] + spec[name].schedule[0][0]
            files += plotting.fig_e2_headline(
                sr,
                name,
                t_change,
                e2[name]["period"],
                f"at (x, y) = ({pr[0]:g}, {pr[1]:g}) D",
                out,
                dpi,
            )
        files += plotting.fig_e2_studies(e2, cfg.twin.coverage_levels, cfg.twin.seeds, out, dpi)
    v2 = s.get("v2", {})
    if v2.get("available"):
        files += _v2_figures(cfg, paths, v2, out, dpi)
    rt = s.get("runtimes", {})
    if "twin_rtf" in rt and "cfd_rtf" in rt:
        rows = [
            {"label": "CFD (OpenFOAM)", "wall": rt["cfd_wall_per_snapshot"], "rtf": rt["cfd_rtf"]},
            {
                "label": f"ROM ({s['e2']['rom']}), 1 member",
                "wall": rt["rom_wall_per_step"],
                "rtf": rt["rom_rtf"],
            },
            {
                "label": f"twin (N = {cfg.twin.ensemble}, ROM + EnKF)",
                "wall": rt["twin_wall_per_step"],
                "rtf": rt["twin_rtf"],
            },
        ]
        files += plotting.fig_speed(rows, out, dpi)
    return files


def _v2_figures(cfg: Config, paths: Paths, v2: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    files: list[Path] = []
    resp = [
        r
        for r in (_maybe(paths.results / "summary.json") or {})
        .get("response", {})
        .get("rows_all", [])
    ]
    sim = make_simulator(cfg, paths)
    for sp in campaign_specs(cfg)["extra"]:
        r = sim.cache.get(sim.cache_key(sp))
        if r is not None:
            resp.append({"group": "extra", "ur": r.spec.ur, "A_mean": r.stats["A_mean"]})
    files += plotting.fig_v2_rom(v2, resp, out, dpi)
    spec = {sp.label: sp for sp in campaign_specs(cfg)["truth"]}
    pr = cfg.sampling.wake_probes[cfg.twin.probes_default[0]]
    for tag, fname, lab in (
        ("v2_8ur", "fig9_v2_t2", " (v2, phase-amplitude twin, 8 training values)"),
        ("v2_12ur", "fig10_v2_t2_12", " (v2, phase-amplitude twin, 12 training values)"),
    ):
        srp = paths.results / "v2" / f"e2_{tag}_series.npz"
        if not srp.exists():
            continue
        with np.load(srp) as z:
            sub = {k[3:]: z[k] for k in z.files if k.startswith("pa_")}
        name = "T2"
        t_change = sub[f"{name}_ts"][0] + spec[name].schedule[0][0]
        period = read_json(paths.results / "v2" / f"e2_{tag}.json")["pa"][name]["period"]
        files += plotting.fig_e2_headline(
            sub,
            name,
            t_change,
            period,
            f"at (x, y) = ({pr[0]:g}, {pr[1]:g}) D",
            out,
            dpi,
            fname=fname,
            title_suffix=lab,
        )
    return files


def _snapshots(cfg: Config, paths: Paths, sim: Any, s: dict[str, Any]) -> list[dict[str, Any]]:
    """One vorticity snapshot (at a positive y peak) for runs below, inside and above lock-in."""
    resp = s.get("response", {})
    rows = [r for r in resp.get("rows_all", []) if r["group"] == "train"]
    if not rows:
        return []
    band = resp.get("lockin_band") or []
    peak = max(rows, key=lambda r: r["A_mean"])
    below = [r for r in rows if band and r["ur"] < band[0]]
    above = [r for r in rows if band and r["ur"] > band[1]]
    picks = ([below[-1]] if below else []) + [peak] + ([above[0]] if above else [])
    out = []
    by_label = {sp.label: sp for sp in campaign_specs(cfg)["train"]}
    for r in picks:
        res = sim.run(by_label[r["label"]])
        data = sim.load_data(res, ("vorticity",))
        k = int(np.argmax(data.ys[: len(data.ys) // 4])) if len(data.ys) else 0
        regime = (
            "lock-in"
            if band and band[0] <= r["ur"] <= band[1]
            else ("below lock-in" if band and r["ur"] < band[0] else "above lock-in")
        )
        out.append(
            {
                "field": data.fields["vorticity"][k],
                "title": f"Ur = {r['ur']:g}: {regime}, A/D = {r['A_mean']:.3f}, "
                f"f/f_n = {r['f_ratio']:.2f} (at y peak)",
            }
        )
    return out


def _env() -> jinja2.Environment:
    env = jinja2.Environment(
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )

    def f(v: Any, nd: int = 3) -> str:
        if v is None:
            return "n/a"
        v = float(v)
        if not np.isfinite(v):
            return "n/a"
        return f"{v:.{nd}f}"

    env.filters["f"] = f
    env.filters["pct"] = lambda v, nd=1: pct(None if v is None else float(v), nd)
    return env


def render_docs(repo: Path, s: dict[str, Any]) -> dict[str, str]:
    env = _env()
    out = {}
    for rel, tpl in TEMPLATES.items():
        p = repo / "docs" / "templates" / tpl
        if p.exists():
            out[rel] = env.from_string(p.read_text()).render(s=s)
    return out


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    return obj


def run(cfg: Config, paths: Paths) -> dict[str, Any]:
    s = _clean(build_summary(cfg, paths))
    write_json(paths.results / "summary.json", s)
    s = read_json(paths.results / "summary.json")
    files = make_figures(cfg, paths, s)
    log.info("wrote %d figure files", len(files))
    if paths.backend == "openfoam":
        for rel, text in render_docs(paths.repo, s).items():
            (paths.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (paths.repo / rel).write_text(text)
    return s


def check_docs(cfg: Config, paths: Paths) -> list[str]:
    """Problems found; empty if the generated documents match results/summary.json."""
    problems = []
    sp = paths.results / "summary.json"
    if not sp.exists():
        problems = ["results/summary.json does not exist; run `make report` first"]
    else:
        s = read_json(sp)
        for rel, text in render_docs(paths.repo, s).items():
            p = paths.repo / rel
            if not p.exists():
                problems.append(f"{rel} is missing")
            elif p.read_text() != text:
                problems.append(f"{rel} differs from its rendering with results/summary.json")
        tdir = paths.repo / "docs" / "templates"
        for tpl in TEMPLATES.values():
            tp = tdir / tpl
            if not tp.exists():
                continue
            body = tp.read_text().split("## References")[0]
            stripped = re.sub(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}", " ", body, flags=re.S)
            stripped = re.sub(r"\]\([^)]*\)", "]", stripped)
            stripped = re.sub(r"`[^`]*`", " ", stripped)
            for line in stripped.splitlines():
                for m in NUM_RE.finditer(line):
                    if m.group() not in ALLOWED_NUMBERS:
                        problems.append(
                            f"{tpl}: number '{m.group()}' typed outside a placeholder: "
                            f"{line.strip()[:90]}"
                        )
    for p in problems:
        log.error(p)
    if problems:
        raise SystemExit(1)
    log.info("docs consistent with results/summary.json")
    return problems
