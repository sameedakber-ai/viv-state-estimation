"""Report: results/summary.json, figures 1 to 7 and the generated docs.

Every number quoted in README.md and docs/RESULTS_SUMMARY.md comes from
results/summary.json through the templates in docs/templates (Jinja2).
``check_docs`` re-renders both templates and compares them with the files
on disk, and checks that every number in the generated docs appears in the
summary (so no number is typed in by hand).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from vse import plotting as P
from vse.experiments.common import ROOT, Context, log, read_json, write_json

DOCS = {
    "README.md.j2": ROOT / "README.md",
    "RESULTS_SUMMARY.md.j2": ROOT / "docs" / "RESULTS_SUMMARY.md",
}
FROZEN_COMMIT = "cce8503c96f134a27bc5ffc70cbf8d4a30496e5f"


def _load(ctx: Context, name: str) -> Any:
    p = ctx.results / name
    if not p.exists():
        return None
    if p.suffix == ".json":
        return read_json(p)
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def v1_k8(stored: dict[str, Any]) -> float:
    """Stored v1 virtual-sensing error with 8 probes (POD-LSTM), the 55 % of the E1 gate."""
    return next(x for x in stored["v1"]["e2_virtual_sensing"] if x["k"] == 8)["field_err_median"]


def _gate(exp: str, name: str, target: str, value: Any, v2: Any, ok: bool) -> dict[str, Any]:
    return {"exp": exp, "gate": name, "target": target, "value": value, "v2": v2, "pass": bool(ok)}


def gates(ctx: Context, r: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per gate of E0 to E3 (frozen targets; v2 references recomputed in E0)."""
    tg = ctx.cfg.targets
    rows: list[dict[str, Any]] = []
    e0, e1, e2, e3 = (r.get(k) for k in ("e0", "e1", "e2", "e3"))
    if e0:
        rp = e0["v2_repro"]["v2_12ur"]
        for k, nm in (
            ("amp_err_median", "v2 repro: PA amplitude error"),
            ("T2_lag_median_cycles", "v2 repro: T2 lag"),
        ):
            x = rp[k]
            rows.append(
                _gate(
                    "E0",
                    nm,
                    "within 1 % of stored",
                    x["recomputed"],
                    x["stored"],
                    x["rel_diff"] <= ctx.cfg.e0.repro_rel_tol,
                )
            )
        pt = e0["pbdw_toy"]["gates"]
        for k, v in pt.items():
            rows.append(_gate("E0", f"PBDW toy: {k}", "pass", None, None, v))
        vg, vp = e0["vdp_toy"]["gates"], e0["vdp_toy"]["pass"]
        c = ctx.cfg.e0.vdp_toy
        rows += [
            _gate(
                "E0",
                "VdP: smoothed RMSE / particle smoother (partially known)",
                f"<= {c.rmse_ratio_max}",
                vg["partial_rmse_state_ratio"],
                None,
                vp["rmse_partial"],
            ),
            _gate(
                "E0",
                "VdP: smoothed x RMSE / particle smoother (fully learned)",
                f"<= {c.rmse_ratio_max}",
                vg["learned_rmse_x_ratio"],
                None,
                vp["rmse_learned_x"],
            ),
            _gate(
                "E0",
                "VdP: missing term relative L2",
                f"<= {c.missing_term_rel_l2_max}",
                vg["missing_term_rel_l2"],
                None,
                vp["missing_term"],
            ),
            _gate(
                "E0",
                "VdP: 90 % coverage of the state",
                f"[{c.coverage_lo}, {c.coverage_hi}]",
                vg["partial_coverage90_state"],
                None,
                vp["coverage"],
            ),
        ]
    if e1:
        g = e1["gates"]
        worst = min(x["greedy"] / x["random_median"] for x in g["greedy_beta"]["rows"])
        rows.append(
            _gate(
                "E1",
                "greedy beta > median random beta, every m >= 4 (min ratio)",
                "> 1",
                worst,
                None,
                g["greedy_beta"]["pass"],
            )
        )
        rows.append(
            _gate(
                "E1",
                "field error, m = 8 greedy, median of 4 unseen Ur",
                f"<= {tg.e1_field_err_m8_max}",
                g["field_err_m8"]["value"],
                v1_k8(r["v2_stored"]),
                g["field_err_m8"]["pass"],
            )
        )
    if e2:
        g = e2["gates"]
        rows.append(
            _gate(
                "E2",
                "T2 re-convergence lag (cycles)",
                "<= v2",
                g["T2_lag"]["value"],
                g["T2_lag"]["v2"],
                g["T2_lag"]["pass"],
            )
        )
        for n in ("T1", "T2"):
            x = g[f"{n}_cov_y"]
            rows.append(
                _gate(
                    "E2",
                    f"{n} y coverage (90 % interval)",
                    f"[{tg.e2_cov_y_lo}, {tg.e2_cov_y_hi}]",
                    x["value"],
                    x["v2"],
                    x["pass"],
                )
            )
        for lab in ("interp_ur4.60", "interp_ur7.80"):
            x = g[f"envelope_{lab}"]
            rows.append(
                _gate(
                    "E2", f"envelope error, Ur {lab[-4:]}", "< v2", x["value"], x["v2"], x["pass"]
                )
            )
        x = g["T3_ur_err"]
        rows.append(
            _gate("E2", "T3 Ur tracking error (reported)", "< v2", x["value"], x["v2"], x["pass"])
        )
    if e3:
        g = e3["gates"]
        for n in ("T2", "T3"):
            x = g[f"{n}_field_err"]
            rows.append(
                _gate(
                    "E3",
                    f"{n} field error after spin-up",
                    "< best v2",
                    x["value"],
                    x["v2_best"],
                    x["pass"],
                )
            )
        rows.append(
            _gate(
                "E3",
                "real-time factor (combined twin)",
                f">= {tg.e3_rtf_min}",
                g["rtf"]["value"],
                None,
                g["rtf"]["pass"],
            )
        )
    return rows


def comparison(r: dict[str, Any]) -> list[dict[str, Any]]:
    """Shared metrics side by side: stored v2, recomputed v2, this repository."""
    st = r["v2_stored"]["v2_12ur"]
    b = r.get("v2_12ur") or {}
    bt = b.get("truth", {})
    e2, e3, e1 = r.get("e2"), r.get("e3"), r.get("e1")
    rows = []

    def add(metric, stored, recomputed, ours, better):
        def f(x):
            return "" if x is None else f"{x:.4g}"

        rows.append(
            {
                "metric": metric,
                "v2_stored": f(stored),
                "v2_recomputed": f(recomputed),
                "ours": f(ours),
                "better": better(ours, recomputed if recomputed is not None else stored)
                if ours is not None
                else "",
            }
        )

    def lower(a, b):
        return "yes" if a < b else "no"

    def closer90(a, b):
        return "yes" if abs(a - 0.9) < abs(b - 0.9) else "no"

    hf = e2["hybrid"]["filter"] if e2 else {}
    for n in ("T1", "T2", "T3"):
        add(
            f"{n} y coverage of the 90 % interval (hybrid filter)",
            st["e2_pa_coverage_y"][n],
            bt.get(n, {}).get("coverage", {}).get("y"),
            hf.get(n, {}).get("coverage", {}).get("y"),
            closer90,
        )
    add(
        "T2 re-convergence lag, cycles (hybrid filter)",
        st["e2_pa_T2_lag_median_cycles"],
        bt.get("T2", {}).get("lag_median_cycles"),
        hf.get("T2", {}).get("lag_median_cycles"),
        lower,
    )
    add(
        "T3 Ur tracking error (hybrid filter)",
        st["e2_pa_T3_ur_track_err_median"],
        bt.get("T3", {}).get("ur_track_err_median"),
        hf.get("T3", {}).get("ur_track_err_median"),
        lower,
    )
    if e3:
        for n in ("T1", "T2", "T3"):
            add(
                f"{n} field error after spin-up (combined twin)",
                st["e2_pa_field_err_twin"][n],
                bt.get(n, {}).get("field_err_twin"),
                e3["cells"]["hybrid"][n]["field_err_pbdw"],
                lower,
            )
    if e2:
        v2e = {x["label"]: x["envelope_err"] for x in e2["v2_forecast"]}
        hy = {x["label"]: x["envelope_err"] for x in e2["hybrid"]["forecast"]}
        for lab in ("interp_ur4.60", "interp_ur7.80"):
            add(f"envelope error, Ur {lab[-4:]} (hybrid forecast)", None, v2e[lab], hy[lab], lower)
    if e1:
        t1 = next(
            e
            for e in e1["eval"]
            if e["label"] == "T1" and e["m"] == 8 and e["placement"] == "greedy"
        )["err_noisy_median"]
        add(
            "T1 field from 8 sensors (PBDW greedy vs v2 PA twin)",
            st["e2_pa_virtual_sensing_k8"],
            b.get("virtual_sensing_k8"),
            t1,
            lower,
        )
    return rows


def build_summary(ctx: Context) -> dict[str, Any]:
    r: dict[str, Any] = {k: _load(ctx, f"{k}.json") for k in ("e0", "e1", "e2", "e3", "e4")}
    r["v2_12ur"] = _load(ctx, "v2_baseline_v2_12ur.json")
    r["v2_8ur"] = _load(ctx, "v2_baseline_v2_8ur.json")
    r["v2_stored"] = read_json(ROOT / "data" / "v2_stored.json")["values"]
    s: dict[str, Any] = {"frozen_targets_commit": FROZEN_COMMIT, "gates": gates(ctx, r)}
    s["config"] = dict(ctx.cfg)
    s["comparison"] = comparison(r)
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    s["env"] = {
        "python": re.search(r"uv python install (\S+)", ci).group(1),
        "uv": re.search(r'version:\s*"?(\d+\.\d+\.\d+)', ci).group(1),
    }
    s["timing"] = {k: _seconds(k, r) for k in ("e0", "e1", "e2", "e3", "e4")}
    s["headline"] = headline(ctx, r)
    s["n_gates"] = len(s["gates"])
    s["n_pass"] = sum(g["pass"] for g in s["gates"])
    s["v2_stored"] = {
        "v1_vs_k8": v1_k8(r["v2_stored"]),
        **{k: v for k, v in r["v2_stored"]["v2_12ur"].items() if not isinstance(v, (list,))},
    }
    s["v2_recomputed"] = {
        tag: {
            k: r[tag][k]
            for k in ("amp_err_median", "virtual_sensing_k8", "truth", "tuning")
            if k in r[tag]
        }
        if r[tag]
        else None
        for tag in ("v2_12ur", "v2_8ur")
    }
    for k in ("e0", "e1", "e2", "e3", "e4"):
        s[k] = _slim(k, r[k]) if r[k] else None
    return s


def _med(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.median([x[key] for x in rows]))


def headline(ctx: Context, r: dict[str, Any]) -> dict[str, Any]:
    """Derived numbers quoted in the README (each computed here from the result files)."""
    from toys.vdp_sde_toy import VdPSettings

    vs = VdPSettings()
    h: dict[str, Any] = {"vdp": {"particles": vs.pf_particles, "true_sigma": vs.s}}
    interp = list(ctx.groups.interp)
    e1 = r.get("e1")
    if e1:
        ev = e1["eval"]

        def sel(m: int, p: str, labs: list[str] = interp) -> list[dict[str, Any]]:
            return [e for e in ev if e["m"] == m and e["placement"] == p and e["label"] in labs]

        mg = ctx.cfg.pbdw.m_gate
        ratios = [x["greedy"] / x["random_median"] for x in e1["gates"]["greedy_beta"]["rows"]]
        h["e1"] = {
            "m": mg,
            "greedy": _med(sel(mg, "greedy"), "err_noisy_median"),
            "random": _med(sel(mg, "random"), "err_noisy_median"),
            "probes": _med(sel(mg, "probes"), "err_noisy_median"),
            "greedy_m32": _med(sel(32, "greedy"), "err_noisy_median"),
            "greedy_clean": _med(sel(mg, "greedy"), "err_clean_median"),
            "by_case": {e["label"]: e["err_noisy_median"] for e in sel(mg, "greedy", interp)},
            "truth": {
                e["label"]: e["err_noisy_median"] for e in sel(mg, "greedy", list(ctx.groups.truth))
            },
            "n": sel(mg, "greedy")[0]["n"],
            "beta_ratio_min": float(min(ratios)),
            "beta_ratio_median": float(np.median(ratios)),
            "beta_greedy_m8": next(
                x["greedy"]
                for x in e1["gates"]["greedy_beta"]["rows"]
                if x["m"] == mg and x["n"] == sel(mg, "greedy")[0]["n"]
            ),
            "beta_random_m8": next(
                x["random_median"]
                for x in e1["gates"]["greedy_beta"]["rows"]
                if x["m"] == mg and x["n"] == sel(mg, "greedy")[0]["n"]
            ),
            "effectivity_median": _med(
                [e for e in ev if e["placement"] == "greedy"], "effectivity_median"
            ),
            "bound_holds_min": float(min(e["bound_holds_frac"] for e in ev)),
            "local": _med(
                [x for x in e1["local"]["rows"] if x["label"] in interp], "err_noisy_median"
            ),
            "pod_energy_n8": e1["pod_energy"][7],
            "time_us": 1e6 * e1["time_per_reconstruction_s"],
        }
    e2 = r.get("e2")
    if e2:
        c = e2["correction"]
        k_min = int(np.argmin(c["corr_over_known_on_cycle"]))
        k_max = int(np.argmax(c["corr_over_known_on_cycle"]))
        h["e2"] = {
            "corr_min": c["corr_over_known_on_cycle"][k_min],
            "corr_min_ur": c["ur"][k_min],
            "corr_max": c["corr_over_known_on_cycle"][k_max],
            "corr_max_ur": c["ur"][k_max],
        }
    e4 = r.get("e4")
    if e4:
        tol = ctx.v2.verification.lockin_ratio_tol
        rows = e4["rows"]
        lock = [x for x in rows if abs(x["f"] * x["ur"] - 1.0) < tol]
        lo_ur = min(x["ur"] for x in lock)
        below = [x for x in rows if x["ur"] < lo_ur]
        above = [x for x in rows if x["ur"] > max(x["ur"] for x in lock)]
        h["e4"] = {
            "lock_lo": lo_ur,
            "lock_hi": max(x["ur"] for x in lock),
            **{
                f"{band}_{c}": float(np.max([x[f"crlb_rel_{c}"] for x in rr]))
                for band, rr in (("below", below), ("inside", lock), ("above", above))
                if rr
                for c in e4["configs"]
            },
        }
    return h


def _seconds(k: str, r: dict[str, Any]) -> float | None:
    """Wall time of each experiment (E0: its longest parallel job)."""
    if r.get(k) is None:
        return None
    if k == "e0":
        jobs = [r["e0"][t]["seconds"] for t in ("pbdw_toy", "vdp_toy")]
        jobs += [r[t]["seconds"] for t in ("v2_12ur", "v2_8ur") if r.get(t)]
        return float(max(jobs))
    return r[k].get("seconds")


def _slim(k: str, d: dict[str, Any]) -> dict[str, Any]:
    """The parts of each result file that the docs quote (no per-seed rows)."""
    if k == "e1":
        keep = (
            "eps",
            "greedy_beta",
            "pod_energy",
            "tuning",
            "gates",
            "local",
            "time_per_reconstruction_s",
            "time_assembly_s",
            "seconds",
            "N",
            "n_candidates",
        )
        out = {x: d[x] for x in keep if x in d}
        out["eval"] = d["eval"]
        out["beta"] = [{kk: v for kk, v in row.items() if kk != "beta_all"} for row in d["beta"]]
        return out
    if k in ("e2", "e3"):

        def strip(o: Any) -> Any:
            if isinstance(o, dict):
                return {kk: strip(v) for kk, v in o.items() if kk != "rows"}
            return o

        return strip(d)
    return d


def _grid(ctx: Context) -> dict[str, np.ndarray]:
    """Grid of the fields (x, y, mask); stored in results/grid.npz so that the report runs
    from a clone without the imported data."""
    path = ctx.results / "grid.npz"
    if (ctx.data / f"{ctx.groups.train[0]}.npz").exists():
        S = ctx.space
        g = {"x": S.x, "y": S.y, "mask": S.mask}
        if not path.exists():
            from vse.io import save_npz

            save_npz(path, g)
        return g
    with np.load(path) as z:
        return {k: z[k] for k in ("x", "y", "mask")}


def figures(ctx: Context, s: dict[str, Any]) -> list[Path]:
    fd = ctx.results / "figures"
    out = [P.fig1_schematic(fd / "fig1_pipeline.png")]
    e0, e1, e2, e3, e4 = (_load(ctx, f"{k}.json") for k in ("e0", "e1", "e2", "e3", "e4"))
    if e0:
        out.append(P.fig2_toys(e0, fd / "fig2_toys.png"))
    ex = _load(ctx, "e1_example.npz")
    if e1 and ex:
        from vse.experiments.e1_pbdw import wake_probe_xy

        grid = {**_grid(ctx), "probes": wake_probe_xy(ctx)}
        refs = {"v1": s["v2_stored"]["v1_vs_k8"], "target": ctx.cfg.targets.e1_field_err_m8_max}
        out.append(P.fig3_pbdw(e1, ex, grid, list(ctx.groups.interp), refs, fd / "fig3_pbdw.png"))
    e2s = _load(ctx, "e2_series.npz")
    if e2 and e2s:
        out.append(P.fig4_envelope(e2s, e2, fd / "fig4_latent_sde.png"))
    e3s, v2s = _load(ctx, "e3_series.npz"), _load(ctx, "v2_baseline_v2_12ur_series.npz")
    if e3 and e3s and v2s:
        out.append(P.fig5_headline(e3s, v2s, e3, fd / "fig5_combined_twin.png"))
    if e4:
        out.append(
            P.fig6_identifiability(
                e4, ctx.v2.verification.lockin_ratio_tol, fd / "fig6_identifiability.png"
            )
        )
    out.append(P.fig7_table(s["comparison"], fd / "fig7_comparison.png"))
    return out


# ---------------------------------------------------------------------- docs
def _env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(ROOT / "docs" / "templates"),
        undefined=StrictUndefined,
        keep_trailing_newline=True,
    )
    env.filters["pct"] = lambda x, d=0: f"{100 * x:.{d}f} %"
    env.filters["f"] = lambda x, d=2: f"{x:.{d}f}"
    env.filters["g"] = lambda x, d=3: f"{x:.{d}g}"
    env.filters["yn"] = lambda b: "pass" if b else "FAIL"
    return env


def render(s: dict[str, Any]) -> dict[Path, str]:
    env = _env()
    tdir = ROOT / "docs" / "templates"
    return {dst: env.get_template(t).render(s=s) for t, dst in DOCS.items() if (tdir / t).exists()}


NUM = re.compile(r"(?<![\w.])-?\d+\.(\d+)(?:e([-+]?\d+))?(?!\d|\.\d)")  # not versions
SCALES = (1.0, 100.0, 1e3, 1e6)  # fractions shown as %, seconds as ms or microseconds


def _numbers(o: Any) -> list[float]:
    if isinstance(o, dict):
        return [x for v in o.values() for x in _numbers(v)]
    if isinstance(o, list):
        return [x for v in o for x in _numbers(v)]
    if isinstance(o, bool) or o is None:
        return []
    if isinstance(o, (int, float)):
        return [float(o)]
    if isinstance(o, str):
        try:
            return [float(o)]
        except ValueError:
            return []
    return []


def check_docs(ctx: Context) -> list[str]:
    """Mismatches between the generated docs and results/summary.json (empty if consistent)."""
    s = read_json(ctx.results / "summary.json")
    bad = []
    rendered = render(s)
    for dst, txt in rendered.items():
        if not dst.exists() or dst.read_text() != txt:
            bad.append(
                f"{dst.relative_to(ROOT)} differs from its template rendered with summary.json"
            )
    # every decimal number in the generated docs must be a rounding of a summary value
    vals = np.array(_numbers(s))
    vals = np.concatenate([k * vals for k in SCALES])
    for dst, txt in rendered.items():
        txt = txt.split("\n## References")[0]  # citations (DOIs, arXiv ids) are not results
        for m in NUM.finditer(txt):
            x = float(m.group())
            half_ulp = 0.5 * 10.0 ** (-len(m.group(1)) + int(m.group(2) or 0))
            if not np.any(np.abs(vals - x) <= half_ulp * (1 + 1e-9)):
                bad.append(f"{dst.relative_to(ROOT)}: {m.group()} not found in summary.json")
    return bad


def run(ctx: Context) -> dict[str, Any]:
    s = build_summary(ctx)
    write_json(ctx.results / "summary.json", s)
    figs = figures(ctx, s)
    log.info("figures: %s", [str(f.relative_to(ctx.results)) for f in figs])
    for dst, txt in render(read_json(ctx.results / "summary.json")).items():
        dst.write_text(txt)
    return s
