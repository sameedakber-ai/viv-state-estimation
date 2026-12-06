"""Figures 1 to 7 (matplotlib, PNG). Inputs are the result files of E0 to E4 only.

Colours follow the entity, in a fixed order: truth black, v2 orange, hybrid
latent SDE blue, fully learned latent SDE aqua, fourth and fifth series
yellow and magenta (with distinct markers). Fields use a diverging map
centred on zero vorticity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

TRUTH = "#191919"
V2 = "#f47230"
HYBRID = "#257de0"
LEARNED = "#00b894"
C4 = "#f2a600"
C5 = "#ee7fac"
GREY = "#8a8a8a"
SERIES = [HYBRID, V2, LEARNED, C4, C5]
MARKERS = ["o", "s", "^", "D", "v"]
PLACEMENT = {"greedy": HYBRID, "random": V2, "probes": LEARNED}

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 160,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
    }
)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _field(ax, x, y, f, vmax=None, title=""):
    v = float(np.nanmax(np.abs(f))) if vmax is None else vmax
    im = ax.pcolormesh(x, y, f, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto")
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.grid(False)
    ax.set_xlabel("x / D")
    return im


# ---------------------------------------------------------------------- figure 1
def fig1_schematic(path: Path) -> Path:
    """Pipeline: sensors -> latent SDE (time) -> background -> PBDW update (space) -> field."""
    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.set_axis_off()
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3)
    w = 1.85
    boxes = [
        "sparse sensors\ny(t), 1 to 4 probes\n(v2 noise)",
        "latent SDE (time)\nhybrid drift: v2\n+ learned correction\nEnKF or smoother",
        "background state\nz to field through\nthe v2 PA decoder\n(ensemble)",
        "PBDW update (space)\nm greedy field sensors\nV_n + W_m, beta",
        "field estimate\n+ ensemble band",
    ]
    x0s = [0.1 + 2.2 * k for k in range(len(boxes))]
    for x0, txt in zip(x0s, boxes, strict=True):
        ax.add_patch(
            FancyBboxPatch(
                (x0, 0.7),
                w,
                1.6,
                boxstyle="round,pad=0.05,rounding_size=0.12",
                fc="#f4f7fc",
                ec=HYBRID,
                lw=1.2,
            )
        )
        ax.text(x0 + w / 2, 1.5, txt, ha="center", va="center", fontsize=7.5)
    for x0 in x0s[:-1]:
        ax.add_patch(
            FancyArrowPatch(
                (x0 + w + 0.05, 1.5),
                (x0 + 2.2 - 0.05, 1.5),
                arrowstyle="-|>",
                mutation_scale=12,
                color=TRUTH,
            )
        )
    ax.text(
        5.5,
        0.25,
        "Ur: latent (random walk in the filter, static per window in the smoother)",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    ax.text(
        5.5,
        2.75,
        "Figure 1. Combined twin: latent SDE in time, PBDW in space",
        ha="center",
        fontsize=10,
    )
    return _save(fig, path)


# ---------------------------------------------------------------------- figure 2
def fig2_toys(e0: dict[str, Any], path: Path) -> Path:
    pt, vt = e0["pbdw_toy"], e0["vdp_toy"]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.2))
    fig.subplots_adjust(wspace=0.4)
    ax = axs[0]
    bc = pt["beta_check"]
    b1 = [c["beta_brute"] for c in bc]
    b2 = [c["beta_svd"] for c in bc]
    ax.loglog(b1, b2, "o", color=HYBRID, ms=5)
    lim = [min(b1 + b2) * 0.7, max(b1 + b2) * 1.4]
    ax.plot(lim, lim, color=GREY, lw=1)
    ax.set_xlabel("beta, brute force")
    ax.set_ylabel("beta, SVD")
    for a in (ax.xaxis, ax.yaxis):
        a.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("(a) PBDW toy: inf-sup constant")
    ax = axs[1]
    for i, name in enumerate(("greedy", "random")):
        rows = [r for r in pt["table"] if r["placement"] == name]
        ax.semilogy(
            [r["m"] + 0.15 * i for r in rows],
            [r["effectivity_min"] for r in rows],
            MARKERS[i],
            color=PLACEMENT[name],
            label=name,
            ms=5,
        )
    ax.axhline(1.0, color=TRUTH, lw=1)
    ax.set_xlabel("m (sensors)")
    ax.set_ylabel("min effectivity")
    ax.set_title("(b) a posteriori bound, noise free")
    ax.legend()
    ex = vt["partial"]["example"]
    t = np.asarray(ex["t"])
    X, M, S = (np.asarray(ex[k]) for k in ("truth", "mean", "std"))
    ax = axs[2]
    ax.fill_between(
        t,
        M[:, 1] - 1.645 * S[:, 1],
        M[:, 1] + 1.645 * S[:, 1],
        color=HYBRID,
        alpha=0.25,
        lw=0,
        label="90 % band",
    )
    ax.plot(t, X[:, 1], color=TRUTH, lw=1.2, label="truth")
    ax.plot(t, M[:, 1], color=HYBRID, lw=1.2, label="hybrid smoother")
    ax.plot(t, np.asarray(ex["pf_mean"])[:, 1], color=V2, lw=1, ls="--", label="particle smoother")
    ax.set_xlabel("t")
    ax.set_ylabel("unobserved state x2")
    ax.set_title("(c) Van der Pol: smoothing")
    ax.set_ylim(top=1.6 * np.max(X[:, 1]))
    ax.legend(fontsize=7, loc="upper center", ncol=2)
    ax = axs[3]
    xs = np.asarray(vt["partial"]["x_axis"])
    ax.plot(xs, -xs, color=TRUTH, label="true missing term -x1")
    ax.plot(xs, vt["partial"]["g_y_on_x_axis"], color=HYBRID, ls="--", label="learned")
    ax.set_xlabel("x1 (x2 = 0)")
    ax.set_ylabel("missing drift term")
    ax.set_title(f"(d) rel. L2 {vt['gates']['missing_term_rel_l2']:.2f} in data region")
    ax.legend(fontsize=7)
    fig.suptitle("Figure 2. E0 toy validations", y=1.04)
    return _save(fig, path)


# ---------------------------------------------------------------------- figure 3
def fig3_pbdw(
    e1: dict[str, Any],
    ex: dict[str, np.ndarray],
    grid: dict[str, np.ndarray],
    interp: list[str],
    refs: dict[str, float],
    path: Path,
) -> Path:
    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    ax = fig.add_subplot(gs[0, 0])
    for i, name in enumerate(("greedy", "random", "probes")):
        rows = [e for e in e1["eval"] if e["placement"] == name and e["label"] in interp]
        ms = sorted({e["m"] for e in rows})
        med = [np.median([e["err_noisy_median"] for e in rows if e["m"] == m]) for m in ms]
        ax.plot(ms, med, marker=MARKERS[i], color=PLACEMENT[name], label=name)
        if name == "greedy":
            for lab, ls in (("interp_ur4.60", ":"), ("interp_ur7.80", "-.")):
                r = sorted((e for e in rows if e["label"] == lab), key=lambda e: e["m"])
                ax.plot(
                    [e["m"] for e in r],
                    [e["err_noisy_median"] for e in r],
                    ls=ls,
                    lw=1,
                    color=HYBRID,
                    label=f"greedy, Ur {lab[-4:]}",
                )
    tr = ax.get_yaxis_transform()
    ax.axhline(refs["v1"], color=GREY, lw=1, ls="--")
    ax.text(
        0.12,
        refs["v1"] * 0.95,
        "v1 POD-LSTM, 8 probes",
        fontsize=7,
        color="#555555",
        transform=tr,
        va="top",
    )
    ax.axhline(refs["target"], color=TRUTH, lw=1, ls=":")
    ax.text(0.12, refs["target"] * 0.95, "E1 target", fontsize=7, transform=tr, va="top")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("m (field sensors)")
    ax.set_ylabel("relative field error (median)")
    ax.set_title("(a) error vs m, 4 unseen Ur, 5 % noise")
    ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[0, 1])
    n_show = sorted({r["n"] for r in e1["beta"]})
    n_mid = 8 if 8 in n_show else n_show[len(n_show) // 2]
    for i, name in enumerate(("greedy", "random", "probes")):
        rows = sorted(
            (r for r in e1["beta"] if r["placement"] == name and r["n"] == n_mid),
            key=lambda r: r["m"],
        )
        if not rows:
            continue
        ax.plot(
            [r["m"] for r in rows],
            [r["beta_median"] for r in rows],
            marker=MARKERS[i],
            color=PLACEMENT[name],
            label=name + (" (median of 20)" if name == "random" else ""),
        )
        if name == "random":
            lo = [np.quantile(r["beta_all"], 0.1) for r in rows]
            hi = [np.quantile(r["beta_all"], 0.9) for r in rows]
            ax.fill_between([r["m"] for r in rows], lo, hi, color=V2, alpha=0.2, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("m (field sensors)")
    ax.set_ylabel(f"beta(V_n, W_m), n = {n_mid}")
    ax.set_title("(b) stability constant")
    ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[0, 2])
    x, y = grid["x"], grid["y"]
    f = np.ma.masked_array(ex["field_T1"], grid["mask"])
    _field(ax, x, y, f, title="(c) greedy sensors on T1 vorticity")
    s = ex["sensors"]
    ax.plot(s[:, 0], s[:, 1], "o", mfc="none", mec=TRUTH, ms=7, mew=1.4, label="greedy, m = 8")
    pr = grid["probes"]
    ax.plot(pr[:, 0], pr[:, 1], "x", color=V2, ms=6, mew=1.4, label="v1/v2 wake probes")
    ax.legend(fontsize=7, loc="lower left")
    tf = np.ma.masked_array(ex["truth"], grid["mask"])
    ef = np.ma.masked_array(ex["estimate"], grid["mask"])
    v = float(np.max(np.abs(tf)))
    for j, (F, ttl) in enumerate(((tf, "truth"), (ef, "PBDW, m = 8 greedy"), (ef - tf, "error"))):
        ax = fig.add_subplot(gs[1, j])
        _field(ax, x, y, F, vmax=v, title=f"({'def'[j]}) Ur 4.6 (lock-in edge): {ttl}")
        if j == 1:
            ax.plot(s[:, 0], s[:, 1], "o", mfc="none", mec=TRUTH, ms=5)
    fig.suptitle("Figure 3. E1: PBDW reconstruction of the wake (vorticity)", y=1.0)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------- figure 4
def _amp_band(series: dict[str, np.ndarray], prefix: str) -> tuple[np.ndarray, ...] | None:
    keys = sorted(k for k in series if k.startswith(prefix + "_amp_s"))
    if not keys:
        return None
    samples = [series[k] for k in keys]
    n = min(len(a) for a in samples)
    A = np.stack([a[:n] for a in samples])
    return np.arange(1, n + 1), *np.quantile(A, [0.05, 0.5, 0.95], axis=0)


def fig4_envelope(e2s: dict[str, np.ndarray], e2: dict[str, Any], path: Path) -> Path:
    labs = ("interp_ur4.60", "interp_ur7.80")
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.0))
    env = {
        name: {r["label"]: r["envelope_err"] for r in e2[name]["forecast"]}
        for name in ("hybrid", "learned")
        if name in e2
    }
    env["v2"] = {r["label"]: r["envelope_err"] for r in e2.get("v2_forecast", [])}
    for i, lab in enumerate(labs):
        ax = axs[i, 0]
        at = e2s.get(f"hybrid_fc_{lab}_amp_true")
        if at is None:
            continue
        c = np.arange(1, len(at) + 1)
        ax.plot(c, at, color=TRUTH, label="truth (CFD)")
        a2 = e2s.get(f"v2_fc_{lab}_amp")
        if a2 is not None:
            ax.plot(
                np.arange(1, len(a2) + 1),
                a2,
                color=V2,
                label=f"v2 PA ROM ({env['v2'].get(lab, np.nan):.2f})",
            )
        for name, col in (("learned", LEARNED), ("hybrid", HYBRID)):
            b = _amp_band(e2s, f"{name}_fc_{lab}")
            if b is None:
                continue
            k, lo, md, hi = b
            ax.fill_between(k, lo, hi, color=col, alpha=0.2, lw=0)
            ax.plot(k, md, color=col, label=f"{name} latent SDE ({env[name].get(lab, np.nan):.2f})")
        ax.set_xlabel("cycle after the warm-up window")
        ax.set_ylabel("cycle amplitude of y / D")
        ax.set_title(f"({'ab'[i]}) amplitude envelope, Ur {lab[-4:]} (envelope error)")
        ax.legend(fontsize=7)
    # correction rates of the hybrid
    if "corr_phase" in e2s:
        a, dph, urs = e2s["corr_axes_a"], e2s["corr_axes_dphi"], e2s["corr_axes_ur"]
        show = [u for u in (4.2, 4.6, 5.4, 7.3, 7.8) if np.any(np.isclose(urs, u))]
        cols = {u: SERIES[j % len(SERIES)] for j, u in enumerate(show)}
        ax = axs[0, 1]
        for u in show:
            g = e2s[f"corr_amp_ur{u:.2f}"]
            d = np.array([g[j, j, 2] for j in range(len(a))])
            ax.plot(a, d, color=cols[u], label=f"Ur {u:g}")
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xlabel("amplitude factor alpha_w = alpha_y")
        ax.set_ylabel("correction to d alpha_y / dt")
        ax.set_title("(c) learned correction: amplitude growth")
        ax.legend(fontsize=7)
        ax = axs[0, 2]
        for u in show:
            j = int(np.argmin(np.abs(urs - u)))
            ax.plot(dph, e2s["corr_phase"][:, j, 2], color=cols[u], label=f"Ur {u:g}")
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xlabel("relative phase phi_y - phi_w (rad)")
        ax.set_ylabel("correction to d alpha_y / dt")
        ax.set_title("(d) vs relative phase (alpha = 1)")
        ax = axs[1, 1]
        for u in show:
            j = int(np.argmin(np.abs(urs - u)))
            ax.plot(dph, e2s["corr_phase"][:, j, 3], color=cols[u], label=f"Ur {u:g}")
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xlabel("relative phase phi_y - phi_w (rad)")
        ax.set_ylabel("correction to alpha_y d phi_y / dt")
        ax.set_title("(e) frequency correction (alpha = 1)")
        ax = axs[1, 2]
        c = e2["correction"]
        ax.plot(c["ur"], c["corr_over_known_on_cycle"], marker="o", color=HYBRID)
        ax.set_xlabel("Ur")
        ax.set_ylabel("|g| / |f_known| on the limit cycle")
        ax.set_title("(f) size of the correction")
    fig.suptitle(
        "Figure 4. E2: envelope forecasts at the lock-in edges and the learned correction", y=1.01
    )
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------- figure 5
def fig5_headline(
    e3s: dict[str, np.ndarray], v2s: dict[str, np.ndarray], e3: dict[str, Any], path: Path
) -> Path:
    fig, axs = plt.subplots(3, 2, figsize=(12, 7.5), sharex="col")
    for j, sc in enumerate(("T2", "T3")):
        ts = e3s[f"hybrid_{sc}_ts"]
        t0 = ts[0]
        t = ts - t0
        ax = axs[0, j]
        cells = e3["cells"]
        ax.plot(
            t,
            e3s[f"v2_{sc}_e_bg"],
            color=V2,
            lw=1,
            label=f"v2 EnKF twin ({cells['v2'][sc]['field_err_bg']:.2f})",
        )
        ax.plot(
            t,
            e3s[f"hybrid_{sc}_e_pbdw"],
            color=HYBRID,
            lw=1,
            label=f"hybrid + PBDW, m = 8 ({cells['hybrid'][sc]['field_err_pbdw']:.2f})",
        )
        if f"hybrid_{sc}_band_k" in e3s:
            k = e3s[f"hybrid_{sc}_band_k"].astype(int)
            ax.fill_between(
                t[k],
                e3s[f"hybrid_{sc}_band_lo"],
                e3s[f"hybrid_{sc}_band_hi"],
                color=HYBRID,
                alpha=0.2,
                lw=0,
                label="90 % band (members)",
            )
        ax.set_ylabel("relative field error")
        ax.set_title(f"{sc}: field error (median after spin-up)")
        ax.legend(
            fontsize=7,
            loc="upper right",
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.85,
        )
        ax.set_ylim(0, 1.2)
        ax = axs[1, j]
        sl = slice(None)
        ax.plot(t[sl], e3s[f"hybrid_{sc}_y_true"][sl], color=TRUTH, lw=0.8, label="truth y")
        ax.fill_between(
            t,
            e3s[f"hybrid_{sc}_pred_lo"][:, 0],
            e3s[f"hybrid_{sc}_pred_hi"][:, 0],
            color=HYBRID,
            alpha=0.25,
            lw=0,
            label="hybrid 90 % predictive",
        )
        tv = v2s[f"{sc}_ts"] - t0
        ax.plot(tv, v2s[f"{sc}_pred_lo"][:, 0], color=V2, lw=0.6, label="v2 90 % predictive")
        ax.plot(tv, v2s[f"{sc}_pred_hi"][:, 0], color=V2, lw=0.6)
        ax.set_ylabel("y / D")
        ax.legend(fontsize=7, loc="upper right", ncol=3)
        ax = axs[2, j]
        ax.plot(t, e3s[f"hybrid_{sc}_ur_true"], color=TRUTH, label="true Ur")
        ax.plot(tv, v2s[f"{sc}_ur_mean"], color=V2, label="v2")
        ax.fill_between(tv, v2s[f"{sc}_ur_lo"], v2s[f"{sc}_ur_hi"], color=V2, alpha=0.15, lw=0)
        ax.plot(t, e3s[f"hybrid_{sc}_ur_mean"], color=HYBRID, label="hybrid")
        ax.fill_between(
            t, e3s[f"hybrid_{sc}_ur_lo"], e3s[f"hybrid_{sc}_ur_hi"], color=HYBRID, alpha=0.2, lw=0
        )
        ax.set_ylabel("Ur")
        ax.set_xlabel("t (D/U) from the start of the scenario")
        ax.legend(
            fontsize=7,
            loc="upper right",
            ncol=3,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.85,
        )
    fig.suptitle(
        "Figure 5. E3: combined twin against the v2 twin on the T2 step and the T3 ramp "
        "(seed 0; synthetic truth)",
        y=1.0,
    )
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------- figure 6
def fig6_identifiability(e4: dict[str, Any], lockin_tol: float, path: Path) -> Path:
    """lockin_tol: v2 lock-in criterion |f Ur - 1| < tol (f: response frequency, U / D units)."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    rows = e4["rows"]
    ur = [r["ur"] for r in rows]
    ax = axs[0]
    for i, name in enumerate(e4["configs"]):
        ax.semilogy(
            ur,
            [r[f"crlb_rel_{name}"] for r in rows],
            marker=MARKERS[i],
            color=SERIES[i],
            label=name,
            ms=4,
        )
    lock = [r["ur"] for r in rows if abs(r["f"] * r["ur"] - 1.0) < lockin_tol]
    if lock:
        ax.axvspan(min(lock), max(lock), color="#eeeeee", lw=0, zorder=0)
        ax.text(
            0.5 * (min(lock) + max(lock)),
            0.97,
            "lock-in grid points",
            ha="center",
            va="top",
            fontsize=7,
            color="#555555",
            transform=ax.get_xaxis_transform(),
        )
    ax.set_xlabel("Ur")
    ax.set_ylabel("Cramer-Rao bound, sd(Ur) / Ur")
    ax.set_title(f"(a) {e4['window_cycles']}-cycle window, phase and amplitude unknown")
    ax.legend(fontsize=7)
    ax = axs[1]
    if "smoother_ur" in e4:
        sm = e4["smoother_ur"]
        ax.plot(
            [r["ur"] for r in sm],
            [r["ur_err"] for r in sm],
            "o",
            color=HYBRID,
            label="hybrid smoother, mean |error| / Ur",
        )
        ax.plot(
            [r["ur"] for r in sm],
            [r["cov_ur"] for r in sm],
            "s",
            color=V2,
            label="90 % interval coverage of Ur",
        )
        ax.set_xlabel("Ur")
        ax.set_title("(b) empirical: hybrid smoother from y + probes 2, 3")
        ax.legend(fontsize=7)
    fig.suptitle("Figure 6. E4: identifiability of Ur", y=1.03)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------- figure 7
def fig7_table(rows: list[dict[str, Any]], path: Path) -> Path:
    cols = ["metric", "v2 (stored)", "v2 (recomputed)", "this repo", "better"]
    cell = [[r["metric"], r["v2_stored"], r["v2_recomputed"], r["ours"], r["better"]] for r in rows]
    fig, ax = plt.subplots(figsize=(11, 0.32 * len(rows) + 0.8))
    ax.set_axis_off()
    tb = ax.table(
        cellText=cell,
        colLabels=cols,
        loc="center",
        cellLoc="left",
        colWidths=[0.46, 0.13, 0.15, 0.15, 0.08],
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.25)
    for (i, _), c in tb.get_celld().items():
        c.set_edgecolor("#dddddd")
        if i == 0:
            c.set_text_props(weight="bold")
    ax.set_title("Figure 7. v2 and this repository on the shared metrics", pad=8)
    return _save(fig, path)
