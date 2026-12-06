"""Figures. One style, a colour-blind-safe categorical palette, PNG (200 dpi) and PDF.

Style and palette follow the author's earlier projects. Every figure carries a
footer stating where its data come from. Figure functions take plain data (the
experiment JSON and npz files) and write ``<name>.png`` and ``<name>.pdf``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cc2"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
MODEL_COLORS = {"dmd": YELLOW, "pod_lstm": BLUE, "cae_lstm": PURPLE}
MODEL_NAMES = {"dmd": "DMD", "pod_lstm": "POD-LSTM", "cae_lstm": "CAE-LSTM"}
NOTE = "Simulation data: OpenFOAM 12, 2D laminar flow, Re = 100, m* = 10, zeta = 0."
NOTE_TWIN = (
    NOTE + " Truth and sensor readings are synthetic (CFD runs unseen in training, Gaussian noise)."
)


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 1.5,
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(
    fig: plt.Figure, out: Path, name: str, dpi: int, note: str = NOTE, footer_y: float = -0.01
) -> list[Path]:
    """Add the provenance footer and write ``name``.png and ``name``.pdf into ``out``."""
    if note:
        fig.text(0.01, footer_y, note, fontsize=6.5, color=MUTED, ha="left", va="top")
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=dpi, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(paths[1], bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return paths


# ---------------------------------------------------------------- Figure 1


def fig_schematic(setup: dict[str, Any], out: Path, dpi: int) -> list[Path]:
    """Domain, boundary conditions, sampling window and the dimensionless groups."""
    up, down, hh = setup["upstream"], setup["downstream"], setup["half_height"]
    s = setup["sampling"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.grid(False)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-up, -hh), up + down, 2 * hh, fc="#f4f6f8", ec=MUTED, lw=0.8))
    ax.add_patch(
        Rectangle(
            (s["x0"], s["y0"]),
            s["x1"] - s["x0"],
            s["y1"] - s["y0"],
            fc="none",
            ec=BLUE,
            lw=1.0,
            ls="--",
        )
    )
    ax.add_patch(Circle((0, 0), 1.2, fc="white", ec=INK, lw=1.2))
    zz = np.linspace(0, 1, 60)
    ax.plot(0.25 * np.sin(zz * 10 * np.pi), 1.2 + 2.6 * zz, color=INK, lw=0.8)
    ax.text(0.5, 3.0, "k", fontsize=8)
    ax.annotate(
        "", (0, 4.3), (0, -4.3), arrowprops={"arrowstyle": "<->", "color": ORANGE, "lw": 1.0}
    )
    ax.text(0.4, -4.6, "y(t)", color=ORANGE, fontsize=8)
    for yy in np.linspace(-hh + 2, hh - 2, 5):
        ax.annotate(
            "",
            (-up + 2.5, yy),
            (-up + 0.3, yy),
            arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.9},
        )
    fs = 7.2
    ax.text(-up + 0.3, hh + 0.6, "inlet: u = (U, 0)", color=BLUE, fontsize=fs)
    ax.text(down - 0.3, hh + 0.6, "outlet: p = 0", color=MUTED, fontsize=fs, ha="right")
    ax.text(0.45 * down, hh + 0.6, "top and bottom: slip", color=MUTED, fontsize=fs, ha="center")
    ax.text(
        s["x1"], s["y1"] + 0.4, "sampling window (body frame)", color=BLUE, fontsize=fs, ha="right"
    )
    ax.text(-up + 1, -hh + 1.0, f"{up:g}D", fontsize=fs, color=MUTED)
    ax.text(down - 1, -hh + 1.0, f"{down:g}D", fontsize=fs, color=MUTED, ha="right")
    ax.text(
        down + 2,
        0,
        "Re = U D / nu = 100\n"
        "Ur = U / (f_n D),  f_n = sqrt(k/m) / (2 pi)\n"
        "m* = m / (rho pi D^2 / 4) = 10\n"
        "zeta = c / (2 sqrt(k m)) = 0\n\n"
        "cylinder: transverse motion only,\n"
        "linear spring k; Ur set by k\n"
        f"domain {up:g}D upstream, {down:g}D downstream,\n"
        f"+/-{hh:g}D lateral (blockage {100 / (2 * hh):.0f} %)",
        fontsize=fs,
        va="center",
    )
    ax.set_xlim(-up - 1, down + 22)
    ax.set_ylim(-hh - 1.5, hh + 1.8)
    ax.text(0, -1.9, "D", ha="center", fontsize=fs)
    return save(
        fig, out, "fig1_schematic", dpi, note="Schematic, not to scale for the cylinder (enlarged)."
    )


# ---------------------------------------------------------------- Figure 2


def fig_e0(
    e0: dict[str, Any], resp: dict[str, Any], lit: dict[str, Any], out: Path, dpi: int
) -> list[Path]:
    """Fixed-cylinder benchmark, mesh and time-step table, VIV response against Ur."""
    fig = plt.figure(figsize=(9.2, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.45, wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    b = e0["benchmark"]
    names = ["St", "CD_mean", "CL_rms"]
    labels = ["St", "mean CD", "RMS CL"]
    vals = [b[n]["value"] / b[n]["ref"] for n in names]
    tols = [b[n]["tol"] for n in names]
    ax0.bar(range(3), vals, color=BLUE, width=0.5)
    for i, t in enumerate(tols):
        ax0.add_patch(Rectangle((i - 0.35, 1 - t), 0.7, 2 * t, fc=AQUA, alpha=0.18, ec="none"))
        ax0.text(i, vals[i] + 0.01, f"{b[names[i]]['value']:.3f}", ha="center", fontsize=7.5)
    ax0.axhline(1.0, color=INK, lw=0.8)
    ax0.set_xticks(range(3), labels)
    ax0.set_ylim(0.8, 1.2)
    ax0.set_ylabel("value / reference")
    ax0.set_title("(a) fixed cylinder, Re = 100 (band: tolerance)")
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.axis("off")
    rows = []
    for key, lab in (
        ("fixed_mesh", "fixed, mesh"),
        ("fixed_time", "fixed, dt"),
        ("free_mesh", "free, mesh"),
        ("free_time", "free, dt"),
    ):
        for q, d in e0["checks"][key].items():
            rows.append(
                [
                    lab,
                    {"f": "f", "St": "St", "CD_mean": "mean CD", "A_mean": "A/D"}[q],
                    f"{d['coarse']:.4f}",
                    f"{d['fine']:.4f}",
                    f"{100 * d['rel_change']:.2f} %",
                    f"{100 * d['tol']:.0f} %",
                    "pass" if d["pass"] else "FAIL",
                ]
            )
    tb = ax1.table(
        cellText=rows,
        colLabels=["check", "qty", "chosen", "finer", "change", "limit", ""],
        loc="center",
        cellLoc="center",
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(6.8)
    tb.auto_set_column_width(list(range(7)))
    tb.scale(1.0, 1.15)
    for (r, _c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(weight="bold")
    ax1.set_title(f"(b) chosen vs finer setting (free: Ur = {e0['fsi_ur']:g})")
    rws = resp["rows"]
    ur = np.array([r["ur"] for r in rws])
    A = np.array([r["A_mean"] for r in rws])
    fr = np.array([r["f_ratio"] for r in rws])
    grp = np.array([r.get("group", "train") for r in rws])
    ax2 = fig.add_subplot(gs[1, 0])
    lo, hi = lit["A_peak_range"]
    ax2.axhspan(lo, hi, color=AQUA, alpha=0.15, lw=0)
    ax2.text(ur.min(), hi + 0.01, "literature peak A/D range", fontsize=7, color=AQUA, va="bottom")
    for g, mk, col in (("train", "o", BLUE), ("interp", "s", ORANGE), ("extrap", "^", PURPLE)):
        m = grp == g
        ax2.plot(ur[m], A[m], mk, color=col, ms=4.5, label=g, ls="none")
    o = np.argsort(ur)
    ax2.plot(ur[o], A[o], color=MUTED, lw=0.7, zorder=0)
    ax2.set_xlabel("Ur")
    ax2.set_ylabel("A/D (mean cycle amplitude)")
    ax2.set_title("(c) response amplitude")
    ax2.legend(loc="upper right")
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(ur[o], fr[o], "o-", color=BLUE, ms=4)
    ax3.plot(
        ur[o],
        resp["St_fixed"] * ur[o],
        "--",
        color=MUTED,
        lw=1,
        label="f_St / f_n (fixed-cylinder St)",
    )
    ax3.axhline(1.0, color=INK, lw=0.7)
    if resp.get("lockin_band"):
        a, b2 = resp["lockin_band"]
        ax3.axvspan(a, b2, color=YELLOW, alpha=0.15, lw=0, label="lock-in (|f/f_n - 1| <= tol)")
    ax3.set_xlabel("Ur")
    ax3.set_ylabel("f / f_n")
    ax3.set_title("(d) response frequency")
    ax3.legend(loc="upper left")
    return save(fig, out, "fig2_e0_verification", dpi)


# ---------------------------------------------------------------- Figure 3


def fig_vorticity(
    snaps: list[dict[str, Any]], x: np.ndarray, y: np.ndarray, mask: np.ndarray, out: Path, dpi: int
) -> list[Path]:
    """Body-frame vorticity snapshots across lock-in."""
    n = len(snaps)
    fig, axs = plt.subplots(n, 1, figsize=(7.6, 3.0 * n), sharex=True, layout="constrained")
    axs = np.atleast_1d(axs)
    lev = np.linspace(-2.5, 2.5, 41)
    for ax, s in zip(axs, snaps, strict=True):
        w = np.ma.masked_array(s["field"], mask)
        cs = ax.contourf(
            x, y, np.clip(w, lev[0], lev[-1]), levels=lev, cmap="RdBu_r", extend="both"
        )
        ax.add_patch(Circle((0, 0), 0.5, fc="#d9d9d6", ec=INK, lw=0.6))
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_ylabel("y/D (body frame)")
        ax.set_title(s["title"], loc="left", fontsize=8.5)
    axs[-1].set_xlabel("x/D")
    fig.colorbar(cs, ax=axs, shrink=0.7, label="vorticity w D/U", ticks=[-2.5, -1.25, 0, 1.25, 2.5])
    return save(fig, out, "fig3_vorticity", dpi)


# ---------------------------------------------------------------- Figure 4


def fig_e1(
    e1: dict[str, Any],
    show: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    out: Path,
    dpi: int,
) -> list[Path]:
    """POD spectrum, rollout error vs horizon, y(t) and wake fields."""
    fig = plt.figure(figsize=(9.6, 9.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 0.9, 1.2], hspace=0.5, wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    en = np.asarray(e1["pod"]["energy"])
    ax.plot(np.arange(1, len(en) + 1), np.clip(1 - en, 1e-6, None), color=BLUE)
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1.5)
    ax.axvline(e1["pod"]["r"], color=ORANGE, lw=1, ls="--")
    ax.text(e1["pod"]["r"] * 1.05, 0.3, f"r = {e1['pod']['r']}", color=ORANGE, fontsize=7.5)
    ax.set_xlabel("number of POD modes")
    ax.set_ylabel("1 - captured energy")
    ax.set_title("(a) POD energy (training)")
    H = [int(h) for h in next(iter(e1["summary"]["interp"].values()))["field_err"]]
    for j, g in enumerate(("interp", "extrap")):
        ax = fig.add_subplot(gs[0, 1 + j])
        for name, col in MODEL_COLORS.items():
            v = [
                e1["summary"][g][name]["field_err"][str(h)]
                if str(h) in e1["summary"][g][name]["field_err"]
                else e1["summary"][g][name]["field_err"][h]
                for h in H
            ]
            ax.plot(H, v, "o-", color=col, ms=3.5, label=MODEL_NAMES[name])
        ax.set_xscale("log")
        ax.set_xticks(H, [str(h) for h in H])
        ax.set_xlabel("rollout horizon (cycles)")
        ax.set_ylabel("relative L2 field error")
        ax.set_title(
            f"({'bc'[j]}) {'interpolation' if g == 'interp' else 'extrapolation'} (median)"
        )
        if j == 0:
            ax.legend()
    ax = fig.add_subplot(gs[1, :])
    _dt, spc = float(show["dt"]), float(show["spc"])
    yt = show["pod_lstm_y_true"]
    tc = np.arange(len(yt)) / spc
    ax.plot(tc, yt, color=INK, lw=1.8, label="CFD")
    for name, col in MODEL_COLORS.items():
        ax.plot(tc, show[f"{name}_y_pred"], color=col, lw=1.0, label=MODEL_NAMES[name])
    ax.set_xlabel("cycles after warm-up")
    ax.set_ylabel("y/D")
    ax.set_title(f"(d) closed-loop rollout of y, {show['label']} (unseen Ur)")
    ax.legend(ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=7)
    lev = np.linspace(-2.5, 2.5, 41)
    panels = [("CFD", show["truth_fields"])] + [
        (MODEL_NAMES[n], show[f"{n}_fields"]) for n in MODEL_COLORS
    ]
    sub = gs[2, :].subgridspec(2, 4, wspace=0.08, hspace=0.25)
    for i, (lab, f) in enumerate(panels):
        for j, h in enumerate((5, 20)):
            a = fig.add_subplot(sub[j, i])
            a.contourf(
                x,
                y,
                np.clip(np.ma.masked_array(f[j], mask), lev[0], lev[-1]),
                levels=lev,
                cmap="RdBu_r",
            )
            a.add_patch(Circle((0, 0), 0.5, fc="#d9d9d6", ec=INK, lw=0.4))
            a.set_aspect("equal")
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            a.set_title(f"{lab}, {h} cycles", fontsize=7.5)
    top = max(a.get_position().y1 for a in fig.axes[-8:])
    fig.text(
        0.5,
        top + 0.035,
        "(e) vorticity after 5 and 20 cycles of closed-loop rollout",
        ha="center",
        fontsize=9.5,
        weight="bold",
    )
    return save(fig, out, "fig4_e1_rom", dpi)


# ---------------------------------------------------------------- Figure 5


def fig_e2_headline(
    sr: dict[str, np.ndarray],
    name: str,
    t_change: float,
    period: float,
    probe_label: str,
    out: Path,
    dpi: int,
    fname: str | None = None,
    title_suffix: str = "",
) -> list[Path]:
    """Truth, open-loop ROM and EnKF twin for y and one probe, and the Ur estimate."""
    g = lambda k: sr[f"{name}_{k}"]  # noqa: E731
    ts = g("ts")
    tc = (ts - t_change) / period
    fig, axs = plt.subplots(3, 1, figsize=(10.6, 7.2), sharex=True)
    ax = axs[0]
    ax.plot(
        tc, g("open_y"), color=YELLOW, lw=1.0, label="open-loop ROM (Ur fixed at the initial value)"
    )
    ax.fill_between(
        tc,
        g("pred_lo")[:, 0],
        g("pred_hi")[:, 0],
        color=BLUE,
        alpha=0.25,
        lw=0,
        label="twin, 90 % predictive band",
    )
    ax.plot(tc, g("y_true"), color=INK, lw=1.0, label="truth (CFD, synthetic)")
    ax.plot(tc, g("y_mean"), color=BLUE, lw=0.9, ls="--", label="twin, analysis mean")
    ax.set_ylabel("y/D")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    ax.set_title(f"(a) displacement, {name}{title_suffix}")
    ax = axs[1]
    ax.fill_between(
        tc,
        g("pred_lo")[:, 1],
        g("pred_hi")[:, 1],
        color=BLUE,
        alpha=0.25,
        lw=0,
        label="twin, 90 % predictive band",
    )
    ax.plot(tc, g("probes_true")[:, 0], color=INK, lw=1.0, label="truth")
    ax.plot(tc, g("obs")[:, 1], ".", color=ORANGE, ms=1.5, label="noisy reading")
    ax.set_ylabel("p / (rho U^2)")
    ax.set_title(f"(b) wake pressure probe {probe_label}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    ax = axs[2]
    ax.fill_between(
        tc, g("ur_lo"), g("ur_hi"), color=BLUE, alpha=0.25, lw=0, label="twin, 90 % interval"
    )
    ax.plot(tc, g("ur_mean"), color=BLUE, lw=1.2, label="twin, ensemble mean")
    ax.plot(tc, g("ur_true"), color=INK, lw=1.2, label="truth")
    ax.set_ylabel("Ur")
    ax.set_xlabel("cycles after the change")
    ax.set_title("(c) reduced-velocity estimate")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    for a in axs:
        a.axvline(0, color=MUTED, lw=0.8, ls=":")
    return save(fig, out, fname or f"fig5_e2_{name.lower()}", dpi, note=NOTE_TWIN)


# ---------------------------------------------------------------- Figure 6


def fig_e2_studies(
    e2: dict[str, Any], levels: list[float], n_seeds: int, out: Path, dpi: int
) -> list[Path]:
    """Field error vs number of probes, coverage vs nominal, ensemble size."""
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.2))
    vs = e2["virtual_sensing"]
    ax = axs[0]
    ax.plot(
        [v["k"] for v in vs],
        [v["field_err_median"] for v in vs],
        "o-",
        color=BLUE,
        label="full-field norm",
    )
    ax.plot(
        [v["k"] for v in vs],
        [v["field_err_fluct_median"] for v in vs],
        "s--",
        color=ORANGE,
        label="fluctuation norm",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks([v["k"] for v in vs], [str(v["k"]) for v in vs])
    ax.set_xlabel("number of pressure probes k (no y)")
    ax.set_ylabel("field error after 10 cycles")
    ax.set_title("(a) virtual sensing, T1")
    ax.legend()
    ax = axs[1]
    cc = e2["T1"]["coverage_curve"]
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8)
    for k, col, lab in (
        ("y", BLUE, "y (predictive)"),
        ("probes", AQUA, "probes (predictive)"),
        ("ur", ORANGE, "Ur (posterior)"),
    ):
        ax.plot(levels, cc[k], "o-", color=col, ms=3.5, label=lab)
    ax.set_xlabel("nominal interval")
    ax.set_ylabel("empirical coverage")
    ax.set_title(f"(b) calibration, T1, {n_seeds} seeds")
    ax.legend()
    ax = axs[2]
    es = e2["ensemble_size"]
    Ns = [e["N"] for e in es]
    ax.plot(Ns, [e["field_err_median"] for e in es], "o-", color=BLUE, label="field error")
    ax.plot(Ns, [e["ur_err_median"] for e in es], "s-", color=ORANGE, label="Ur error")
    ax.set_xlabel("ensemble size N")
    ax.set_ylabel("relative error (cycle 10 to 11)")
    ax2 = ax.twinx()
    ax2.plot(Ns, [e["cov_y_mean"] for e in es], "^--", color=AQUA, label="y coverage")
    ax2.set_ylabel("y coverage (90 % nominal)", color=AQUA)
    ax2.set_ylim(0, 1.05)
    ax2.grid(False)
    ax.set_title("(c) ensemble size, T1")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right")
    fig.tight_layout()
    return save(fig, out, "fig6_e2_studies", dpi, note=NOTE_TWIN)


# ---------------------------------------------------------------- Figure 7


def fig_speed(rows: list[dict[str, Any]], out: Path, dpi: int) -> list[Path]:
    """Wall time per snapshot interval and real-time factor."""
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    labs = [r["label"] for r in rows]
    rtf = [r["rtf"] for r in rows]
    ax.barh(range(len(rows)), rtf, color=[ORANGE, BLUE, PURPLE, AQUA][: len(rows)])
    ax.set_xscale("log")
    ax.axvline(1.0, color=INK, lw=0.8)
    ax.set_yticks(range(len(rows)), labs)
    for i, r in enumerate(rows):
        ax.text(
            rtf[i] * 1.15,
            i,
            f"{r['wall']:.2g} s per step, RTF {rtf[i]:.3g}",
            va="center",
            fontsize=7.5,
        )
    ax.set_xlabel("real-time factor (simulated time / wall time; D/U = 1 s)")
    ax.set_title("Speed per snapshot interval (0.3 D/U)")
    ax.set_xlim(min(rtf) / 3, max(rtf) * 200)
    return save(
        fig,
        out,
        "fig7_speed",
        dpi,
        note="One CPU process per run (Intel i7-6820HQ, WSL2). CFD: medium mesh, dt = 0.01 D/U.",
        footer_y=-0.12,
    )


# ---------------------------------------------------------------- v2


def fig_v2_rom(v2: dict[str, Any], resp: list[dict[str, Any]], out: Path, dpi: int) -> list[Path]:
    """GP interpolation of the response across Ur with its uncertainty, and ROM errors."""
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.3))
    tags = [k for k in ("v2_8ur", "v2_12ur") if k in v2["e1"]]
    styles = {"v2_8ur": (BLUE, "8 training values"), "v2_12ur": (ORANGE, "12 training values")}
    for tag in tags:
        rel = v2["e1"][tag]["reliability"]
        u = np.asarray(rel["ur"])
        col, lab = styles[tag]
        A, sA = np.asarray(rel["A_y"]), np.asarray(rel["A_y_std"])
        axs[0].plot(u, A, color=col, label=f"GP mean, {lab}")
        axs[0].fill_between(u, A - 2 * sA, A + 2 * sA, color=col, alpha=0.15, lw=0)
        f, sf = np.asarray(rel["f"]), np.asarray(rel["f_rel_std"]) * np.asarray(rel["f"])
        axs[1].plot(u, f, color=col, label=lab)
        axs[1].fill_between(u, f - 2 * sf, f + 2 * sf, color=col, alpha=0.15, lw=0)
    for g, mk in (("train", "o"), ("extra", "D"), ("interp", "s"), ("extrap", "^")):
        rr = [r for r in resp if r["group"] == g]
        axs[0].plot(
            [r["ur"] for r in rr],
            [r["A_mean"] for r in rr],
            mk,
            color=INK,
            ms=3.5,
            mfc=INK if g in ("train", "extra") else "none",
            ls="none",
            label="CFD, extra training (v2)" if g == "extra" else f"CFD, {g}",
        )
    axs[0].set_xlabel("Ur")
    axs[0].set_ylabel("A/D (fundamental of y)")
    axs[0].set_title("(a) amplitude: GP mean +/- 2 sd")
    axs[0].legend(fontsize=6.5)
    axs[1].set_xlabel("Ur")
    axs[1].set_ylabel("response frequency f D/U")
    axs[1].set_title("(b) frequency: GP mean +/- 2 sd")
    ax = axs[2]
    e1 = v2["e1"]["v2_8ur"]
    H = sorted(int(h) for h in e1["interp"]["phase_amp"]["field_err"])
    names = {
        "dmd": "DMD",
        "pod_lstm": "POD-LSTM",
        "cae_lstm": "CAE-LSTM",
        "phase_amp": "phase-amplitude",
    }
    colors = {"dmd": YELLOW, "pod_lstm": BLUE, "cae_lstm": PURPLE, "phase_amp": AQUA}
    for m, c in colors.items():
        if m not in e1["interp"]:
            continue
        ax.plot(
            H,
            [e1["interp"][m]["field_err"][str(h)] for h in H],
            "o-",
            color=c,
            ms=3,
            label=names[m],
        )
        ax.plot(
            H,
            [e1["interp"][m]["field_err_aligned"][str(h)] for h in H],
            "o--",
            color=c,
            ms=3,
            lw=0.9,
        )
    ax.set_xscale("log")
    ax.set_xticks(H, [str(h) for h in H])
    ax.set_xlabel("rollout horizon (cycles)")
    ax.set_ylabel("relative L2 field error")
    ax.set_title("(c) unseen Ur, 8 values (dashed: phase-aligned)")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    return save(fig, out, "fig8_v2_rom", dpi)
