"""OpenFOAM backend: render a case from Jinja2 templates, run it, parse and sample it.

Supported version: OpenFOAM 12 (openfoam.org). The flow is solved by
``foamRun -solver incompressibleFluid`` (laminar, PISO). A free cylinder moves
with the ``sixDoFRigidBodyMotion`` motion solver, constrained to y translation,
on a linear spring (and optional linear damper); the mesh moves rigidly near the
cylinder and is morphed out to a fixed outer region.

Run protocol (see docs/METHODS.md):

1. Fixed cylinder: run ``fixed_end_time`` and average forces over the last
   ``fixed_average_time``. The developed flow is the initial condition of every
   free run on the same mesh and time step (the cylinder starts from rest).
2. Free cylinder: run in chunks of ``chunk_time`` until the per-cycle amplitude
   of y has settled (``postprocess.is_settled``) or ``max_settle_time`` is
   reached (flagged as not settled).
3. Recording: sample p, U and vorticity on the lab-frame grid every
   ``sample_interval`` and shift each snapshot into the body frame; record the
   wall-adjacent surface pressures. A schedule can change Ur (the spring
   stiffness) at chunk boundaries during recording.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import jinja2
import numpy as np
from scipy.spatial import cKDTree

from vdt.cache import ResultCache, hash_files, hash_payload
from vdt.config import Config, to_dict
from vdt.mesh import MeshSpec, block_mesh_context
from vdt.nondim import structure_for
from vdt.postprocess import cycles, force_stats, is_settled, response_stats
from vdt.sampling import (
    Grid,
    bilinear,
    grid_from_config,
    read_internal_field,
    sample_body_frame,
)
from vdt.simulators.base import FIXED, FREE, RunData, RunResult, RunSpec

log = logging.getLogger(__name__)

BACKEND_VERSION = 1  # bump when parsing or the run protocol changes
FOAM_BASHRC = Path("/opt/openfoam12/etc/bashrc")
TIME_DECIMALS = 6  # output times are rounded to this many decimals when matched


class SimulationError(RuntimeError):
    """A CFD run failed; ``log_path`` points to the solver log."""

    def __init__(self, message: str, log_path: Path) -> None:
        super().__init__(f"{message} (log: {log_path})")
        self.log_path = log_path


# --------------------------------------------------------------------------- context


def mesh_spec(cfg: Config, level: str) -> MeshSpec:
    """Mesh inputs for a level: cell counts scale with ``levels[level]``, wall cell inversely."""
    s = cfg.mesh.levels[level]
    b, d = cfg.mesh.base, cfg.domain
    return MeshSpec(
        upstream=d.upstream,
        downstream=d.downstream,
        half_height=d.half_height,
        square=d.square,
        n_quarter=round(b.n_quarter * s),
        n_radial=round(b.n_radial * s),
        first_cell=b.first_cell / s,
        n_upstream=round(b.n_upstream * s),
        n_downstream=round(b.n_downstream * s),
        n_lateral=round(b.n_lateral * s),
        depth=d.depth,
    )


def surface_probe_points(cfg: Config) -> list[tuple[float, float]]:
    """Surface probe locations; angle 0 is the front stagnation point (x < 0), counter-clockwise."""
    s = cfg.sampling
    r = s.surface_probe_radius
    return [
        (-r * math.cos(math.radians(a)), -r * math.sin(math.radians(a)))
        for a in s.surface_probe_angles
    ]


def case_context(
    cfg: Config,
    spec: RunSpec,
    ur: float,
    end_time: float,
    record: bool,
    grid: Grid,
    write_interval: float | None = None,
) -> dict[str, Any]:
    """All template values for one solver call (pure function).

    ``write_interval`` must divide the call length so that the call ends on a
    write (the next call restarts from the latest written time); default: the
    settling chunk length.
    """
    f, st = cfg.flow, cfg.structure
    moving = spec.kind == FREE
    structure = structure_for(
        ur if moving else 1.0,
        st.mass_ratio,
        st.damping_ratio,
        f.u_ref,
        f.rho,
        f.diameter,
        cfg.domain.depth,
    )
    p = cfg.protocol
    return {
        "mesh": block_mesh_context(mesh_spec(cfg, spec.mesh)),
        "nu": f.nu,
        "u_ref": f.u_ref,
        "ddt_scheme": cfg.solver.ddt_scheme,
        "moving": moving,
        "record": record,
        "solver": {**to_dict(cfg.solver), "p_solver": "GAMG", "correct_phi": False},
        "end_time": end_time,
        "dt": cfg.time.levels[spec.time],
        "write_interval": p.chunk_time if write_interval is None else write_interval,
        "sample_interval": p.sample_interval,
        "kick": {"v": p.kick_v, "t_on": p.kick_on, "t_off": p.kick_off},
        "surface_probes": surface_probe_points(cfg),
        "grid_points": grid.lab_points().tolist(),
        "motion": to_dict(cfg.motion),
        "structure": {
            "mass": structure.mass,
            "stiffness": structure.stiffness,
            "damping": structure.damping,
        },
    }


def schedule_ur(schedule: tuple[tuple[float, float], ...], ur0: float, t_rec: float) -> float:
    """Ur at recording time ``t_rec`` from a piecewise-linear schedule (constant before/after)."""
    if not schedule:
        return ur0
    ts = np.array([p[0] for p in schedule])
    us = np.array([p[1] for p in schedule])
    return float(np.interp(t_rec, ts, us))


def record_segments(
    schedule: tuple[tuple[float, float], ...],
    ur0: float,
    record_time: float,
    chunk: float,
    ramp_step: float,
    sample_interval: float,
) -> list[tuple[float, float, float]]:
    """Split the recording into (t_start, t_end, Ur) solver calls (times from record start).

    Constant parts are cut into chunks of length ``chunk``. Parts where the
    schedule changes linearly are cut into steps of ``ramp_step`` with Ur taken
    at the step midpoint (a staircase). All boundaries are multiples of the
    sample interval, so snapshot times stay on one uniform grid.
    """

    def snap(t: float) -> float:
        return round(t / sample_interval) * sample_interval

    bounds = {0.0, snap(record_time)}
    for t, _ in schedule:
        if 0.0 < t < record_time:
            bounds.add(snap(t))
    bounds_sorted = sorted(bounds)
    segs: list[tuple[float, float, float]] = []
    for a, b in itertools.pairwise(bounds_sorted):
        ua, ub = schedule_ur(schedule, ur0, a + 1e-9), schedule_ur(schedule, ur0, b - 1e-9)
        step = chunk if abs(ua - ub) < 1e-12 else ramp_step
        n = max(1, math.ceil((b - a) / step - 1e-9))
        edges = [snap(a + (b - a) * k / n) for k in range(n + 1)]
        for s0, s1 in itertools.pairwise(edges):
            if s1 > s0:
                segs.append((s0, s1, schedule_ur(schedule, ur0, 0.5 * (s0 + s1))))
    return segs


# --------------------------------------------------------------------------- parsing


def _time_dirs(base: Path) -> list[Path]:
    if not base.exists():
        return []
    dirs = []
    for d in base.iterdir():
        try:
            float(d.name)
            dirs.append(d)
        except ValueError:
            continue
    return sorted(dirs, key=lambda d: float(d.name))


def _merge_rows(rows: list[np.ndarray]) -> np.ndarray:
    """Concatenate restart pieces; later pieces override earlier rows at equal or later times."""
    out: np.ndarray | None = None
    for r in rows:
        if r.size == 0:
            continue
        if out is None:
            out = r
        else:
            keep = out[:, 0] < r[0, 0] - 1e-9
            out = np.vstack([out[keep], r])
    return out if out is not None else np.zeros((0, 1))


def _numeric_rows(path: Path, ncols: int) -> np.ndarray:
    """Rows of a whitespace-separated data file with exactly ``ncols`` numbers.

    Comment lines, NUL bytes and malformed lines (e.g. a line cut by a crash)
    are skipped. Parentheses are treated as whitespace.
    """
    text = path.read_bytes().replace(b"\x00", b"").decode(errors="replace")
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.replace("(", " ").replace(")", " ").split()
        if len(parts) != ncols:
            continue
        try:
            rows.append([float(v) for v in parts])
        except ValueError:
            continue
    return np.asarray(rows, dtype=float).reshape(-1, ncols)


def parse_force_coeffs(case: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t, CD, CL) from every restart piece of ``postProcessing/forceCoeffs``."""
    rows = []
    for d in _time_dirs(case / "postProcessing" / "forceCoeffs"):
        f = d / "forceCoeffs.dat"
        if f.exists() and f.stat().st_size:
            rows.append(_numeric_rows(f, 6))  # Time Cm Cd Cl Cl(f) Cl(r)
    a = _merge_rows(rows)
    if a.shape[1] < 4:
        raise ValueError(f"no force coefficients in {case}")
    return a[:, 0], a[:, 2], a[:, 3]


def parse_motion_state(case: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t, y, v_y) of the centre of rotation from ``postProcessing/motionState``."""
    rows = []
    for d in _time_dirs(case / "postProcessing" / "motionState"):
        f = d / "sixDoFRigidBodyState.dat"
        if not f.exists():
            continue
        # time, centreOfRotation(3), centreOfMass(3), rotation(3), velocity(3), omega(3)
        a = _numeric_rows(f, 16)
        if len(a):
            rows.append(a[:, [0, 2, 11]])
    a = _merge_rows(rows)
    if a.shape[1] < 3:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    return a[:, 0], a[:, 1], a[:, 2]


def parse_probes(case: Path, name: str = "surfaceProbes") -> tuple[np.ndarray, np.ndarray]:
    """(t, p) with p of shape (n_t, n_probes) from every restart piece."""
    rows = []
    for d in _time_dirs(case / "postProcessing" / name):
        f = d / "p"
        if f.exists() and f.stat().st_size:
            rows.append(np.loadtxt(f, comments="#", ndmin=2))
    a = _merge_rows(rows)
    if a.shape[1] < 2:
        return np.zeros(0), np.zeros((0, 0))
    return a[:, 0], a[:, 1:]


def solver_seconds(log_text: str) -> float:
    """Total solver execution time from an appended foamRun log (sum over restarts), s."""
    total, last = 0.0, 0.0
    for line in log_text.splitlines():
        if line.startswith("ExecutionTime = "):
            v = float(line.split()[2])
            if v < last:  # a new solver call started
                total += last
            last = v
    return total + last


def parse_check_mesh(text: str) -> dict[str, float]:
    """Cell count, max non-orthogonality, max skewness and max aspect ratio from checkMesh."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("cells:"):
            out["cells"] = float(s.split()[1])
        elif s.startswith("Mesh non-orthogonality Max:"):
            out["max_non_orth"] = float(s.split()[3])
        elif s.startswith("Max skewness ="):
            out["max_skewness"] = float(s.split()[3])
        elif s.startswith("Max aspect ratio ="):
            out["max_aspect"] = float(s.split()[4])
        elif "Failed" in s and "mesh checks" in s:
            out["failed_checks"] = float(s.split()[1])
    return out


# --------------------------------------------------------------------------- simulator


class OpenFOAMSimulator:
    """Runs OpenFOAM 12 cases in ``run_root`` and caches parsed results in ``cache``."""

    name = "openfoam"

    def __init__(
        self,
        cfg: Config,
        cases_dir: Path,
        run_root: Path,
        cache: ResultCache,
        bashrc: Path = FOAM_BASHRC,
    ) -> None:
        self.cfg = cfg
        self.cases_dir = Path(cases_dir)
        self.run_root = Path(run_root).resolve()
        self.cache = cache
        self.bashrc = Path(bashrc)
        self.grid = grid_from_config(cfg.sampling, cfg.protocol.y_margin)
        self._env: dict[str, str] | None = None

    # ---------------------------------------------------------------- keys
    def _template_hash(self, kind: str) -> str:
        dirs = [self.cases_dir / "common", self.cases_dir / self._template_name(kind)]
        files = [p for d in dirs for p in d.rglob("*") if p.is_file()]
        return hash_files(files, self.cases_dir)

    @staticmethod
    def _template_name(kind: str) -> str:
        return "fixed_cylinder" if kind == FIXED else "viv_template"

    def fixed_spec(self, mesh: str, time_level: str) -> RunSpec:
        return RunSpec(label=f"fixed_{mesh}_{time_level}", kind=FIXED, mesh=mesh, time=time_level)

    def cache_key(self, spec: RunSpec) -> str:
        c = self.cfg
        payload: dict[str, Any] = {
            "backend": self.name,
            "version": BACKEND_VERSION,
            "spec": spec.key_dict(),
            "flow": to_dict(c.flow),
            "domain": to_dict(c.domain),
            "mesh": to_dict(mesh_spec(c, spec.mesh)),
            "dt": c.time.levels[spec.time],
            "solver": to_dict(c.solver),
            "protocol": to_dict(c.protocol),
            "templates": self._template_hash(spec.kind),
        }
        if spec.kind == FREE:
            payload["structure"] = to_dict(c.structure)
            payload["motion"] = to_dict(c.motion)
            payload["sampling"] = to_dict(c.sampling)
            payload["ramp_update_time"] = c.cases.ramp_update_time
            payload["init"] = self.cache_key(self.fixed_spec(spec.mesh, spec.time))
        return hash_payload(payload)

    def case_dir(self, spec: RunSpec) -> Path:
        return self.run_root / f"{spec.label}_{self.cache_key(spec)}"

    def load_data(self, result: RunResult, fields: tuple[str, ...] | None = None) -> RunData:
        return RunData.load(self.cache.root / result.data_file, fields)

    # ---------------------------------------------------------------- shell
    def _foam_env(self) -> dict[str, str]:
        if self._env is None:
            out = subprocess.run(
                ["bash", "-c", f"source {self.bashrc} >/dev/null 2>&1; env -0"],
                capture_output=True,
                check=True,
            ).stdout
            env = dict(item.split("=", 1) for item in out.decode().split("\0") if "=" in item)
            if "WM_PROJECT_VERSION" not in env:
                raise RuntimeError(f"OpenFOAM environment not found ({self.bashrc})")
            self._env = env
        return self._env

    def _run(self, case: Path, args: list[str], log_name: str, append: bool = False) -> str:
        logf = case / log_name
        with logf.open("a" if append else "w") as fh:
            proc = subprocess.run(
                args, cwd=case, env=self._foam_env(), stdout=fh, stderr=subprocess.STDOUT
            )
        # flush written times to disk: after a hard stop the restart point must be complete
        os.sync()
        if proc.returncode != 0:
            raise SimulationError(f"{args[0]} failed with code {proc.returncode}", logf)
        return logf.read_text() if not append else ""

    def foam_version(self) -> str:
        env = self._foam_env()
        return f"OpenFOAM {env.get('WM_PROJECT_VERSION', '?')} ({env.get('WM_OPTIONS', '?')})"

    # ---------------------------------------------------------------- render
    def _render(self, case: Path, ctx: dict[str, Any], kind: str, only: set[str] | None = None):
        env = jinja2.Environment(
            undefined=jinja2.StrictUndefined,
            keep_trailing_newline=True,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        for d in (self.cases_dir / "common", self.cases_dir / self._template_name(kind)):
            for src in sorted(p for p in d.rglob("*") if p.is_file()):
                rel = src.relative_to(d)
                if only is not None and str(rel) not in only:
                    continue
                dest = case / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(env.from_string(src.read_text()).render(**ctx))

    def _set_end_time(self, case: Path, end: float) -> None:
        f = case / "system" / "controlDict"
        lines = f.read_text().splitlines()
        lines = [f"endTime         {end:.10g};" if ln.startswith("endTime") else ln for ln in lines]
        f.write_text("\n".join(lines) + "\n")

    @staticmethod
    def _latest_time(case: Path) -> float:
        times = [float(d.name) for d in _time_dirs(case)]
        return max(times) if times else 0.0

    # ---------------------------------------------------------------- runs
    def run(self, spec: RunSpec) -> RunResult:
        key = self.cache_key(spec)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if spec.kind == FIXED:
            res = self._run_fixed(spec, key)
        elif spec.kind == FREE:
            res = self._run_free(spec, key)
        else:
            raise ValueError(f"unknown kind {spec.kind}")
        self.cache.put(res)
        return res

    def _prepare(self, spec: RunSpec, ctx: dict[str, Any]) -> tuple[Path, dict[str, float]]:
        case = self.case_dir(spec)
        if (case / "constant" / "polyMesh" / "owner").exists():
            return case, json.loads((case / "vdt_mesh.json").read_text())
        if case.exists():
            shutil.rmtree(case)
        case.mkdir(parents=True)
        self._render(case, ctx, spec.kind)
        self._run(case, ["blockMesh"], "log.blockMesh")
        quality = parse_check_mesh(self._run(case, ["checkMesh"], "log.checkMesh"))
        (case / "vdt_mesh.json").write_text(json.dumps(quality))
        return case, quality

    def _run_fixed(self, spec: RunSpec, key: str) -> RunResult:
        p = self.cfg.protocol
        ctx = case_context(self.cfg, spec, 0.0, p.fixed_end_time, False, self.grid)
        case, quality = self._prepare(spec, ctx)
        t_start = time.time()
        if self._latest_time(case) < p.fixed_end_time - 1e-9:
            self._run(case, ["foamRun"], "log.foamRun", append=True)
        wall = solver_seconds((case / "log.foamRun").read_text()) or time.time() - t_start
        t, cd, cl = parse_force_coeffs(case)
        m = t >= t[-1] - p.fixed_average_time
        fs = force_stats(t[m], cd[m], cl[m])
        dt = self.cfg.time.levels[spec.time]
        stats = {"St": fs.St, "CD_mean": fs.CD_mean, "CL_rms": fs.CL_rms, "CL_amp": fs.CL_amp}
        stats["n_cycles_avg"] = float(fs.n_cycles)
        data = RunData(
            t=t,
            y=np.zeros_like(t),
            cl=cl,
            cd=cd,
            ur_t=np.zeros_like(t),
            ts=np.zeros(0),
            ys=np.zeros(0),
            urs=np.zeros(0),
            fields={},
            wake_p=np.zeros((0, 0)),
            surf_p=np.zeros((0, 0)),
            x=self.grid.x,
            ygrid=self.grid.y,
            mask=self.grid.mask,
        )
        data_file = f"{key}.npz"
        data.save(self.cache.root / data_file)
        return RunResult(
            spec=spec,
            key=key,
            settled=True,
            t_settle=float(t[m][0]),
            t_record=float("nan"),
            stats=stats,
            wall_time=wall,
            n_steps=round(t[-1] / dt),
            backend=self.name,
            data_file=data_file,
            extra={"mesh": quality, "foam": self.foam_version(), "case": case.name},
        )

    def _init_from_fixed(self, case: Path, spec: RunSpec) -> str:
        """Map the developed fixed-cylinder flow onto the free case (same mesh) at t = 0."""
        fspec = self.fixed_spec(spec.mesh, spec.time)
        self.run(fspec)  # cached or computed
        src = self.case_dir(fspec)
        if not src.exists():
            raise SimulationError(f"fixed-cylinder case {src} is missing", case / "log.mapFields")
        self._run(
            case,
            ["mapFields", str(src.resolve()), "-consistent", "-sourceTime", "latestTime"],
            "log.mapFields",
        )
        # mapFields sets aside target fields that the source lacks; restore them
        for f in (case / "0").glob("*.unmapped"):
            f.replace(f.with_suffix(""))
        return fspec.label

    def _run_free(self, spec: RunSpec, key: str) -> RunResult:
        cfg, p = self.cfg, self.cfg.protocol
        ctx = case_context(cfg, spec, spec.ur, p.chunk_time, False, self.grid)
        case, quality = self._prepare(spec, ctx)
        state_file = case / "vdt_state.json"
        state = json.loads(state_file.read_text()) if state_file.exists() else {}
        if not state.get("initialised"):
            state["init"] = self._init_from_fixed(case, spec)
            state["initialised"] = True
            state_file.write_text(json.dumps(state))
        solver_wall = float(state.get("solver_wall", 0.0))
        win, rel, abs_tol = p.settle_window_cycles, p.settle_rel_tol, p.settle_abs_tol

        # ---- settle
        settled = bool(state.get("settled", False))
        t_now = self._latest_time(case)
        if "t_record" not in state:
            while True:
                ty, y, _ = parse_motion_state(case)
                if len(ty):
                    c = cycles(ty, y, level=0.0) if np.ptp(y) > 0 else None
                    if c is not None and is_settled(c.amplitude, win, rel, abs_tol):
                        settled = True
                        break
                if t_now >= (spec.max_settle_time or p.max_settle_time) - 1e-9:
                    log.warning("%s: not settled by t = %.1f", spec.label, t_now)
                    break
                t_next = t_now + p.chunk_time
                self._set_end_time(case, t_next)
                ts0 = time.time()
                self._run(case, ["foamRun"], "log.foamRun", append=True)
                solver_wall += time.time() - ts0
                t_now = self._latest_time(case)
                state["solver_wall"] = solver_wall
                state_file.write_text(json.dumps(state))
            state["settled"] = settled
            state["t_record"] = t_now
            state_file.write_text(json.dumps(state))
        t_rec = float(state["t_record"])

        # ---- record length from the measured response frequency
        ty, y, _ = parse_motion_state(case)
        m = ty <= t_rec + 1e-9
        c = cycles(ty[m], y[m], level=0.0)
        f_resp = float(1.0 / np.mean(c.period[-win:])) if len(c) >= 2 else 1.0 / 6.0
        if spec.record_time > 0:
            rec_len = spec.record_time
        else:
            rec_len = (p.record_cycles + 1) / f_resp
        rec_len = math.ceil(rec_len / p.sample_interval - 1e-9) * p.sample_interval
        segs = record_segments(
            spec.schedule,
            spec.ur,
            rec_len,
            p.chunk_time,
            cfg.cases.ramp_update_time,
            p.sample_interval,
        )

        # ---- record (resumable: snapshots of finished segments are kept in npz parts)
        parts_dir = case / "vdt_parts"
        parts_dir.mkdir(exist_ok=True)
        for i, (s0, s1, ur_seg) in enumerate(segs):
            part = parts_dir / f"part_{i:04d}.npz"
            if part.exists():
                continue
            # fields are written at every sample time (absolute multiples of the sample
            # interval); segment ends are multiples of it, so every segment ends on a write
            ctx = case_context(cfg, spec, ur_seg, t_rec + s1, True, self.grid, p.sample_interval)
            self._render(
                case,
                ctx,
                spec.kind,
                only={"system/controlDict", "constant/dynamicMeshDict", "system/gridPoints"},
            )
            ts0 = time.time()
            # a segment interrupted part-way resumes from its latest written time; the
            # snapshots written so far are kept until the segment is collected
            t_latest = self._latest_time(case)
            if not (t_rec + s0 - 1e-6 <= t_latest <= t_rec + s1 + 1e-6):
                raise SimulationError(
                    f"segment {i} spans {t_rec + s0}-{t_rec + s1}, latest time is {t_latest}",
                    case / "log.foamRun",
                )
            if t_latest < t_rec + s1 - 1e-6:
                self._run(case, ["foamRun"], "log.foamRun", append=True)
            solver_wall += time.time() - ts0
            state["solver_wall"] = solver_wall
            state_file.write_text(json.dumps(state))
            self._collect_snapshots(case, part, t_rec + s0, t_rec + s1, ur_seg)

        # ---- assemble
        data, diag = self._assemble(case, parts_dir, spec, t_rec)
        data_file = f"{key}.npz"
        data.save(self.cache.root / data_file)
        stats = self._free_stats(data, spec, t_rec)
        dt = cfg.time.levels[spec.time]
        return RunResult(
            spec=spec,
            key=key,
            settled=settled,
            t_settle=t_rec,
            t_record=t_rec,
            stats=stats,
            # solver execution time from the log (robust to interruptions and host sleep)
            wall_time=solver_seconds((case / "log.foamRun").read_text()),
            n_steps=round(float(data.t[-1]) / dt),
            backend=self.name,
            data_file=data_file,
            extra={
                "mesh": quality,
                "foam": self.foam_version(),
                "case": case.name,
                "init": state.get("init", ""),
                "f_resp_settle": f_resp,
                "record_length": rec_len,
                "wall_clock_s": solver_wall,
                "n_segments": len(segs),
                **diag,
            },
        )

    def _collect_snapshots(
        self, case: Path, part: Path, t0: float, t1: float, ur_seg: float
    ) -> None:
        """Sample the written times t0 < t <= t1 in the body frame and store them in ``part``.

        Written time directories before t1 are deleted afterwards; t1 is kept
        for the next segment to restart from.
        """
        ty, y, _ = parse_motion_state(case)
        tkey = np.round(ty, TIME_DECIMALS)
        times, fields, surf, nan_out = [], [], [], 0
        surf_pts = np.asarray(surface_probe_points(self.cfg))
        dirs = [d for d in _time_dirs(case) if t0 + 1e-9 < float(d.name) <= t1 + 1e-9]
        for d in dirs:
            t = float(d.name)
            idx = np.nonzero(tkey == round(t, TIME_DECIMALS))[0]
            if len(idx) == 0:
                raise SimulationError(f"no motion state at t = {t}", case / "log.foamRun")
            C = read_internal_field(d / "C")
            U = read_internal_field(d / "U")
            vals = np.column_stack(
                [
                    read_internal_field(d / "p"),
                    U[:, 0],
                    U[:, 1],
                    read_internal_field(d / "vorticity")[:, 2],
                ]
            )
            yc = float(y[idx[-1]])
            body = sample_body_frame(self.grid, C[:, :2], vals, yc)
            nan_out += int(np.isnan(body).sum())
            fields.append(np.nan_to_num(body).astype(np.float32))
            # surface pressure: the cell nearest each body-frame probe point (the
            # wall-adjacent cell, which moves rigidly with the cylinder)
            _, near = cKDTree(C[:, :2]).query(surf_pts + np.array([0.0, yc]))
            surf.append(vals[near, 0])
            times.append(t)
        order = np.argsort(times)
        arr = np.stack([fields[i] for i in order]) if fields else np.zeros((0, 4, *self.grid.shape))
        np.savez_compressed(
            part,
            ts=np.asarray(times)[order],
            fields=arr,
            surf=np.asarray(surf)[order] if surf else np.zeros((0, len(surf_pts))),
            ur=np.full(len(times), ur_seg),
            nan_out=nan_out,
        )
        for d in _time_dirs(case):
            if 0.0 < float(d.name) < t1 - 1e-9:
                shutil.rmtree(d)

    def _assemble(
        self, case: Path, parts_dir: Path, spec: RunSpec, t_rec: float
    ) -> tuple[RunData, dict[str, Any]]:
        ts_l, f_l, ur_l, s_l, nan_out = [], [], [], [], 0
        for part in sorted(parts_dir.glob("part_*.npz")):
            with np.load(part) as z:
                ts_l.append(z["ts"])
                f_l.append(z["fields"])
                ur_l.append(z["ur"])
                s_l.append(z["surf"] if "surf" in z.files else None)
                nan_out += int(z["nan_out"])
        ts = np.concatenate(ts_l)
        fields = np.concatenate(f_l)
        urs = np.concatenate(ur_l)
        t, cd, cl = parse_force_coeffs(case)
        ty, y, _ = parse_motion_state(case)
        y_t = np.interp(t, ty, y)
        ys = np.interp(ts, ty, y)
        ur_t = np.where(
            t < t_rec, spec.ur, np.interp(t, ts, urs, left=urs[0] if len(urs) else spec.ur)
        )
        n_surf = len(self.cfg.sampling.surface_probe_angles)
        # parts written before the Python surface sampling existed have no surface data
        surf = np.concatenate(
            [
                a if a is not None else np.full((len(t_), n_surf), np.nan)
                for a, t_ in zip(s_l, ts_l, strict=True)
            ]
        )
        wake_pts = np.asarray(self.cfg.sampling.wake_probes, dtype=float)
        wake = bilinear(self.grid, fields[:, 0], wake_pts)
        data = RunData(
            t=t,
            y=y_t,
            cl=cl,
            cd=cd,
            ur_t=ur_t,
            ts=ts,
            ys=ys,
            urs=urs,
            fields={"vorticity": fields[:, 3], "u": fields[:, 1], "v": fields[:, 2]},
            wake_p=wake,
            surf_p=surf,
            x=self.grid.x,
            ygrid=self.grid.y,
            mask=self.grid.mask,
        )
        dts = np.diff(ts)
        diag = {
            "n_snapshots": len(ts),
            "snapshot_dt_min": float(dts.min()) if len(dts) else 0.0,
            "snapshot_dt_max": float(dts.max()) if len(dts) else 0.0,
            "nan_outside_mask": nan_out,
            "max_abs_y": float(np.max(np.abs(y))) if len(y) else 0.0,
            "surface_probe_nan": int(np.isnan(surf).sum()),
        }
        return data, diag

    def _free_stats(self, data: RunData, spec: RunSpec, t_rec: float) -> dict[str, float]:
        """Response and force statistics over the recording window (constant-Ur runs)."""
        m = data.t > t_rec
        f_n = 1.0 / spec.ur  # U = D = 1
        rs = response_stats(data.t[m], data.y[m], f_n)
        fs = force_stats(data.t[m], data.cd[m], data.cl[m])
        return {
            "A_mean": rs.A_mean,
            "A_max": rs.A_max,
            "A_rms_sqrt2": rs.A_rms_sqrt2,
            "f": rs.f,
            "f_ratio": rs.f_ratio,
            "n_cycles": float(rs.n_cycles),
            "CD_mean": fs.CD_mean,
            "CL_rms": fs.CL_rms,
            "St_lift": fs.St,
        }

    # ---------------------------------------------------------------- mesh check
    def deformed_mesh_quality(self, spec: RunSpec, extra_time: float, write_every: int) -> dict:
        """Mesh quality at the largest displacement over ``extra_time`` after the run.

        Copies the finished case, runs it on for ``extra_time`` writing every
        ``write_every`` steps, and runs checkMesh at the written time with the
        largest |y|.
        """
        src = self.case_dir(spec)
        dst = src.with_name(src.name + "_meshcheck")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("vdt_parts", "postProcessing"))
        t0 = self._latest_time(dst)
        ctx = case_context(
            self.cfg,
            spec,
            schedule_ur(spec.schedule, spec.ur, 1e9),
            t0 + extra_time,
            False,
            self.grid,
        )
        self._render(dst, ctx, spec.kind, only={"system/controlDict"})
        cd = dst / "system" / "controlDict"
        text = cd.read_text()
        text = text.replace("writeControl    runTime;", "writeControl    timeStep;", 1)
        lines = [
            f"writeInterval   {write_every};" if ln.startswith("writeInterval") else ln
            for ln in text.splitlines()
        ]
        lines = ["purgeWrite      0;" if ln.startswith("purgeWrite") else ln for ln in lines]
        cd.write_text("\n".join(lines) + "\n")
        self._run(dst, ["foamRun"], "log.foamRun")
        ty, y, _ = parse_motion_state(dst)
        written = [float(d.name) for d in _time_dirs(dst) if float(d.name) > t0]
        yw = np.interp(written, ty, y)
        t_peak = written[int(np.argmax(np.abs(yw)))]
        q = parse_check_mesh(
            self._run(dst, ["checkMesh", "-time", f"{t_peak:.10g}"], "log.checkMesh")
        )
        q["t_peak"] = t_peak
        q["y_peak"] = float(yw[int(np.argmax(np.abs(yw)))])
        shutil.rmtree(dst)
        return q
