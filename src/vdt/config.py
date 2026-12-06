"""Typed configuration loaded from YAML.

Every number used by the pipeline is defined in ``configs/default.yaml`` and
reaches the code through the dataclasses below. Unknown or missing keys raise
an error so that a typo in the YAML cannot silently fall back to a default.
Adapted from the loader of the author's ``synjet-cooling-surrogate`` project.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ComputeConfig:
    n_workers: int
    torch_threads: int
    max_retries: int


@dataclass(frozen=True)
class FlowConfig:
    Re: float
    u_ref: float
    diameter: float
    rho: float

    @property
    def nu(self) -> float:
        """Kinematic viscosity U D / Re, m^2/s."""
        return self.u_ref * self.diameter / self.Re


@dataclass(frozen=True)
class StructureConfig:
    mass_ratio: float
    damping_ratio: float


@dataclass(frozen=True)
class DomainConfig:
    upstream: float
    downstream: float
    half_height: float
    square: float
    depth: float


@dataclass(frozen=True)
class MeshBase:
    n_quarter: int
    n_radial: int
    first_cell: float
    n_upstream: int
    n_downstream: int
    n_lateral: int


@dataclass(frozen=True)
class MeshConfig:
    production: str
    base: MeshBase
    levels: dict[str, float]


@dataclass(frozen=True)
class TimeConfig:
    production: str
    levels: dict[str, float]


@dataclass(frozen=True)
class SolverConfig:
    ddt_scheme: str
    n_outer: int
    n_correctors: int
    n_non_orth: int
    p_tol: float
    p_rel_tol: float
    u_tol: float


@dataclass(frozen=True)
class MotionConfig:
    inner_distance: float
    outer_distance: float
    acceleration_relaxation: float
    ode_solver: str


@dataclass(frozen=True)
class ProtocolConfig:
    kick_v: float
    kick_on: float
    kick_off: float
    fixed_end_time: float
    fixed_average_time: float
    chunk_time: float
    settle_window_cycles: int
    settle_rel_tol: float
    settle_abs_tol: float
    max_settle_time: float
    record_cycles: int
    sample_interval: float
    y_margin: float


@dataclass(frozen=True)
class SamplingConfig:
    x0: float
    x1: float
    y0: float
    y1: float
    nx: int
    ny: int
    mask_radius: float
    surface_probe_angles: list[float]
    surface_probe_radius: float
    wake_probes: list[list[float]]


@dataclass(frozen=True)
class TruthCase:
    kind: str
    ur: float
    ur_after: float = 0.0
    record_cycles: int = 0
    pre_cycles: int = 0
    ramp_cycles: int = 0
    post_cycles: int = 0


@dataclass(frozen=True)
class CasesConfig:
    train_ur: list[float]
    interp_ur: list[float]
    train_ur_extra: list[float]
    extrap_ur: list[float]
    truth: dict[str, TruthCase]
    ramp_update_time: float
    max_settle_time: float


@dataclass(frozen=True)
class VerificationConfig:
    St_ref: float
    CD_ref: float
    CL_rms_ref: float
    St_tol: float
    CD_tol: float
    CL_rms_tol: float
    fsi_ur: float
    mesh_pair: list[str]
    time_pair: list[str]
    check_time_level: str
    check_record_cycles: int
    check_max_settle_time: float
    mesh_St_tol: float
    mesh_CD_tol: float
    mesh_A_tol: float
    A_peak_range: list[float]
    lockin_ratio_tol: float
    max_non_orth: float
    max_skewness: float


@dataclass(frozen=True)
class DMDConfig:
    mode: str
    rank: int


@dataclass(frozen=True)
class LSTMConfig:
    hidden: int
    layers: int
    lr: float
    batch: int
    tf_epochs: int
    ss_epochs: int
    seq_len: int
    rollout_max: int
    weight_decay: float
    grad_clip: float
    batches_per_epoch: int
    input_noise: float
    val_every: int
    val_steps: int


@dataclass(frozen=True)
class CAEConfig:
    channels: list[int]
    latent_candidates: list[int]
    latent_slack: float
    epochs: int
    lr: float
    batch: int
    snapshot_stride: int


@dataclass(frozen=True)
class ROMConfig:
    field: str
    warmup_steps: int
    val_fraction: float
    horizons_cycles: list[int]
    amp_cycles: int
    pod_common_scale: bool
    pod_energy: float
    dmd: DMDConfig
    lstm: LSTMConfig
    cae: CAEConfig


@dataclass(frozen=True)
class ROMv2Config:
    harmonics: int
    kernel: str
    reference: str
    scaled: bool
    grid: list[float]

    def ur_grid(self):
        import numpy as np

        lo, hi, step = self.grid
        return np.arange(lo, hi + step / 2, step)


@dataclass(frozen=True)
class TwinConfig:
    ensemble: int
    ensemble_study: list[int]
    inflation_method: str
    inflation_grid: list[float]
    ur_prior_mean: float
    ur_prior_std: float
    ur_jitter: float
    init_spread: float
    sigma_y: float
    sigma_p_frac: float
    probes_default: list[int]
    k_sensors: list[int]
    seeds: int
    hidden_update: str
    interval: float
    coverage_levels: list[float]
    spinup_cycles: float
    tuning_run_ur: float
    tuning_seeds: int
    study_seeds: int
    probe_alphas: list[float]
    probe_quad: int
    sensor_order: list[int]
    t1_window: list[float]
    reconverge_tol: float


@dataclass(frozen=True)
class TwinV2Config:
    ensemble: int
    ensemble_study: list[int]
    ur_noise_grid: list[float]
    rtps_grid: list[float]
    tuning_seeds: int
    tuning_runs: list[float]
    phase_floor: float
    alpha_rho: float
    alpha_noise: float


@dataclass(frozen=True)
class TargetsConfig:
    rom_field_err_5: float
    rom_amp_err: float
    rom_freq_err_10: float
    twin_ratio_10: float
    twin_ur_err_10: float
    twin_ur_cover: float
    twin_step_cycles: float
    twin_cover_lo: float
    twin_cover_hi: float


@dataclass(frozen=True)
class PlottingConfig:
    dpi: int


@dataclass(frozen=True)
class Config:
    seed: int
    compute: ComputeConfig
    flow: FlowConfig
    structure: StructureConfig
    domain: DomainConfig
    mesh: MeshConfig
    time: TimeConfig
    solver: SolverConfig
    motion: MotionConfig
    protocol: ProtocolConfig
    sampling: SamplingConfig
    cases: CasesConfig
    verification: VerificationConfig
    rom: ROMConfig
    rom_v2: ROMv2Config
    twin: TwinConfig
    twin_v2: TwinV2Config
    targets: TargetsConfig
    plotting: PlottingConfig
    source: str = field(default="", compare=False)


def _build(tp: Any, value: Any, path: str) -> Any:
    """Recursively build a typed value from plain YAML data (strict)."""
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected a mapping, got {type(value).__name__}")
        hints = typing.get_type_hints(tp)
        fields_ = {f.name: f for f in dataclasses.fields(tp) if f.init and f.name != "source"}
        unknown = set(value) - set(fields_)
        if unknown:
            raise KeyError(f"{path}: unknown keys {sorted(unknown)}")
        missing = [
            n
            for n, f in fields_.items()
            if n not in value
            and f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        ]
        if missing:
            raise KeyError(f"{path}: missing keys {missing}")
        return tp(**{n: _build(hints[n], value[n], f"{path}.{n}") for n in fields_ if n in value})
    if origin is list:
        (item_tp,) = typing.get_args(tp)
        if not isinstance(value, list):
            raise TypeError(f"{path}: expected a list")
        return [_build(item_tp, v, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        _, val_tp = typing.get_args(tp)
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected a mapping")
        return {str(k): _build(val_tp, v, f"{path}.{k}") for k, v in value.items()}
    if origin in (typing.Union, types.UnionType):
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{path}: expected an integer, got {value!r}")
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise TypeError(f"{path}: expected true/false, got {value!r}")
        return value
    if tp is str:
        return str(value)
    return value


def validate(cfg: Config) -> None:
    """Raise ValueError if the configuration is physically or logically inconsistent."""
    errors: list[str] = []
    if cfg.mesh.production not in cfg.mesh.levels:
        errors.append("mesh.production must be one of mesh.levels")
    if cfg.time.production not in cfg.time.levels:
        errors.append("time.production must be one of time.levels")
    d = cfg.domain
    if not 0.5 < d.square < min(d.upstream, d.downstream, d.half_height):
        errors.append("domain.square must lie between the cylinder and the outer boundaries")
    s = cfg.sampling
    if not (-d.upstream < s.x0 < s.x1 < d.downstream):
        errors.append("sampling x range must lie inside the domain")
    if (
        s.y1 + cfg.protocol.y_margin >= d.half_height
        or s.y0 - cfg.protocol.y_margin <= -d.half_height
    ):
        errors.append("sampling y range plus margin must lie inside the domain")
    if s.mask_radius < 0.5:
        errors.append("sampling.mask_radius must be at least the cylinder radius 0.5")
    if not cfg.motion.inner_distance < cfg.motion.outer_distance:
        errors.append("motion: need inner_distance < outer_distance")
    c = cfg.cases
    train = set(c.train_ur)
    for name, vals in (("interp_ur", c.interp_ur), ("extrap_ur", c.extrap_ur)):
        if train & set(vals):
            errors.append(f"cases.{name} overlaps the training values")
    held_out = set(c.interp_ur) | set(c.extrap_ur)
    for t in c.truth.values():
        held_out |= {t.ur, t.ur_after}
    if held_out & set(c.train_ur_extra) or train & set(c.train_ur_extra):
        errors.append("cases.train_ur_extra overlaps training, test or truth values")
    lo, hi = min(c.train_ur), max(c.train_ur)
    if not all(lo < u < hi for u in c.interp_ur):
        errors.append("interpolation cases must lie inside the training range")
    if any(lo <= u <= hi for u in c.extrap_ur):
        errors.append("extrapolation cases must lie outside the training range")
    for name, t in c.truth.items():
        if t.kind not in ("constant", "step", "ramp"):
            errors.append(f"truth {name}: unknown kind {t.kind}")
        for u in (t.ur, t.ur_after) if t.kind != "constant" else (t.ur,):
            if u in train:
                errors.append(f"truth {name}: Ur {u} is a training value")
    v = cfg.verification
    if any(m not in cfg.mesh.levels for m in v.mesh_pair) or len(v.mesh_pair) != 2:
        errors.append("verification.mesh_pair must name two mesh levels")
    if any(t not in cfg.time.levels for t in [*v.time_pair, v.check_time_level]):
        errors.append("verification time levels must be time levels")
    for name, dt in cfg.time.levels.items():
        n = cfg.protocol.sample_interval / dt
        if abs(n - round(n)) > 1e-9:
            errors.append(f"time level {name}: dt must divide protocol.sample_interval")
    if cfg.rom.field not in ("vorticity", "velocity"):
        errors.append("rom.field must be vorticity or velocity")
    if cfg.twin.inflation_method not in ("multiplicative", "rtps"):
        errors.append("twin.inflation_method must be multiplicative or rtps")
    if cfg.twin.hidden_update not in ("augmented", "frozen"):
        errors.append("twin.hidden_update must be augmented or frozen")
    if any(i >= len(s.wake_probes) for i in cfg.twin.probes_default):
        errors.append("twin.probes_default indexes past sampling.wake_probes")
    if max(cfg.twin.k_sensors) > len(s.wake_probes):
        errors.append("twin.k_sensors exceeds the number of wake probes")
    t = cfg.targets
    if not 0 < t.twin_cover_lo < cfg.twin.interval < t.twin_cover_hi <= 1:
        errors.append("targets: need 0 < cover_lo < interval < cover_hi <= 1")
    if errors:
        raise ValueError("invalid configuration:\n  " + "\n  ".join(errors))


def load_config(path: str | Path) -> Config:
    """Load, type-check and validate a YAML configuration file."""
    path = Path(path)
    with path.open() as fh:
        raw = yaml.safe_load(fh)
    cfg = _build(Config, raw, "config")
    cfg = dataclasses.replace(cfg, source=str(path))
    validate(cfg)
    return cfg


def to_dict(obj: Any) -> Any:
    """Convert a (nested) config dataclass back to plain Python data."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj) if f.compare}
    if isinstance(obj, list | tuple):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj
