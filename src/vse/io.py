"""Import of the viv-digital-twin data, with provenance checks.

The runs used here are the recorded OpenFOAM runs of viv-digital-twin v2: the
12 training values of Ur, the interpolation and extrapolation cases and the
three twin truth runs T1 to T3 (synthetic truth: CFD runs no model saw). For
each run the v2 cache summary (``<label>.json``) is copied unchanged and the
arrays are copied without the velocity fields (``field_u``, ``field_v``), which
are not used. Every copied file is listed with its SHA-256 in
``data/MANIFEST.sha256``; :func:`verify_manifest` checks them.

Series are built with the v2 code (``vdt.rom.data.series_from_run``), so the
snapshot grid, periods and probe signals are identical to those of v2.
"""

from __future__ import annotations

import hashlib
import io as _io
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vdt.config import Config as V2Config
from vdt.config import load_config as load_v2_config
from vdt.rom.data import Series, series_from_run
from vdt.simulators.base import RunData, RunResult

FIELD = "vorticity"
KEEP_ARRAYS = (
    "t",
    "y",
    "cl",
    "cd",
    "ur_t",
    "ts",
    "ys",
    "urs",
    "wake_p",
    "surf_p",
    "x",
    "ygrid",
    "mask",
    f"field_{FIELD}",
)


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Deterministic compressed .npz (fixed zip timestamps), so re-imports are byte identical."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k in sorted(arrays):
            buf = _io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(arrays[k]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{k}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, buf.getvalue())


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Groups:
    """Run labels by role (v2 definitions)."""

    train: tuple[str, ...]
    interp: tuple[str, ...]
    extrap: tuple[str, ...]
    truth: tuple[str, ...]

    def all(self) -> tuple[str, ...]:
        seen: list[str] = []
        for g in (self.train, self.interp, self.extrap, self.truth):
            for lab in g:
                if lab not in seen:
                    seen.append(lab)
        return tuple(seen)


def groups(v2: V2Config) -> Groups:
    """Labels of the v2 runs used here.

    Training: the 12 values of v2 (``train_ur`` plus ``train_ur_extra``), sorted by
    Ur. Interpolation: ``interp_ur``, where the case at the T1 reduced velocity is
    the T1 run itself (as in v2). Extrapolation: ``extrap_ur``. Truth: T1 to T3.
    """
    c = v2.cases
    tr = sorted([*c.train_ur, *c.train_ur_extra])
    t1 = c.truth["T1"].ur
    interp = tuple("T1" if math.isclose(u, t1) else f"interp_ur{u:.2f}" for u in c.interp_ur)
    return Groups(
        train=tuple(f"train_ur{u:.2f}" for u in tr),
        interp=interp,
        extrap=tuple(f"extrap_ur{u:.2f}" for u in c.extrap_ur),
        truth=("T1", "T2", "T3"),
    )


def find_v2_runs(v2_repo: Path) -> dict[str, Path]:
    """Map run label -> cache summary JSON in ``<v2_repo>/data/cfd`` (production runs only)."""
    out: dict[str, Path] = {}
    for p in sorted((v2_repo / "data" / "cfd").glob("*.json")):
        d = json.loads(p.read_text())
        spec = d["spec"]
        if d.get("backend") != "openfoam" or not spec.get("record"):
            continue
        if spec.get("mesh") != "medium" or spec.get("time") != "half":
            continue
        lab = spec["label"]
        if lab in out:
            raise ValueError(f"duplicate production run {lab} in {v2_repo}")
        out[lab] = p
    return out


def import_runs(v2_repo: Path, dest: Path, labels: tuple[str, ...]) -> list[str]:
    """Copy the summaries and the used arrays of ``labels`` into ``dest``. Returns manifest lines.

    Files are named ``<label>.json`` and ``<label>.npz``. Existing files are rewritten.
    """
    found = find_v2_runs(v2_repo)
    dest.mkdir(parents=True, exist_ok=True)
    lines = []
    for lab in labels:
        src = found[lab]
        js = dest / f"{lab}.json"
        js.write_bytes(src.read_bytes())
        with np.load(src.with_suffix(".npz")) as z:
            arrays = {k: z[k] for k in KEEP_ARRAYS}
        npz = dest / f"{lab}.npz"
        save_npz(npz, arrays)
        lines += [f"{sha256(js)}  {js.name}", f"{sha256(npz)}  {npz.name}"]
    return lines


def source_digests(v2_repo: Path, labels: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """SHA-256 of the original v2 files of each run (provenance record)."""
    found = find_v2_runs(v2_repo)
    return {
        lab: {
            "key": found[lab].stem,
            "json": sha256(found[lab]),
            "npz": sha256(found[lab].with_suffix(".npz")),
        }
        for lab in labels
    }


def verify_manifest(data_dir: Path, manifest: Path) -> list[str]:
    """Files whose SHA-256 differs from the manifest (empty list: all match)."""
    bad = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        p = data_dir / name
        if not p.exists() or sha256(p) != digest:
            bad.append(name)
    return bad


def load_series(data_dir: Path, label: str) -> Series:
    """One imported run as a v2 :class:`Series` (built with the v2 code)."""
    res = RunResult.from_json(json.loads((data_dir / f"{label}.json").read_text()))
    data = RunData.load(data_dir / f"{label}.npz", (FIELD,))
    return series_from_run(res, data, FIELD)


def load_run_data(data_dir: Path, label: str) -> RunData:
    """Full arrays of one imported run (including the solver-rate y, CL and CD)."""
    return RunData.load(data_dir / f"{label}.npz", (FIELD,))


def load_run_result(data_dir: Path, label: str) -> RunResult:
    return RunResult.from_json(json.loads((data_dir / f"{label}.json").read_text()))


def grid(data_dir: Path, label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Body-frame grid (x (nx,), y (ny,), mask (ny, nx)) of an imported run."""
    with np.load(data_dir / f"{label}.npz") as z:
        return z["x"], z["ygrid"], z["mask"]


def v2_config(path: Path) -> V2Config:
    """The v2 configuration (unchanged copy in ``configs/v2_default.yaml``)."""
    return load_v2_config(path)
