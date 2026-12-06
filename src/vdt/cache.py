"""Content-addressed cache of run summaries.

The key is a SHA-256 hash of a canonical JSON payload that contains every input
that can change a result: the run specification, the relevant configuration
subset, the backend version and the case-template content. Summaries are small
JSON files ``<root>/<key>.json``; the arrays of a run live next to them in
``<key>.npz``. Adapted from the author's ``synjet-cooling-surrogate`` project.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from vdt.simulators.base import RunResult


def hash_payload(payload: dict[str, Any]) -> str:
    """Stable 16-hex-character SHA-256 digest of a JSON-serialisable mapping."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_default)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def hash_files(paths: list[Path], root: Path) -> str:
    """Digest of the relative names and contents of a list of files (order independent)."""
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


class ResultCache:
    """Directory of ``<key>.json`` run summaries (and ``<key>.npz`` arrays)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def data_path(self, key: str) -> Path:
        return self.root / f"{key}.npz"

    def get(self, key: str) -> RunResult | None:
        p = self.path(key)
        if not p.exists():
            return None
        with p.open() as fh:
            return RunResult.from_json(json.load(fh))

    def put(self, result: RunResult) -> Path:
        if not result.key:
            raise ValueError("result has no cache key")
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.path(result.key)
        tmp = p.with_suffix(".tmp")
        with tmp.open("w") as fh:
            json.dump(result.to_json(), fh, default=_default, indent=1)
        tmp.replace(p)
        return p
