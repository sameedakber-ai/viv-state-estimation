"""Configuration: the YAML file as nested attribute dictionaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Cfg(dict):
    """dict with attribute access (recursively)."""

    def __getattr__(self, k: str) -> Any:
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) else v


def load(path: str | Path) -> Cfg:
    with Path(path).open() as fh:
        return Cfg(yaml.safe_load(fh))
