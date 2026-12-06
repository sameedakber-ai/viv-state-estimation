"""Shared context of the experiment drivers: configs, data, threads, result files."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from vdt.rom.data import Series, split_by_time
from vse import io
from vse.config import Cfg, load
from vse.spaces import GridSpace

log = logging.getLogger("vse")
ROOT = Path(__file__).resolve().parents[3]


_FN: Callable[[Any], Any] | None = None
_ITEMS: list[Any] = []


def _init_worker() -> None:
    threadpool_limits(1)
    torch.set_num_threads(1)


def _call(i: int) -> Any:
    assert _FN is not None
    return _FN(_ITEMS[i])


def fork_map(fn: Callable[[Any], Any], items: list[Any], workers: int) -> list[Any]:
    """[fn(x) for x in items] in ``workers`` forked single-thread processes (order kept).

    Fork (not spawn) so that closures and the loaded data are inherited without
    pickling; only the results are sent back. Each call must be independent and
    seeded explicitly, so the result does not depend on ``workers``.
    """
    global _FN, _ITEMS
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    _FN, _ITEMS = fn, list(items)
    try:
        with mp.get_context("fork").Pool(workers, initializer=_init_worker) as pool:
            return pool.map(_call, range(len(_ITEMS)), chunksize=1)
    finally:
        _FN, _ITEMS = None, []


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o: Any) -> Any:
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o).__name__)

    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=default) + "\n")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


@dataclass
class Context:
    cfg_path: Path
    cache: dict = field(default_factory=dict)

    @cached_property
    def cfg(self) -> Cfg:
        return load(self.cfg_path)

    @cached_property
    def v2(self):
        return io.v2_config(ROOT / self.cfg.paths.v2_config)

    @cached_property
    def groups(self) -> io.Groups:
        return io.groups(self.v2)

    @property
    def data(self) -> Path:
        return ROOT / self.cfg.paths.data

    @property
    def results(self) -> Path:
        p = ROOT / self.cfg.paths.results
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def cache_dir(self) -> Path:
        p = ROOT / self.cfg.paths.cache
        p.mkdir(parents=True, exist_ok=True)
        return p

    def setup(self) -> None:
        n = int(self.cfg.compute.threads)
        threadpool_limits(n)
        torch.set_num_threads(n)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")

    def series(self, label: str) -> Series:
        if label not in self.cache:
            self.cache[label] = io.load_series(self.data, label)
        return self.cache[label]

    def train(self) -> list[Series]:
        return sorted((self.series(lab) for lab in self.groups.train), key=lambda s: float(s.ur[0]))

    def train_val(self) -> tuple[list[Series], list[Series]]:
        pairs = [split_by_time(s, self.v2.rom.val_fraction) for s in self.train()]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    @cached_property
    def space(self) -> GridSpace:
        x, y, mask = io.grid(self.data, self.groups.train[0])
        return GridSpace(x=x, y=y, mask=mask)

    @cached_property
    def mask(self) -> np.ndarray:
        return self.space.mask
