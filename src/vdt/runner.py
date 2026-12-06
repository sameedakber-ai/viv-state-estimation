"""Parallel, resumable execution of simulation batches.

Each OpenFOAM run is a chain of external serial processes, so a thread pool is
enough to keep ``n_workers`` solver processes busy; the Python threads only
wait on them. Runs are resumable (the backend keeps its case directory and
state) and cached. A failed run is retried ``max_retries`` times and then
recorded as failed. Adapted from the author's ``synjet-cooling-surrogate`` project.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vdt.simulators.base import RunResult, RunSpec

log = logging.getLogger(__name__)


@dataclass
class BatchOutcome:
    """Results of a batch, in input order (None where a run failed)."""

    results: list[RunResult | None]
    failures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def success_fraction(self) -> float:
        n = len(self.results)
        return 1.0 if n == 0 else sum(r is not None for r in self.results) / n

    def ok(self) -> list[RunResult]:
        return [r for r in self.results if r is not None]


def _run_one(sim: Any, spec: RunSpec, retries: int, log_dir: Path | None) -> RunResult:
    handler: logging.Handler | None = None
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_dir / f"{spec.label}.log")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        tid = threading.get_ident()
        handler.addFilter(lambda rec: rec.thread == tid)
        logging.getLogger("vdt").addHandler(handler)
    try:
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return sim.run(spec)
            except Exception as exc:
                last = exc
                log.warning("run %s attempt %d failed: %s", spec.label, attempt + 1, exc)
        assert last is not None
        raise last
    finally:
        if handler is not None:
            logging.getLogger("vdt").removeHandler(handler)
            handler.close()


def run_specs(
    sim: Any,
    specs: Sequence[RunSpec],
    n_workers: int,
    retries: int,
    log_dir: Path | None = None,
) -> BatchOutcome:
    """Run specs concurrently on ``n_workers``; results are returned in input order.

    Cache hits return immediately. Failures are collected, not raised.
    """
    results: list[RunResult | None] = [None] * len(specs)
    failures: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as pool:
        futs = {pool.submit(_run_one, sim, s, retries, log_dir): i for i, s in enumerate(specs)}
        for done, fut in enumerate(as_completed(futs), start=1):
            i = futs[fut]
            s = specs[i]
            try:
                r = fut.result()
                results[i] = r
                log.info(
                    "[%d/%d] %s done: settled=%s stats=%s wall=%.0fs",
                    done,
                    len(specs),
                    s.label,
                    r.settled,
                    {k: round(v, 4) for k, v in r.stats.items()},
                    r.wall_time,
                )
            except Exception as exc:
                path = getattr(exc, "log_path", None)
                failures.append({"label": s.label, "error": str(exc), "log": str(path)})
                log.error("[%d/%d] %s FAILED: %s", done, len(specs), s.label, exc)
    return BatchOutcome(results=results, failures=failures)
