"""CFD campaign: training, interpolation, extrapolation and twin truth runs (cached, resumable)."""

from __future__ import annotations

import logging
from typing import Any

from vdt.config import Config
from vdt.experiments.common import Paths, campaign_specs, make_simulator, write_json
from vdt.runner import run_specs

log = logging.getLogger(__name__)

GROUP_ORDER = ("train", "interp", "extrap", "truth")


def run(cfg: Config, paths: Paths, groups: tuple[str, ...] = GROUP_ORDER) -> dict[str, Any]:
    sim = make_simulator(cfg, paths)
    specs = campaign_specs(cfg)
    # the fixed-cylinder initial conditions first, so that free runs never race to create them
    fixed = sim.fixed_spec(cfg.mesh.production, cfg.time.production)
    run_specs(sim, [fixed], 1, cfg.compute.max_retries, paths.logs)
    todo, seen = [], set()
    for g in groups:
        for s in specs[g]:
            k = sim.cache_key(s)
            if k not in seen:
                seen.add(k)
                todo.append(s)
    out = run_specs(sim, todo, cfg.compute.n_workers, cfg.compute.max_retries, paths.logs)
    rows = []
    for s, r in zip(todo, out.results, strict=True):
        rows.append(
            {
                "label": s.label,
                "ur": s.ur,
                "key": sim.cache_key(s),
                "ok": r is not None,
                "settled": None if r is None else r.settled,
                "t_record": None if r is None else r.t_record,
                "wall_time": None if r is None else r.wall_time,
                "n_steps": None if r is None else r.n_steps,
                "stats": None if r is None else r.stats,
                "extra": None
                if r is None
                else {k: r.extra.get(k) for k in ("n_snapshots", "nan_outside_mask", "max_abs_y")},
            }
        )
    res = {"runs": rows, "failures": out.failures}
    write_json(paths.results / "campaign.json", res)
    if out.failures:
        log.error("campaign: %d runs failed", len(out.failures))
    return res
