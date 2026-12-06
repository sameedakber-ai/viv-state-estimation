"""The imported v2 metric code reproduces numbers stored by viv-digital-twin v2.

Fixture: the T2 Ur estimate, y readings and predictive interval of seed 0 of the
v2 phase-amplitude twin (12 training values), copied from v2's
results/v2/e2_v2_12ur_series.npz, with the stored per-seed lag and y coverage
from results/v2/e2_v2_12ur.json.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vdt.config import load_config
from vdt.experiments.common import campaign_specs
from vdt.experiments.e2_twin import coverages, response_period, spinup_mask
from vdt.rom.data import Series
from vdt.twin.metrics import reconvergence_lag
from vdt.twin.sensors import SensorSet

ROOT = Path(__file__).resolve().parents[1]


def test_v2_t2_lag_and_coverage_reproduced():
    z = np.load(ROOT / "tests" / "fixtures" / "v2_t2_seed0.npz")
    cfg = load_config(ROOT / "configs" / "v2_default.yaml")
    spec = {s.label: s for s in campaign_specs(cfg)["truth"]}["T2"]
    ts = z["ts"]
    s = Series(
        "T2",
        ts,
        np.zeros((len(ts), 1, 1)),
        z["y_true"],
        np.zeros(len(ts)),
        np.zeros((len(ts), 1)),
        float(ts[1] - ts[0]),
        float(z["period"]),
    )
    lag = reconvergence_lag(
        ts, z["ur_mean"], spec.schedule[-1][1], ts[0] + spec.schedule[0][0], cfg.twin.reconverge_tol
    )
    assert abs(lag / response_period(s) - float(z["lag_cycles"])) < 1e-9
    o = SimpleNamespace(
        ts=ts,
        obs=z["obs"],
        pred_lo=z["pred_lo"],
        pred_hi=z["pred_hi"],
        ur_true=np.zeros(len(ts)),
        ur_lo=np.zeros(len(ts)),
        ur_hi=np.zeros(len(ts)),
    )
    m = spinup_mask(o, float(z["period"]), cfg.twin.spinup_cycles)
    cov = coverages(o, m, SensorSet(probes=(2, 3), use_y=True))
    assert abs(cov["y"] - float(z["cov_y"])) < 1e-12
