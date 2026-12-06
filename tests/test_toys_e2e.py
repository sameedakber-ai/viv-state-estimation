"""End-to-end runs of both toys at reduced size (pipeline check, not the E0 gates).

The effectivity check needs eps from enough training samples; it is gated in E0, not here.
"""

import dataclasses

from toys import pbdw_toy, vdp_sde_toy


def test_pbdw_toy_end_to_end():
    st = pbdw_toy.ToySettings(n_grid=21, sigma=0.04, n_train=60, n_test=10, n_random=3)
    out = pbdw_toy.run(st)
    assert out["gates"]["exact_in_Vn"]
    assert out["gates"]["beta_brute_force"]


def test_vdp_toy_end_to_end():
    st = vdp_sde_toy.VdPSettings()
    st = dataclasses.replace(
        st,
        T=12.0,
        n_train=2,
        n_test=1,
        n_t=40,
        stride=20,
        pf_particles=500,
        pf_lag=10,
        fit=dataclasses.replace(st.fit, iters=30, kl_warmup=10, log_every=100),
    )
    out = vdp_sde_toy.run(st)
    assert set(out["pass"]) == {"rmse_partial", "rmse_learned_x", "missing_term", "coverage"}
    assert out["pf"]["rmse_state"] > 0
