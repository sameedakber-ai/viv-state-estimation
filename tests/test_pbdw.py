import numpy as np
import pytest

from toys import pbdw_toy
from vse.pbdw import background, estimators, greedy, riesz, sensors, stability
from vse.pbdw.solve import PBDW
from vse.spaces import GridSpace


def _setup(S, st, U, n, m, seed=0):
    bg = background.pod(S, U, 8)
    cand = sensors.candidate_points(S, margin=2 * st.sigma)
    idx = np.random.default_rng(seed).choice(len(cand), m, replace=False)
    L = sensors.functionals(S, cand[idx], st.sigma)
    Q = riesz.representers(S, L)
    return bg, L, Q


@pytest.mark.parametrize("h1", [0.0, 0.1])
def test_riesz_reproduces_functionals(toy_space, h1):
    st, S0, _U = toy_space
    S = GridSpace(S0.x, S0.y, S0.mask, h1_length=h1)
    cand = sensors.candidate_points(S, margin=2 * st.sigma)
    L = sensors.functionals(S, cand[:5], st.sigma)
    Q = riesz.representers(S, L)
    V = np.random.default_rng(1).standard_normal((S.n, 7))
    # (q_k, v)_X == ell_k(v) for arbitrary v
    np.testing.assert_allclose(S.inner(Q, V), L @ V, rtol=1e-10, atol=1e-10)


def test_sensor_kernel_is_normalized(toy_space):
    st, S, _ = toy_space
    L = sensors.functionals(S, sensors.candidate_points(S, margin=0.1)[:4], st.sigma)
    np.testing.assert_allclose(L @ np.ones(S.n), 1.0)


def test_beta_against_brute_force(toy_space):
    st, S, U = toy_space
    bg, L, Q = _setup(S, st, U, 3, 5)
    Z = bg.basis(3)
    b = stability.beta(riesz.gram_w(L, Q), np.asarray(L @ Z))
    bf = pbdw_toy.brute_force_beta(S, Z, Q, starts=8, seed=0)
    assert abs(b - bf) <= 1e-5 * max(bf, 1e-12)
    assert stability.beta(riesz.gram_w(L, Q), np.asarray(L @ bg.basis(8))) == 0.0  # m < n


def test_pbdw_exact_in_background(toy_space):
    st, S, U = toy_space
    bg, L, Q = _setup(S, st, U, 4, 8)
    est = PBDW.assemble(bg.ubar, bg.basis(4), Q, L)
    u = bg.ubar[:, None] + bg.basis(4) @ np.random.default_rng(2).standard_normal((4, 3))
    err = S.norm(est.estimate(L @ u) - u) / S.norm(u)
    assert err.max() < 1e-9
    # the estimate interpolates the data and eta* is orthogonal to V_n
    y = L @ U[:, :3]
    np.testing.assert_allclose(L @ est.estimate(y), y, rtol=1e-8, atol=1e-10)
    _, a = est.coefficients(y)
    np.testing.assert_allclose(bg.basis(4).T @ (S.gram() @ (Q @ a)), 0.0, atol=1e-8)


def test_a_posteriori_effectivity(toy_space):
    st, S, U = toy_space
    bg, L, Q = _setup(S, st, U, 4, 10)
    est = PBDW.assemble(bg.ubar, bg.basis(4), Q, L)
    b = stability.beta(est.A, est.B)
    y = L @ U
    err = S.norm(est.estimate(y) - U)
    # oracle eps = dist(u, V_n) per snapshot: the bound must hold for each one
    dist = bg.projection_error(S, U, 4)
    for k in range(U.shape[1]):
        d = estimators.a_posteriori(b, float(dist[k]), est.update_norm(y[:, k : k + 1]))
        assert d[0] >= err[k] * (1 - 1e-9)
    assert np.all(estimators.a_priori(b, dist) >= err * (1 - 1e-9))


def test_greedy_no_repeat_and_deterministic(toy_space):
    st, S, U = toy_space
    bg = background.pod(S, U, 4)
    cand = sensors.candidate_points(S, margin=2 * st.sigma)
    i1, b1 = greedy.select(S, bg.basis(4), cand, 10, st.sigma)
    i2, b2 = greedy.select(S, bg.basis(4), cand, 10, st.sigma)
    assert len(set(i1.tolist())) == len(i1)
    np.testing.assert_array_equal(i1, i2)
    np.testing.assert_allclose(b1, b2)
    assert b1[3] > 0  # stable once m = n


def test_regularized_limits(toy_space):
    st, S, U = toy_space
    bg, L, Q = _setup(S, st, U, 4, 10)
    y = L @ U[:, :2]
    e0 = PBDW.assemble(bg.ubar, bg.basis(4), Q, L, xi=0.0).estimate(y)
    e_small = PBDW.assemble(bg.ubar, bg.basis(4), Q, L, xi=1e-12).estimate(y)
    np.testing.assert_allclose(e_small, e0, rtol=1e-5, atol=1e-6)
    # xi -> infinity: the update vanishes and z* is the least-squares background fit
    big = PBDW.assemble(bg.ubar, bg.basis(4), Q, L, xi=1e12)
    c, a = big.coefficients(y)
    B = np.asarray(L @ bg.basis(4))
    c_ls = np.linalg.lstsq(B, y - (L @ bg.ubar)[:, None], rcond=None)[0]
    np.testing.assert_allclose(c, c_ls, rtol=1e-5, atol=1e-6)
    assert np.abs(Q @ a).max() < 1e-6 * np.abs(bg.basis(4) @ c).max()
