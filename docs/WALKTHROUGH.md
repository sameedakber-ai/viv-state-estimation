# Walkthrough

A reading order for the code, from the smallest piece to the full twin. Each
step names the file, the function, what to check, and the test that pins it.
Symbols are those of [METHODS.md](METHODS.md).

## 1. The space and the sensors

- `src/vse/spaces.py`, `GridSpace`. The body-frame grid of the v2 data with
  its mask (cylinder and excluded points). The L2 inner product is the
  rectangle rule, (u, v)_X = sum_i w_i u_i v_i with w_i = dx dy. Fields are
  stored as vectors of the unmasked points (`to_vec`, `to_field`).
- `src/vse/pbdw/sensors.py`, `functionals`. Sensor k reads
  l_k(u) = sum_i w_i g_k(x_i) u_i, with g_k a Gaussian of width sigma
  (`pbdw.sensor_sigma`), truncated at 4 sigma and normalized so that
  l_k(1) = 1. Returns the sparse matrix L (m, N).
- `src/vse/pbdw/riesz.py`, `representers`. The Riesz representer q_k solves
  (q_k, v)_X = l_k(v) for all v. In L2 this is q_k = g_k (column k of L^T
  divided by the weights). Test: `tests/test_pbdw.py::test_riesz_*`.

## 2. PBDW

- `src/vse/pbdw/background.py`, `pod`. Affine background ubar + V_n: the mean
  of the training snapshots and the leading X-orthonormal POD modes.
- `src/vse/pbdw/solve.py`, `PBDW.assemble`. The saddle-point system

      [ A + xi m I   B ] [eta]   [y - L ubar]
      [ B^T          0 ] [ z ] = [    0     ]

  with A = (q_k, q_l)_X (m, m) and B = (q_k, zeta_j)_X (m, n). The estimate is
  u* = ubar + sum z_j zeta_j + sum eta_k q_k. `operator` returns the linear map
  y -> u* (used for timing and in E3). Test: exactness for a truth in
  ubar + V_n, and eta orthogonal to V_n.
- `src/vse/pbdw/stability.py`, `beta`. beta(V_n, W_m) = sigma_min(A^(-1/2) B).
  Test: against brute-force maximization on a small case (`toys/pbdw_toy.py`
  and `tests/test_pbdw.py`).
- `src/vse/pbdw/estimators.py`. A priori bound dist(u - ubar, V_n) / beta, and
  the a posteriori bound (eps^2 - ||eta*||^2)^(1/2) / beta (Binev et al.
  2017, Theorem 2.8), where eps bounds the background error, estimated on the
  training validation split. Effectivity = bound / true error.
- `src/vse/pbdw/greedy.py`, `select`. Worst-case orthogonal matching pursuit:
  at each step find the least stable direction of V_n, then add the
  candidate sensor most correlated with what W_m misses of it. Tests:
  deterministic, never picks a sensor twice.
- `src/vse/pbdw/regularized.py`, `select_xi`. The Tikhonov weight xi chosen on
  noisy training validation data only.
- Driver: `src/vse/experiments/e1_pbdw.py` (`Setup`, `tune`, `run`, `gates`).

## 3. The latent SDE and amortized variational inference

- `src/vse/sde/latent.py`, `bspline_basis`, `marginals`, `posterior_drift`.
  The approximate posterior q(z) is a Gaussian Markov process with mean
  m(t) and log standard deviation rho(t) given by cubic B-splines. Its drift
  f_q = m' + (rho' - sigma^2 / (2 s^2)) (z - m), with s = exp(rho), makes the
  SDE dz = f_q dt + sigma dW have exactly these marginals. Test: OU case in
  `tests/test_sde.py`.
- `src/vse/sde/amortized_vi.py`, `Encoder`, `elbo`, `fit`. The encoder (a
  bidirectional GRU over a window of readings) outputs the spline
  coefficients. The ELBO is

      E_q[log p(y | z)] - E_tau E_q[ ||(f_theta - f_q) / sigma||^2 ] T / 2 - KL(z_0)

  with the path term (Girsanov) estimated at random times tau and one
  reparametrized sample, so no SDE solve is needed during training. Test:
  ELBO gradient against finite differences.
- `src/vse/sde/hybrid_drift.py` and `src/vse/sde/viv.py`, `VIVDrift`. Hybrid
  drift = known v2 phase-amplitude dynamics + a correction network whose last
  layer starts at zero, penalized by lambda_g E_q ||g||^2. The correction is
  phase-equivariant: it sees amplitudes, the relative phase and Ur, and
  returns radial and tangential rates (`CorotatingNet.rates`). Tests: hybrid
  equals known when the correction is zero; decoder equals v2 when locked;
  equivariance (`tests/test_viv_latent.py`).
- `src/vse/sde/viv.py`, `VIVDecoder`. z = (wake oscillator, structure
  oscillator, residual) to [y, 8 probes, 10 POD coefficients] through the v2
  Fourier tables, linearly interpolated in Ur.
- Toy: `toys/vdp_sde_toy.py` (stochastic Van der Pol, a drift term removed
  from the known model and learned; reference: bootstrap particle smoother).

## 4. Estimation in time

- `src/vse/sde/smoothing.py`, `smooth`. Overlapping windows through the
  encoder; each time takes the marginal of the window where it is most
  central.
- `src/vse/sde/filtering.py`, `run_filter`. The v2 EnKF with the latent SDE
  as forecast model: Euler-Maruyama sub-steps of the learned SDE; analysis and
  RTPS imported from v2 (`vdt.twin.enkf`); Ur augmented as a random walk;
  readings and seeds identical to v2 (`vdt.twin.sensors.observe`).
- `src/vse/twin/scenarios.py`, `evaluate_scenarios`. The v2 per-seed loop and
  metrics (coverage, re-convergence lag, Ur tracking) for any twin. Test:
  `tests/test_v2_import.py` reproduces a stored v2 number.

## 5. The combined twin

- `src/vse/twin/combined.py`, `correct`. For each time step and member: the
  latent state is decoded to a field (background), then PBDW adds the update
  from the m field sensors. With the background as a dynamic offset ubar_k,
  u*_k = ubar_k + Z z + Q eta, so the update corrects the background inside
  V_n and adds the sensor information outside it.
- Driver: `src/vse/experiments/e3_combined.py`: a 2 x 2 design (v2 or hybrid
  twin, with or without PBDW) on T1 to T3 and the unseen-Ur runs.

## 6. The v2 baseline

- `src/vdt/` is the unchanged v2 code (provenance in `src/vdt/PROVENANCE.md`).
- `src/vse/baselines/v2_enkf.py` composes the v2 functions in the order of
  v2's own driver. `src/vse/experiments/e0_validate.py` recomputes the v2
  numbers and checks them against the stored values.

## 7. Report

- `src/vse/experiments/report.py` builds `results/summary.json`, the
  figures and the generated docs; `vse check-docs` verifies that every
  number in README.md and RESULTS_SUMMARY.md comes from the summary.
