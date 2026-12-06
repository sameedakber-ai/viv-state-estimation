# viv-state-estimation

State estimation for vortex-induced vibration (VIV) of a cylinder: a
reduced-basis field estimator (PBDW) for the wake and a latent stochastic
differential equation, trained by amortized variational inference, that
learns the dynamics a periodic model misses. A proof of concept on 2D
laminar CFD data (Re = 100, mass ratio 10).

This builds on [viv-digital-twin](https://github.com/sameedakber-ai/viv-digital-twin)
(v2 below) and reuses its data, its scenarios and its metric code; no new CFD
was run.

## Motivation

The v2 twin pairs a phase-amplitude reduced model with an ensemble Kalman
filter. Its model is periodic at each reduced velocity Ur, so it cannot
represent beating at the edges of lock-in or the transient after a change of
flow speed. Its predictive uncertainty is miscalibrated (90 % intervals cover
100 % of the T1 readings and
62 % of the T2 readings), and its
wake field from sparse probes is poor. This repository tests two remedies:
learning the missing dynamics as a regularized correction to the known v2
drift (variational inference for latent SDEs), and reconstructing the field
with a stable, error-estimated reduced-basis method (parametrized-background
data-weak, PBDW).

## Headline: the combined twin on the step (T2) and the ramp (T3)

![Figure 5](results/figures/fig5_combined_twin.png)

12 of 21 gates pass. Targets were frozen before any
test or truth evaluation (commit `cce8503`); v2
values are recomputed with the imported v2 code.

| exp | gate | target | this repo | v2 | result |
|---|---|---|---|---|---|
| E0 | v2 repro: PA amplitude error | within 1 % of stored | 0.03117 | 0.03117 | pass |
| E0 | v2 repro: T2 lag | within 1 % of stored | 8.64 | 8.69 | pass |
| E0 | PBDW toy: beta_brute_force | pass |  |  | pass |
| E0 | PBDW toy: exact_in_Vn | pass |  |  | pass |
| E0 | PBDW toy: effectivity_ge_1 | pass |  |  | pass |
| E0 | PBDW toy: greedy_beats_random | pass |  |  | pass |
| E0 | VdP: smoothed RMSE / particle smoother (partially known) | <= 1.5 | 1.233 |  | pass |
| E0 | VdP: smoothed x RMSE / particle smoother (fully learned) | <= 1.5 | 1.088 |  | pass |
| E0 | VdP: missing term relative L2 | <= 0.2 | 0.2504 |  | FAIL |
| E0 | VdP: 90 % coverage of the state | [0.8, 0.97] | 0.8981 |  | pass |
| E1 | greedy beta > median random beta, every m >= 4 (min ratio) | > 1 | 6.116 |  | pass |
| E1 | field error, m = 8 greedy, median of 4 unseen Ur | <= 0.3667 | 0.6893 | 0.5509 | FAIL |
| E2 | T2 re-convergence lag (cycles) | <= v2 | 25.05 | 8.64 | FAIL |
| E2 | T1 y coverage (90 % interval) | [0.75, 0.97] | 0.9999 | 0.9987 | FAIL |
| E2 | T2 y coverage (90 % interval) | [0.75, 0.97] | 0.7002 | 0.6192 | FAIL |
| E2 | envelope error, Ur 4.60 | < v2 | 0.241 | 0.04963 | FAIL |
| E2 | envelope error, Ur 7.80 | < v2 | 0.07786 | 0.06075 | FAIL |
| E2 | T3 Ur tracking error (reported) | < v2 | 0.4553 | 0.4459 | FAIL |
| E3 | T2 field error after spin-up | < best v2 | 0.3187 | 0.3025 | FAIL |
| E3 | T3 field error after spin-up | < best v2 | 0.3942 | 0.4005 | pass |
| E3 | real-time factor (combined twin) | >= 1.0 | 10.67 |  | pass |

Full tables: [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md). Shared
metrics side by side: [Figure 7](results/figures/fig7_comparison.png).

## Findings

**Reproduction and toys (E0).** The v2 numbers recompute from the imported
v2 code and data: the phase-amplitude amplitude error at unseen Ur is
0.03117 (stored
0.03117) and the T2 lag is
8.64 cycles (stored
8.69). The PBDW toy
passes every check (inf-sup constant against brute force, exactness in
ubar + V_n, effectivity at least 1, greedy above random). The latent-SDE toy
passes 3 of 4 gates: the
partially known model smooths the state with RMSE
1.23 times that of a
20000-particle smoother with the true model, but recovers the removed
drift term -x with relative L2 error
0.25 (target 0.20). The
learned diffusion of the unobserved coordinate is
0.50 against a true
0.20: the diagonal Gaussian posterior
cannot represent the strong correlation between position and velocity, and
the model absorbs the mismatch as noise. A first version let the correction
act on the kinematic equation too, which makes the missing term
unidentifiable; restricting it to the incomplete equation fixed
that (see [DECISIONS](docs/DECISIONS.md)).

**PBDW and sensors (E1).** Greedy placement is far more stable than random:
beta(V_n, W_m) is 6 to
40 times (minimum, median over (n, m)) the median
of 20 random placements, for example 0.116 against
3.5e-05 at m = 8, n = 8. Field accuracy is
not: with 8 greedy vorticity sensors the median relative error at
the four unseen Ur is 69 %, against the frozen target of
37 % and the v1 POD-LSTM's
55 % from 8 probes. The lock-in edges are the
worst cases (108 % at Ur 4.6,
81 % at 7.8). Random placements give
101 %, the v1 probe locations 74 %, and 32
greedy sensors 44 %. The error is the same without
noise (69 %): it is set by the background space,
not by noise or stability. Eight global POD modes hold
74 % of the fluctuation energy of the training
snapshots, because the wavelength and frequency of the wake change with Ur:
a transport-dominated family with a slowly decaying Kolmogorov width. The
local background, selected per snapshot by the data misfit, is worse
(120 %): with 8 sensors the misfit does not identify the
right Ur interval. For comparison, the v2 twin reconstructs T1 to
14 % from 8 pressure
probes because its background is the phase-locked periodic model at the
estimated Ur; this is what E3 builds on. The a posteriori bound held on every
evaluated snapshot (median effectivity 6.4,
conservative). One reconstruction with the assembled operator takes
193 microseconds.

**Hybrid latent SDE (E2).** Both latent SDEs fit the training data about
equally well (validation ELBO per observation: hybrid
0.355, fully learned
0.359; the penalty chosen on
validation data is lambda = 0.001). On the v2
scenarios, with the v2 sensors (y and probes 2, 3), noise and seeds, the
hybrid filter does not improve on v2:
the T2 re-convergence lag is 25.1 cycles (v2
8.6);
y coverage of the 90 % interval is 99.99 % on T1 and
70 % on T2 (v2 99.87 % and
62 %; target band 75 % to
97 %);
the T3 Ur tracking error is 46 % (v2
45 %). In forecasts from one window of sparse
readings with the true Ur, the envelope error at the lock-in edges is
0.241 at Ur 4.6 and
0.078 at 7.8, against v2's
0.050 and
0.061.
The fully learned model reaches y coverage in the target band on T2 and T3
(85 % and
75 %) but re-converges even more
slowly (29.6 cycles), and its
forecasts lose the amplitude for many cycles (Figure 4a, b).

*What the hybrid learned (post hoc, interpretation labelled as such).* The
correction is smallest at the centre of lock-in
(1 % of the known drift on the limit cycle at
Ur 5.4) and largest outside it
(14 % at Ur 3.0),
where the periodic v2 model is least adequate (Figure 4f). Its radial part
for the structure amplitude varies like the sine of the relative phase of
structure and wake (Figure 4d), the shape of the power transferred from the
lift to the cylinder; its tangential part is mostly negative and decreases
through zero near zero relative phase (Figure 4e), which pulls the phase
back towards a fixed point, as in a phase-locking (Adler) equation; v2
imposes the locking by construction (phi_y = phi_w). Speculation: these are the two
mechanisms of lock-in, learned from data, but the toy result above shows that
the correction is identified only up to the bias of the diagonal posterior,
so its magnitude should not be read quantitatively. On the T2 step (Figure
5) both twins start on a wrong branch below lock-in (true Ur 4.0); the hybrid
estimate is closer to it, but after the step the hybrid stays on the
small-amplitude branch much longer than v2 before jumping to lock-in, which
is the lag above.


**Combined twin (E3).** PBDW with 8 greedy vorticity sensors
on top of either twin's background field (n = 8) lowers the
field error on the transient scenarios: on T3 from
46 % to 39 %
(hybrid) and from 40 % to
37 % (v2). It does not help at steady state
(T1: 16 % to 18 %
for v2) and it hurts at the lock-in edges, where the global POD space is
poor (Ur 4.6: 102 % to
119 % for v2). The hybrid
background is better than v2's at Ur 6.25
(19 % against
24 %) and 7.8, and worse on T1
to T3 and at 4.6.
Gates: on T2 the combined twin reaches 31.9 %
against the best v2 cell's 30.3 % (fail); on T3
39.4 % against 40.0 %
(pass, by a small margin). The combined twin
runs 10.7 times faster than real time for D = 1 m and
U = 1 m/s (one PBDW correction takes 0.26 ms;
the latent-SDE ensemble step dominates). Timings were measured on a shared
machine with other jobs running, so they are upper bounds.

**Identifiability of Ur (E4).** The Cramer-Rao bound on sd(Ur)/Ur over a
5-cycle window, with the phase and amplitude of the
oscillators as nuisance parameters, separates three regimes (Figure 6).
Inside the lock-in grid points (Ur 4.2 to 7.0) every
sensor set identifies Ur well (at most 1.2 % from y
alone). Below lock-in y alone is nearly blind to Ur (up to
36 %), and above it too (up to 14 %):
the structure barely moves and its frequency follows the wake, not Ur. Two
pressure probes bring the bound below 0.3 %
everywhere below lock-in. The bound is far below the errors the estimators
achieve (Ur error 52 % at Ur
4.6 for the hybrid smoother): the limit is the model
error, not the information in the readings.


## What was done

- **E0.** Data import with SHA-256 manifest; v2 reproduction gate; a PBDW toy
  (advection-diffusion) and a latent-SDE toy (stochastic Van der Pol with one
  drift term removed and learned) against a particle smoother.
- **E1.** PBDW on the wake vorticity: L2 inner product on the masked grid,
  Gaussian-kernel sensors, POD backgrounds n in {2, 4, 8, 16, 32}, a local
  (parametric) background, m in {2, 4, 8, 16, 32}; v1 probe locations,
  random placements and the worst-case OMP greedy; Tikhonov regularization
  tuned on training data.
- **E2.** Latent SDE with interpretable coordinates (wake and structure
  oscillators, residual) and Ur as an input: fully learned, and hybrid (v2
  drift plus a penalized, phase-equivariant correction). Smoothing and an
  EnKF from y and two probes, against the v2 twin.
- **E3.** Combined twin: the latent-SDE filter gives a background field at
  each step; PBDW with 8 field sensors corrects it; members give the bands.
  A 2 x 2 design (v2 or hybrid, with or without PBDW) separates the two
  contributions.
- **E4.** Cramer-Rao bound on Ur against Ur for five sensor sets.

Details: [docs/METHODS.md](docs/METHODS.md); reading order of the code:
[docs/WALKTHROUGH.md](docs/WALKTHROUGH.md); every choice and deviation:
[docs/DECISIONS.md](docs/DECISIONS.md).

## Reproduce

Prerequisites: Linux, [uv](https://docs.astral.sh/uv/) 0.12.3 or later,
Python 3.11, the GitHub CLI (`gh`, to download the data release asset), about
2 GB of disk. CPU only.

```bash
make sync      # pinned environment (uv.lock)
make data      # download the imported data and check SHA-256 (or V2_REPO=path make data)
make all       # E0 to E4 and the report
make test      # unit tests and toy checks (no VIV data needed)
```

`make report` regenerates figures, `results/summary.json`, this README and
`docs/RESULTS_SUMMARY.md`; `make check-docs` verifies that the numbers in both
match the summary. Run times on 3 CPU threads (shared machine): E0
64 min, E1 68 min, E2
62 min, E3 37 min, E4
under a minute.

## Limitations

- The truth is synthetic: CFD runs of the same solver, unseen by any model.
  There is no model-form error on the truth side, and sensor noise is
  synthetic.
- 2D laminar flow at Re = 100; no turbulence, no 3D effects.
- The loose fluid-structure coupling of viv-digital-twin biases the
  amplitude at lock-in by about 10 %; every model here inherits it.
- PBDW uses the L2 inner product and Gaussian kernels of width
  0.1 D (one grid spacing); results depend on
  both choices. The a posteriori bound uses a background error eps estimated
  on training data, so it is a bound only as far as that estimate holds.
- The variational posterior is a Gaussian Markov process with diagonal
  covariance, one sample per step, and an amortized encoder: its
  uncertainty is an approximation and can be overconfident.
- Few training values of Ur at the lock-in edges (4.2, 4.4, 4.8 and 7.3,
  8.65); the edge cases 4.6 and 7.8 are interpolation between them.
- The official latent-SDE code is GPL-3.0 and was not used; the method was
  implemented from the papers and validated on the toy only.

## Next steps

- Real sensor data (wind or water tunnel), with model-form error on the
  truth side.
- Turbulent and 3D wakes, where a global background space needs many more
  modes.
- Adaptive PBDW with an estimate of the model error (eps) updated online.
- Online amortized inference: an encoder that runs as a filter.
- Sensor placement for the identifiability of Ur, not only for field
  stability.

## References

- K. Course and P. B. Nair (2023). State estimation of a physical system with
  unknown governing equations. Nature 622, 261-267.
  doi:10.1038/s41586-023-06574-8.
- K. Course and P. B. Nair (2023). Amortized reparametrization: efficient and
  scalable variational inference for latent SDEs. NeurIPS 36.
  arXiv:2312.10550.
- A. Ilersich, K. Course and P. B. Nair (2026). arXiv:2601.10690.
- Y. Maday, A. T. Patera, J. D. Penn and M. Yano (2015). A parameterized-
  background data-weak approach to variational data assimilation:
  formulation, analysis, and application to acoustics. IJNME 102(5),
  933-965. doi:10.1002/nme.4747.
- T. Taddei (2017). An adaptive parametrized-background data-weak approach
  to variational data assimilation. ESAIM: M2AN 51(5), 1827-1858.
  doi:10.1051/m2an/2017005.
- P. Binev, A. Cohen, O. Mula and J. Nichols (2018). Greedy algorithms for
  optimal measurements selection in state estimation using reduced models.
  SIAM/ASA JUQ 6(3), 1101-1126. doi:10.1137/17M1157635.
- P. Binev, A. Cohen, W. Dahmen, R. DeVore, G. Petrova and P. Wojtaszczyk
  (2017). Data assimilation in reduced modeling. SIAM/ASA JUQ 5(1), 1-29.
  doi:10.1137/15M1025384.
- G. Evensen (2009). Data Assimilation: The Ensemble Kalman Filter, 2nd ed.
  Springer. doi:10.1007/978-3-642-03711-5.
- viv-digital-twin: https://github.com/sameedakber-ai/viv-digital-twin
- S. Akber, C. T. DeGroot and K. Siddiqui (2023). IJTS 191, 108354.
  doi:10.1016/j.ijthermalsci.2023.108354.

## Acknowledgements

The flow data come from [viv-digital-twin](https://github.com/sameedakber-ai/viv-digital-twin),
computed with OpenFOAM. This repository is written in Python and uses
PyTorch (latent SDE, amortized variational inference), NumPy and SciPy
(PBDW, linear algebra, sparse sensor functionals), scikit-learn, pandas,
Matplotlib (figures), Jinja2 (generated docs), PyYAML, Typer (command-line
interface) and threadpoolctl. The environment is managed with uv; code
quality is checked with Ruff and pytest; continuous integration runs on
GitHub Actions.
