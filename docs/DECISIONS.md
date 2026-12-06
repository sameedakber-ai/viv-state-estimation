# Decisions

Every default taken, deviation and cut, in the order they were made. Numbers
live in `configs/default.yaml`.

## Phase 0: setup

- **Compute.** CPU only, 3 threads (`compute.threads`). The machine has 2
  physical cores (4 hardware threads). The default of the plan (physical cores
  minus 1) would be one thread, too little for the 8 h budget. The GPU (Quadro
  M2000M, sm_50) is not supported by current PyTorch wheels and is not used.
- **Pinned versions.** The dependency versions are those of viv-digital-twin's
  `uv.lock` (numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, torch 2.15.0+cpu,
  ...), so that the imported v2 code reproduces its stored numbers bit for bit.
- **Imported v2 code.** `src/vdt` is an unchanged copy of the `vdt` package of
  viv-digital-twin at commit a27551a82d0631b56f063f85e59f0abd6198003e (same
  author, MIT). SHA-256 of every file: `src/vdt/PROVENANCE.md`. It is excluded
  from ruff (not reformatted). The v2 configuration is copied unchanged to
  `configs/v2_default.yaml`.
- **Imported data.** 20 recorded runs of v2: the 12 training values of Ur
  (3.0, 4.2, 4.4, 4.8, 5.1, 5.4, 5.7, 6.0, 6.65, 7.3, 8.65, 10.0), the
  interpolation cases 4.6, 5.55 (= T1), 6.25, 7.8, the extrapolation cases 2.6
  and 11.0, and T1 to T3. The cache summaries are copied unchanged; the arrays
  are copied without the velocity fields (`field_u`, `field_v`, unused). Total
  818 MB, too large to commit: published as a release asset of the private
  repository, with `data/MANIFEST.sha256` (copied files) and
  `data/SOURCE_DIGESTS.json` (SHA-256 of the original v2 files) committed.
  `make data` downloads the asset, or re-imports from a local viv-digital-twin
  checkout (`V2_REPO`).
- **CLAUDE.md** is committed in a neutral form (the plan's Sections 1 and 2
  without personal context). The setup brief itself is not committed.

## Official code and licences

Checked on 2026-12-06 (GitHub API and LICENSE files):

| paper | official code | licence |
|---|---|---|
| Course and Nair, Nature 2023 | github.com/coursekevin/svise | GPL-3.0 |
| Course and Nair, NeurIPS 2023 (amortized reparametrization) | github.com/coursekevin/arlatentsde | GPL-3.0 |
| Ilersich, Course and Nair, arXiv:2601.10690 | github.com/ailersic/rom-visde (based on arlatentsde) | GPL-3.0 |

This repository is MIT. Copying or importing GPL-3.0 code would bind the
distributed work to the GPL, so none of it is used or vendored. The method is
implemented from the papers (`src/vse/sde/`), and validated on the toys of E0
(stochastic Van der Pol, against a bootstrap particle smoother with the true
model) instead of against the reference implementation. A cross-check against
arlatentsde run as a separate, undistributed tool was not done (time budget);
listed as a limitation.

## Verified references

Verified against Crossref, arXiv and publisher or preprint PDFs:

- Course and Nair (2023), Nature 622(7982), 261-267, doi:10.1038/s41586-023-06574-8.
- Course and Nair (2023), NeurIPS 36, 78296-78318, arXiv:2312.10550.
- Ilersich, Course and Nair (2026), arXiv:2601.10690.
- Maday, Patera, Penn and Yano (2015), IJNME 102(5), 933-965, doi:10.1002/nme.4747.
  Contains Algorithm 2, "SGreedy", the stability-maximizing greedy sensor selection.
- Taddei (2017), ESAIM: M2AN 51(5), 1827-1858, doi:10.1051/m2an/2017005.
  Tikhonov-regularized PBDW, eq. (7), algebraic form eq. (19b); xi chosen by
  holdout validation.
- Maday and Taddei (2019), SIAM J. Sci. Comput. 41(4), B669-B693,
  doi:10.1137/18M116544X, arXiv:1712.09594.
- Binev, Cohen, Mula and Nichols (2018), SIAM/ASA JUQ 6(3), 1101-1126,
  doi:10.1137/17M1157635. Worst-case OMP, Section 4.1: the variant used here.
- Binev, Cohen, Dahmen, DeVore, Petrova and Wojtaszczyk (2017), SIAM/ASA JUQ
  5(1), 1-29, doi:10.1137/15M1025384, arXiv:1506.04770. mu(V, W) = 1/beta;
  Theorem 2.8 (arXiv v1 numbering): radius mu (eps^2 - ||u* - P_V u*||^2)^(1/2)
  of the set of states consistent with the data and with dist(u, V_n) <= eps.
- Evensen (2009), Data Assimilation: The Ensemble Kalman Filter, 2nd ed.,
  Springer, doi:10.1007/978-3-642-03711-5.
- Akber, DeGroot and Siddiqui (2023), IJTS 191, 108354,
  doi:10.1016/j.ijthermalsci.2023.108354.

## Phase 1: reproduction, toys, frozen targets

- **Frozen targets.** Section `targets` of `configs/default.yaml` (and the toy
  gates in section `e0`) were frozen in commit
  cce8503c96f134a27bc5ffc70cbf8d4a30496e5f, before any evaluation of a model
  of this repository on a test or truth case. Gates stated relative to v2
  ("v2") compare with the v2 numbers recomputed by E0 with the imported v2
  code, not with numbers typed in by hand.
- **v2 baseline.** v2 stores two phase-amplitude configurations: trained on
  the 8 training values of its plan and on all 12 values. Both are recomputed.
  The v2 baseline of E2 is the 12-value configuration (the one whose T2 lag
  8.69 and T3 Ur error 45 % the targets quote). The E3 field gate compares
  with the better of the two on each scenario (8 values: 30 % and 44 %, the
  numbers quoted by the targets; 12 values: 32 % and 40 %).
- **E1 reference number.** The 55 % of the E1 gate is the stored v1 virtual
  sensing error (POD-LSTM, 8 probes, T1). The v2 phase-amplitude twin with 8
  probes reaches 14 % on the same task (stored, and recomputed in E0); both
  are reported next to the PBDW result. The comparison is across sensing
  modalities: PBDW reads Gaussian-kernel averages of vorticity, the v2 twin
  reads pressure probes on the cylinder plus y.
- **Reproduction gate scope.** The gate is on the 12-value configuration
  (amplitude error at unseen Ur, T2 lag). The other recomputed numbers
  (field error, coverage, T3 Ur error, virtual sensing, the 8-value
  configuration) are reported with their relative difference to the stored
  values, without a gate.
- **E0 execution.** The four E0 jobs (two v2 baselines, two toys) run in
  parallel worker processes, one thread each. Results do not depend on the
  thread count up to floating point summation order.
- **Toy settings.** Van der Pol toy: encoder hidden width 32 and 2500
  iterations (first attempt with 64 and 4000 timed out at 1500 s on the
  shared machine); fixed-lag particle smoother with 20000 particles and lag 40
  (4 time units) as the reference. Changed before the toy gates were
  evaluated.

## Phase 2: E1 (PBDW)

- **Inner product and sensors.** L2 on the masked grid (rectangle rule).
  Sensors are Gaussian kernels of width 0.1 D (one grid spacing), truncated
  at 4 widths, normalized to unit mass; their L2 Riesz representers are the
  kernels themselves. H1 is implemented and tested but not used for results.
- **Field and modality.** PBDW reads the wake vorticity field of the v2
  data. The v1/v2 probes are pressure probes; placement (a) puts vorticity
  kernels at the v1/v2 probe coordinates, so it compares locations, not
  modalities.
- **Background.** Affine: the training mean plus POD modes of every third
  training snapshot of the 12 training runs (training split only). n = 2
  was added to the grid so that m = 2 has a well-posed case (m >= n).
- **eps (a posteriori bound).** The largest background error over the
  held-out validation split of the training runs, per n. With noisy readings
  the bound is an indicator, not a guarantee.
- **Greedy.** Worst-case orthogonal matching pursuit (Binev, Cohen, Mula and
  Nichols 2018, Section 4.1), equivalent in intent to SGreedy (Maday et al.
  2015, Algorithm 2), run once per n on a candidate grid kept 0.2 D inside
  the window.
- **Tuning.** (n, xi) per placement and m by the median validation error on
  the training validation split with noisy readings (training noise seeds).
  For random placements, one representative set is tuned and its (n, xi)
  is used for all 20 sets (cost).
- **Random placements in evaluation.** 20 sets, each with the first 5 of
  the 20 noise seeds on every third snapshot (cost); greedy and probe sets
  use all 20 seeds on every snapshot.
- **Local (parametric) background.** POD (n = 8) of the two training runs
  bracketing each Ur interval; the interval is selected per snapshot by the
  smallest data misfit ||eta*||; greedy sensors of the global n = 8
  background. Reported, not gated.
- **Gate outcome, stated before interpretation.** The E1 field-error gate
  (median over the 4 unseen Ur, m = 8 greedy, <= 0.3667) fails. The gate
  was evaluated once, as frozen; no setting was changed after the test
  evaluation.

## Van der Pol toy: iterations (E0)

The toy failed its gates on the first run, and was iterated as the plan
allows ("run the toy validations until they pass"). Every variant tried, with
(smoothed-state RMSE / particle smoother RMSE, missing-term relative L2,
learned diffusion of the unobserved coordinate; true 0.2). The numbers are
on the toy's test trajectories (the toy has no separate validation split),
so the final choice is selected on them; the toy checks the implementation
and makes no performance claim.

| variant | RMSE ratio | missing term | sigma_2 |
|---|---|---|---|
| first run: correction on both equations, window 40, 2500 iterations | 3.20 | 0.89 | 0.47 |
| same, 8000 iterations (three learning-rate and warm-up settings) | 2.88 to 3.32 | 0.82 to 0.90 | 0.49 to 0.52 |
| correction on dy only, 2500 iterations | 1.31 | 0.30 | 0.59 |
| correction on dy only, 5000 iterations | 1.23 | 0.29 | 0.53 |
| dy only, encoder width 64 | 1.25 | 0.32 | 0.50 |
| dy only, one observation per spline interval | 1.25 | 0.32 | 0.56 |
| dy only, 128 random times for the path KL | 1.33 | 0.31 | 0.59 |
| dy only, window 80 | 1.34 | 0.26 | 0.57 |
| dy only, window 80, 5000 iterations (adopted) | 1.23 | 0.25 | 0.50 |
| dy only, window 80, weight decay 1e-3 | 1.34 | 0.26 | 0.57 |
| dy only, window 80, 24 training trajectories | 1.47 | 0.28 | 0.57 |

- **The bug.** With the correction allowed in both equations, a change of
  latent coordinate y' = y + h(x) is absorbed by a correction -h(x) in the
  dx equation, so the missing term is not identifiable. Restricting the
  correction to the dy equation (the kinematic equation is known) is the
  fix (`HybridDrift(active=...)`, tested in the toy). In the VIV hybrid the
  correction acts on all latent components; there the decoder observes both
  oscillators (y, probes and POD coefficients), which pins the coordinates.
- **What remains.** No variant reaches the 20 % missing-term target. In
  every variant the learned diffusion of the unobserved coordinate is about
  2.5 times the true one. The posterior is a Gaussian Markov process with
  diagonal covariance (as in the amortized reparametrization method); it
  cannot represent the strong correlation of x and y given the data, and the
  mismatch is absorbed by a larger diffusion and a biased correction. A
  correlated (full-covariance) posterior is the likely fix; not attempted
  within the time budget.
- **Decision.** E2 proceeds with the hybrid as specified; the toy gate on
  the missing term is reported as failed, and the VIV correction is
  interpreted with that caution.

## Phase 3 and 4: E2 to E4 design (fixed before their evaluation)

- **Latent coordinates.** z = (w, v, r) in R^6: wake oscillator w and
  structure oscillator v (amplitude factor and phase in Cartesian form) and
  a 2-dimensional residual r. The decoder is the v2 phase-amplitude model
  (Fourier tables interpolated in Ur) with the phase locking released;
  it equals v2 when the oscillators are locked (tested).
- **Ur.** An input of the drift and decoder. In training it is known (the
  run's Ur). In smoothing it is latent and static over a window (amortized
  q(Ur), prior N(v2 prior mean, v2 prior std)). In filtering it is an
  augmented random-walk state, as in v2. Stated, because the two give
  different Ur errors.
- **Training data.** The 12 training runs only: the training split of the
  recording (y, 8 probes, 10 POD coefficients) and the settle phase of the
  same runs (y only, solver output resampled to the snapshot interval). The
  settle phase is the only transient-growth data available; v2 did not use
  it. Validation windows: the validation split of the training runs.
- **Penalty.** lambda in {1e-3, 1e-2, 1e-1}, chosen by the validation ELBO.
- **Sparse-sensor encoder.** A second encoder reads y and probes 2 and 3
  (the v2 default sensors) with v2 noise (training noise seeds) and is
  trained with the model frozen; it is used for smoothing and forecasts
  from sparse sensors.
- **Filter tuning.** The v2 protocol on the stitched training step (Ur 3.0
  then 5.4): grid of the Ur random-walk step and RTPS (v2 grids), 3 seeds,
  v2 selection rule (lowest Ur error among settings with y coverage in
  [0.75, 0.97], the same band as v2's; otherwise the lowest Ur error plus
  distance of the coverage from 0.9).
- **Forecast protocol.** Both models are initialized from the first 40
  snapshots (one window) with the true Ur, then run free: the latent SDE by
  smoothing the window from the sparse sensors and sampling 50 paths; v2 by
  its own warm-up (`pa_rollout`, W = 40). Forecast field errors at 1, 5 and
  10 cycles (v2 horizons).
- **Envelope error.** mean over the first `amp_cycles` cycles (v2 setting) of
  |A_pred(c) - A_true(c)| / mean A_true, with cycle amplitudes of y from the
  v2 cycle detector; for the latent SDE, the median over its 50 sample
  paths. "Latent-state errors" are reported through y and the envelope:
  the CFD has no ground truth for the latent oscillators.
- **E3 design.** 2 x 2: {v2 twin, hybrid latent-SDE twin} x {no PBDW, PBDW
  with m = 8 greedy field sensors (E1 tuning)}. The field sensors are extra
  information that v2 did not have; the 2 x 2 separates their effect from
  the effect of the dynamics model. Field-sensor noise: v2 definition (5 %
  of each sensor's RMS) with seeds offset by 2 000 003 from the v2 reading
  seeds. The E3 gate compares the hybrid + PBDW cell with the better of the
  two stored-configuration v2 twins (8 and 12 training values), as
  recomputed in E0. The 4 unseen-Ur runs are added to T1 to T3, scored like
  T1 without its window (field error, coverage, Ur error after the spin-up).
- **Field band.** For seed 0, every 10th step after the spin-up: PBDW
  applied to 20 members' fields; 5 % and 95 % quantiles of their errors.
- **Timing.** Wall time per step measured inside the parallel workers on
  the shared machine (3 workers, other jobs running): an upper bound on the
  time per step on an idle machine.
- **E4.** Fisher information of (Ur, initial phase, amplitude factor) for
  readings from the v2 phase-amplitude model over a 5-cycle window;
  Cramer-Rao bound on sd(Ur) with the other two unknown. Noise as in v2
  plus the v2 representation error (fit residual) per channel; field
  sensors: 5 % noise plus the E1 eps spread uniformly. Central differences
  with step 0.01.

## Phase 3 to 5: outcomes and reporting

- **One evaluation per frozen configuration.** E2 and E3 were run once on
  T1 to T3 and the unseen-Ur cases with the configuration of commit
  `cce8503`. All E2 gates failed and the E3 T2 gate failed; nothing was
  retuned afterwards.
- **Run order.** E3 started while the fully learned part of E2 (its
  smoothing and filter evaluation) was still running. E3 uses only the
  hybrid model, its sparse-sensor encoder and its tuned filter settings,
  which were final at that point; the learned results do not enter E3.
- **Timing.** E3 timings come from runs that shared the 3 threads with E2.
  The real-time factor is therefore a lower bound on what an idle machine
  gives; the gate (RTF above 1) passes with a wide margin either way.
- **Post hoc analyses** (added after seeing results, labelled in the docs):
  the physical reading of the learned correction (Figure 4c to 4f and the
  "What the hybrid learned" paragraph); the comparison of the Cramer-Rao
  bound with the empirical smoother errors (Figure 6b); the band summaries
  of E4 in the README (maximum bound below, inside and above lock-in); the
  smallest and largest correction size quoted in the README.
- **Number check.** `vse check-docs` compares every decimal number in the
  generated README and RESULTS_SUMMARY with the values in
  `results/summary.json` (up to rounding, also as percent and in milli and
  micro units). The References section is excluded: DOIs and arXiv
  identifiers are not results.
- **Figures.** Only layout changed after the first full render (legend
  placement, log scale in Figure 3a, minor tick labels in Figure 2a, the
  pipeline box of Figure 1 no longer mentions an a posteriori bound, which
  E3 does not compute). No data changed.
