# CLAUDE.md: rules for this repository

## Purpose
A small, working proof of concept of state estimation for vortex-induced
vibration (VIV), reusing the data of `viv-digital-twin` (OpenFOAM, Re = 100,
m* = 10, two-way coupled). No new CFD by default.
1. PBDW (parametrized-background data-weak) field reconstruction of the wake
   from sparse sensors: inner products, Riesz representers, stability constant
   beta(V_n, W_m), a priori and a posteriori error estimates, greedy sensor
   placement, a Tikhonov-regularized variant for noisy data.
2. Latent-SDE stochastic ROM across Ur trained by amortized stochastic
   variational inference: fully learned, and hybrid (v2 phase-amplitude drift as
   the known part plus a regularized learned correction for the missing
   dynamics: beating, growth after a step).
3. Combined twin (latent SDE in time, PBDW in space), compared with the v2 EnKF
   twin on identical scenarios, sensors, noise seeds and metrics.

Audience: computational scientists in variational inference and in reduced
bases / numerical analysis. They check PBDW correctness, VI correctness (ELBO,
reparametrization, amortization), calibration and fairness. Report
limitations plainly. Neutral technical project: no personal plans, people named
only in citations. Cite papers neutrally; credit any third-party code and
respect its licence.

## Non-negotiables
1. Honesty over success. Never fabricate, smooth or hand-edit results. Targets
   frozen in `configs/default.yaml` before any test or truth evaluation; the
   freezing commit is recorded in `docs/DECISIONS.md`. Post hoc analyses are
   labelled post hoc. Truth data (CFD runs no model saw) are labelled synthetic.
2. Same data, scenarios, sensors, noise seeds and metrics as v2. v2 metric and
   twin code is imported (unchanged copy in `src/vdt`, provenance logged), not
   rewritten.
3. Tuning on training runs only (or training runs stitched into scenarios).
   Test-Ur cases and T1 to T3 are evaluated once per frozen configuration.
4. No untested code ships. Toy validation before each method touches VIV data.
5. Git: the user's own identity. No Co-Authored-By trailers, no "Generated
   with" lines, no AI attribution in commits, PRs or code comments. Small
   conventional commits.
6. The GitHub repo is created private. The user makes it public.
7. Reproducibility: `make all` from a clean clone; seeds fixed; versions
   pinned; imported data listed with SHA-256 in `data/MANIFEST.sha256`.
8. Docs: plain, precise, short. No hype, no em dashes, symbols defined where
   first used.
9. Every number lives in `configs/default.yaml`. Every default taken and every
   deviation is logged in `docs/DECISIONS.md`.

## Engineering rules
- Pure functions where possible; type hints; docstrings with units and shapes.
- `ruff check`, `ruff format --check` and `pytest` clean.
- `src/vdt` is never edited (it is the imported v2 code).
