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
