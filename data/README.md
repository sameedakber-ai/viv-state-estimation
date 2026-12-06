# Data

`data/viv/` holds the processed viv-digital-twin data used here (CFD
snapshots, sensor series, v2 phase-amplitude tables). It is not committed
(818 MB). `make data` fills it in one of two ways:

- `V2_REPO=path make data` copies the files from a local viv-digital-twin
  checkout;
- `make data` downloads the release asset `viv-data.tar` (tag `data-v1`)
  with the GitHub CLI.

Either way, every file is checked against `MANIFEST.sha256` (40 files).
`SOURCE_DIGESTS.json` records the digests of the source files in
viv-digital-twin; `v2_stored.json` holds the numbers published there, used
by the reproduction gate. The tarball itself has SHA-256
`d7b1b6bccca1f16bbd924b2880ee051d48a769744105cae167fb8bde2270b32a`.
