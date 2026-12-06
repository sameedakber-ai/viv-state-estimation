"""Fetch the imported VIV data into data/viv and check it against data/MANIFEST.sha256.

Order: (1) if V2_REPO is set, re-import from that viv-digital-twin checkout;
(2) otherwise download the release asset with the GitHub CLI. The SHA-256 of
every file must match the committed manifest.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

from vse import io

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "viv"
MANIFEST = REPO / "data" / "MANIFEST.sha256"
TAG = "data-v1"
ASSET = "viv-data.tar"


def main() -> int:
    if DATA.exists() and not io.verify_manifest(DATA, MANIFEST):
        print("data/viv present and matches the manifest")
        return 0
    v2_repo = os.environ.get("V2_REPO")
    if v2_repo:
        v2 = io.v2_config(REPO / "configs" / "v2_default.yaml")
        io.import_runs(Path(v2_repo), DATA, io.groups(v2).all())
    else:
        tmp = REPO / "data" / ASSET
        subprocess.run(
            ["gh", "release", "download", TAG, "-p", ASSET, "-D", str(tmp.parent), "--clobber"],
            check=True,
            cwd=REPO,
        )
        with tarfile.open(tmp) as tf:
            tf.extractall(REPO / "data", filter="data")
        tmp.unlink()
    bad = io.verify_manifest(DATA, MANIFEST)
    if bad:
        print("SHA-256 mismatch:", bad, file=sys.stderr)
        return 1
    print("data/viv imported and verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
