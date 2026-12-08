"""Download the shipped DINOv2-base model (174 MB, too large to commit) into models/base/.

Usage:  python scripts/fetch_model.py

It is attached to the GitHub release `model-dinov2-base-v1` and checked against the SHA-256 below
before it is installed. The backend then prefers models/base/ over the committed DINOv2-small model in
models/ (the fallback when this hasn't been run). The Docker image runs this at build time.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
URL = "https://github.com/roasteduck04/platewise/releases/download/model-dinov2-base-v1/platewise-dinov2-base-fp16.pt"
SHA256 = "30b02efbc2a011cb94cb64b0d95cc1b78267d515ef550391545f892d0ba6346e"
DEST = REPO / "models" / "base" / "mass_finetuned.pt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    if DEST.exists() and sha256(DEST) == SHA256:
        print(f"{DEST.relative_to(REPO)} is already in place")
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    part = DEST.with_suffix(".part")
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=60) as r, open(part, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    got = sha256(part)
    if got != SHA256:
        part.unlink()
        print(f"checksum mismatch ({got}); not installed", file=sys.stderr)
        return 1
    part.replace(DEST)
    print(f"installed {DEST.relative_to(REPO)} ({DEST.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
