"""Download the shipped DINOv2-base model (174 MB, too large to commit) into models/base/.

Usage:  python scripts/fetch_model.py

It is attached to the GitHub release `model-dinov2-base-v1` and checked against the SHA-256 below
before it is installed. The backend then prefers models/base/ over the committed DINOv2-small model in
models/ (the fallback when this hasn't been run). The Docker image and CI run this too. A failed
download is retried three times (alternating between the two copies) and never leaves a partial file behind.
"""

from __future__ import annotations

import hashlib
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# the same file (same SHA-256) on the project's release, then on the release of its earlier public repo
URLS = [
    "https://github.com/roasteduck04/scrapscale/releases/download/model-dinov2-base-v1/scrapscale-dinov2-base-fp16.pt",
    "https://github.com/roasteduck04/platewise/releases/download/model-dinov2-base-v1/platewise-dinov2-base-fp16.pt",
]
SHA256 = "30b02efbc2a011cb94cb64b0d95cc1b78267d515ef550391545f892d0ba6346e"
DEST = REPO / "models" / "base" / "mass_finetuned.pt"
TRIES = 3


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, part: Path):
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        total, done, shown = int(r.headers.get("Content-Length") or 0), 0, -1
        while block := r.read(1 << 20):
            f.write(block)
            done += len(block)
            pct = int(100 * done / total) if total else -1
            if total and pct // 10 != shown:
                shown = pct // 10
                print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)


def main() -> int:
    if DEST.exists() and sha256(DEST) == SHA256:
        print(f"{DEST.relative_to(REPO)} is already in place")
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    part = DEST.with_suffix(".part")
    for attempt in range(1, TRIES + 1):
        url = URLS[(attempt - 1) % len(URLS)]
        print(f"downloading {url} (try {attempt} of {TRIES})", flush=True)
        try:
            download(url, part)
            got = sha256(part)
            if got == SHA256:
                part.replace(DEST)
                print(f"installed {DEST.relative_to(REPO)} ({DEST.stat().st_size / 1e6:.0f} MB)")
                return 0
            print(f"checksum mismatch ({got})", file=sys.stderr)
        except OSError as e:  # network errors (URLError is an OSError) and disk errors
            print(f"download failed: {e}", file=sys.stderr)
        finally:
            part.unlink(missing_ok=True)
        if attempt < TRIES:
            time.sleep(5 * attempt)
    print("model not installed; the app will use the smaller committed model in models/", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
