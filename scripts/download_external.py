"""Download the two public leftover datasets used by ml/external_eval.py into data/external/ (~180 MB).

Usage:  python scripts/download_external.py

Both are CC BY 4.0; credit them as the README's "Data credit" section does. Nothing from them is
committed to this repo: only the model's readings (ml/results/external_predictions.csv).
  - Food Waste Dataset, AI Service Centre Berlin-Brandenburg / HPI (2025):
    https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset
  - LeFood-Set, Sari, Nakazawa & Wani (2025), PLOS ONE 20(5): e0320426:
    https://data.mendeley.com/datasets/cchsk79jkt/1
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "external"
HF = "https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset/resolve/main/"
HF_FILES = ["README.md", "data/train-00000-of-00001.parquet", "data/test-00000-of-00001-64762f3000d1dde2.parquet"]
LEFOOD_ZIP = "https://data.mendeley.com/public-api/zip/cchsk79jkt/download/1"


def fetch(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"have {dest.relative_to(REPO)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)


def main():
    for name in HF_FILES:
        fetch(HF + name, OUT / "foodwaste_hf" / Path(name).name)
    z = OUT / "lefood" / "lefood.zip"
    fetch(LEFOOD_ZIP, z)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        if any(n.startswith("/") or ".." in Path(n).parts for n in names):
            sys.exit("refusing to unpack: the archive has paths outside its folder")
        zf.extractall(z.parent)
    print(f"done: {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
