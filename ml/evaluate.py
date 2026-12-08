"""Score a model directory on the test split exactly as the app runs it (photo -> MassEstimator).

Usage:  python -m ml.evaluate data/models [--split test|val] [--manifest data/manifest.csv]

Prints, and returns, test metrics of the four-turn-averaged prediction, so models trained different
ways (frozen features vs fine-tuned) are compared on equal terms.
"""

import argparse
import csv

import numpy as np
from PIL import Image

from ml.predict import MassEstimator
from ml.train import by_predicted_size, by_size, metrics, small_plate_summary


def evaluate_dir(model_dir: str, manifest: str = "data/manifest.csv", split: str = "test") -> dict:
    with open(manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    est = MassEstimator(model_dir)
    y = np.array([float(r["mass_g"]) for r in rows])
    p = np.array([est.grams(Image.open(r["image"])) for r in rows])
    return {"model": est.name, "what": "four-turn average, as the app runs it", **metrics(y, p),
            "by_size": by_size(y, p), "by_predicted_size": by_predicted_size(y, p),
            "small_plates": small_plate_summary(y, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args()
    r = evaluate_dir(args.model_dir, args.manifest, args.split)
    print(f"{r['model']}: {args.split} MAE {r['mae_g']:.1f} g | within 20%: {r['within_20pct']:.0%} | "
          f"<150 g: {r['small_plates']['mae_g']:.1f} g")


if __name__ == "__main__":
    main()
