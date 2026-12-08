"""Correct the fine-tuned model's bias with a calibration fitted on the validation split only.

Usage:  python -m ml.calibrate [--model-dir data/models] [--ship-dir models]

Why: the dashboard decides on per-dish averages, where a steady over-read doesn't cancel. On validation
the fine-tuned model already read leftover-sized plates about 6 g high. This fits a small correction
of the four-turn-averaged reading, in log grams, on the validation plates:

    none     log1p(g') = log1p(g)
    scale    log1p(g') = log1p(g) + b                 (one factor, like the site scale check)
    loglin   log1p(g') = a * log1p(g) + b             (also lets small and large plates move differently)

and keeps the one with the lowest error on a 30-plate average of leftover-sized validation plates,
measured by 2-fold cross-validation within validation (so the choice isn't scored on the plates it
was fitted on). That criterion is the number a portion decision rests on. The test split is never
used here. The result is saved as mass_finetuned.calibration.json next to the model, which ml.predict
applies; delete it to turn the calibration off. Re-run after installing a new fine-tuned model.
Writes "calibration" in ml/results/metrics.json.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ml.predict import CALIBRATION, FINETUNED, MassEstimator
from ml.train import metrics, small_plate_summary

METRICS = Path("ml/results/metrics.json")


def fit(kind: str, y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    ly, lp = np.log1p(y), np.log1p(p)
    if kind == "none":
        return 1.0, 0.0
    if kind == "scale":
        return 1.0, float(np.median(ly - lp))
    a, b = np.linalg.lstsq(np.vstack([lp, np.ones_like(lp)]).T, ly, rcond=None)[0]
    return float(a), float(b)


def apply(p: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    return np.expm1(ab[0] * np.log1p(p) + ab[1]).clip(min=0)


def cross_validated(kind: str, y: np.ndarray, p: np.ndarray, seed: int = 0) -> dict:
    idx = np.random.default_rng(seed).permutation(len(y))
    halves = idx[: len(y) // 2], idx[len(y) // 2:]
    scores = []
    for tr, te in (halves, halves[::-1]):
        q = apply(p[te], fit(kind, y[tr], p[tr]))
        sp = small_plate_summary(y[te], q)
        scores.append((sp["mean_abs_error_of_30_tray_average_g"], sp["mean_bias_g"], metrics(y[te], q)["mae_g"]))
    s = np.mean(scores, axis=0)
    return {"dish_average_error_g": float(s[0]), "small_plate_bias_g": float(s[1]), "per_plate_mae_g": float(s[2])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="data/models")
    ap.add_argument("--ship-dir", default="models", help="also write the calibration here (committed)")
    ap.add_argument("--manifest", default="data/manifest.csv")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    if not (model_dir / FINETUNED).exists():
        raise SystemExit(f"no {FINETUNED} in {model_dir}")
    with open(args.manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]
    est = MassEstimator(model_dir, calibrated=False)  # fit on the raw readings
    y = np.array([float(r["mass_g"]) for r in rows])
    p = np.array([est.grams(Image.open(r["image"])) for r in rows])

    candidates = {k: cross_validated(k, y, p) for k in ("none", "scale", "loglin")}
    best = min(candidates, key=lambda k: candidates[k]["dish_average_error_g"])
    a, b = fit(best, y, p)
    record = {"kind": best, "a": a, "b": b, "fitted_on": f"validation split, {len(y)} plates",
              "chosen_by": "2-fold cross-validated error of a 30-plate average of plates under 150 g",
              "candidates": candidates}
    for d in {model_dir, Path(args.ship_dir)}:
        if (d / FINETUNED).exists():
            (d / CALIBRATION).write_text(json.dumps(record, indent=2))
    report = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    report["calibration"] = record
    METRICS.write_text(json.dumps(report, indent=2))

    for k, c in candidates.items():
        print(f"{k:7s} validation (cross-validated): dish-average {c['dish_average_error_g']:.1f} g, "
              f"small-plate bias {c['small_plate_bias_g']:+.1f} g, per plate {c['per_plate_mae_g']:.1f} g")
    print(f"chose {best}: log1p(g') = {a:.4f} * log1p(g) + {b:+.4f}; saved {CALIBRATION}")


if __name__ == "__main__":
    main()
