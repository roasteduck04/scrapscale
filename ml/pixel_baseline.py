"""A classic image-processing baseline: how far does counting food pixels get?

Usage:  python -m ml.pixel_baseline

Without learned image features, the obvious estimate of grams is "how much of the picture is food".
This counts, in the central part of the photo (the training rig's frame sits at the edges), the
pixels that are clearly coloured or dark, i.e. not white plate or light background. A few such
numbers (area at three saturation thresholds, their square roots, mean food colour) go into a ridge
regression on log grams, fitted on the training split; the dark-pixel cut-off is chosen on
validation. Scored on the same test split as the DINOv2 models, so the gap shows what the pretrained
network adds. Known blind spot, which is the point: white food (rice, eggs, cauliflower) looks like
the plate. Writes "pixel_baseline" in ml/results/metrics.json.
"""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.train import by_size, metrics

SIZE = 192
CENTRE = 0.75          # keep the central 75% of each side
DARK_CUTOFFS = (80, 110, 140)
METRICS = Path("ml/results/metrics.json")


def features(image: Image.Image, dark: int) -> np.ndarray:
    import cv2

    rgb = np.asarray(image.convert("RGB").resize((SIZE, SIZE)))
    m = int(SIZE * (1 - CENTRE) / 2)
    hsv = cv2.cvtColor(rgb[m:SIZE - m, m:SIZE - m], cv2.COLOR_RGB2HSV).astype(float)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    out = []
    for sat in (40, 70, 100):
        food = (s > sat) | (v < dark)
        out += [food.mean(), np.sqrt(food.mean())]
    food = (s > 70) | (v < dark)
    colour = [h[food].mean() / 180, s[food].mean() / 255, v[food].mean() / 255] if food.any() else [0, 0, 0]
    return np.array(out + colour)


def fit(X, y, mask):
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    return model.fit(X[mask], np.log1p(y[mask]))


def main():
    with open("data/manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    images = [Image.open(r["image"]).convert("RGB").resize((SIZE, SIZE)) for r in rows]
    y = np.array([float(r["mass_g"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    tr, va, te = split == "train", split == "val", split == "test"
    val_mae, feats = {}, {}
    for dark in DARK_CUTOFFS:
        feats[dark] = np.array([features(im, dark) for im in images])
        model = fit(feats[dark], y, tr)
        val_mae[dark] = metrics(y[va], np.expm1(model.predict(feats[dark][va])).clip(min=0))["mae_g"]
    dark = min(val_mae, key=val_mae.get)
    model = fit(feats[dark], y, tr)
    pred = np.expm1(model.predict(feats[dark][te])).clip(min=0)
    corr = float(np.corrcoef(feats[dark][tr][:, 2], np.log1p(y[tr]))[0, 1])
    result = {"what": "share of clearly coloured or dark pixels in the photo's centre, plus mean food colour "
                      "-> ridge on log grams (no learned image features)",
              "dark_cutoff_chosen_on_val": dark, "val_mae_g_by_cutoff": val_mae,
              "train_correlation_food_area_vs_log_grams": corr,
              "test": metrics(y[te], pred), "test_by_size": by_size(y[te], pred)}
    report = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    report["pixel_baseline"] = result
    METRICS.write_text(json.dumps(report, indent=2))
    t = result["test"]
    print(f"pixel-count baseline (dark < {dark}, chosen on val {val_mae}): test MAE {t['mae_g']:.1f} g | "
          f"within 20%: {t['within_20pct']:.0%} | food-area vs log grams r={corr:.2f}")


if __name__ == "__main__":
    main()
