"""How much does a predicted weight change when the same plate is photographed differently?

Usage:  python -m ml.robustness [--model-dir data/models] [--n 100]

Takes N plates from the test split and re-photographs each one synthetically: camera 1.5x closer,
camera further away (plate at 0.6x size), the phone turned a quarter, JPEG compression as the phone
uploads it, and 20% darker lighting. The same food should get
the same grams, so we report the mean relative change from the original prediction and the test MAE
under each change, for three set-ups:
  - single view:      one prediction, no calibration
  - rotation average: average of the four quarter turns
  - + calibration:    also the one-time site calibration (scripts/calibrate_camera.py): the median
                      plate size seen by that "camera" against the fixed training reference
Results merge into ml/results/metrics.json under "robustness".
"""

import argparse
import csv
import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from ml.plate import camera_zoom
from ml.predict import MassEstimator


def border_colour(img: Image.Image) -> tuple:
    a = np.asarray(img.convert("RGB"))
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return tuple(int(v) for v in np.median(edge, axis=0))


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def closer(img, f=1.5):
    w, h = img.size
    cw, ch = round(w / f), round(h / f)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BICUBIC)


def further(img, f=0.6):
    w, h = img.size
    canvas = Image.new("RGB", (w, h), border_colour(img))
    small = img.resize((round(w * f), round(h * f)), Image.BICUBIC)
    canvas.paste(small, ((w - small.width) // 2, (h - small.height) // 2))
    return canvas


VARIANTS = {
    "camera_1.5x_closer": closer,
    "camera_further_0.6x": further,
    "phone_turned_90": lambda im: im.rotate(90, expand=True),
    # what the capture page uploads: a JPEG (quality 0.88 there; 75 here, a little harsher)
    "jpeg_quality_75": lambda im: jpeg(im, 75),
    # a dimmer canteen than the training rig
    "lighting_20pct_darker": lambda im: ImageEnhance.Brightness(im).enhance(0.8),
}


def evaluate(model_dir: str, rows: list[dict]) -> dict:
    truth = np.array([float(r["mass_g"]) for r in rows])
    images = [Image.open(r["image"]).convert("RGB") for r in rows]
    setups = {
        "single_view": dict(rotations=(0,)),
        "rotation_average": dict(),
        "rotation_average_and_calibration": dict(calibrate=True),
    }
    out = {"n": len(rows), "setups": {}}
    for setup, opts in setups.items():
        calibrate = opts.pop("calibrate", False)
        est = MassEstimator(model_dir, **opts)
        out["model"] = est.name
        base = np.array([est.grams(im) for im in images])
        res = {"original_mae_g": float(np.abs(base - truth).mean()), "variants": {}}
        for name, fn in VARIANTS.items():
            shot = [fn(im) for im in images]
            if calibrate:
                # The site calibrates once, as scripts/calibrate_camera.py does: how big plates look to
                # this camera against the fixed training reference (REFERENCE_PLATE_FRACTION), with no
                # knowledge of the original photos. (Here from the median plate in these photos; a site
                # uses its own empty plate, which can be noisier.)
                est.camera_zoom = camera_zoom(shot)
            pred = np.array([est.grams(im) for im in shot])
            est.camera_zoom = 1.0
            change = np.abs(pred - base) / np.maximum(base, 1)
            res["variants"][name] = {"mean_change_pct": float(change.mean() * 100),
                                     "mae_g": float(np.abs(pred - truth).mean())}
            print(f"{setup:34s} {name:22s} change {change.mean():6.1%}  MAE {np.abs(pred - truth).mean():6.1f} g"
                  f"  (original {res['original_mae_g']:.1f} g)", flush=True)
        out["setups"][setup] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="data/models")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--metrics", default="ml/results/metrics.json")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--key", default="robustness", help="metrics.json key to write (e.g. robustness_frozen)")
    args = ap.parse_args()

    with open(args.manifest, newline="") as f:
        test = [r for r in csv.DictReader(f) if r["split"] == "test"]
    rows = random.Random(0).sample(test, min(args.n, len(test)))
    result = evaluate(args.model_dir, rows)
    if not args.no_save:
        path = Path(args.metrics)
        report = json.loads(path.read_text()) if path.exists() else {}
        report[args.key] = result
        path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
