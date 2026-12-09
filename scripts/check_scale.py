"""Weekly scale check for a canteen site: how far off is the model here, and what factor fixes it?

Weigh about 20 returned plates on a kitchen scale (subtract the empty plate's weight; food only),
photograph each with the mounted camera, and list them in a CSV:

    photo,weighed_g
    plates/0001.jpg,84
    plates/0002.jpg,212

Then:

    python scripts/check_scale.py weighed.csv

Photo paths are relative to the CSV. It reads each photo the way the app does (with the site's
PLATE_CAMERA_ZOOM, but without any current PLATE_GRAMS_FACTOR), prints the error per plate and
overall, the error after correction measured leave-one-out (each plate corrected by a factor fitted
on the others), and the PLATE_GRAMS_FACTOR to set. It recommends setting it only when the bias is clear
(the factor's 95% interval excludes 1.0); otherwise leave it at 1.0. The simulation in
ml/scale_check.py shows what 20 plates buy on Nutrition5k.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.scale_check import factor_interval, fit_factor  # noqa: E402

MIN_PLATES = 10


def leave_one_out(w: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Each plate corrected by a factor fitted on the other plates: an honest estimate of the error after
    correction on plates the factor hasn't seen (the in-sample figure flatters it)."""
    return np.array([p[i] * fit_factor(np.delete(w, i), np.delete(p, i)) for i in range(len(w))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    args = ap.parse_args()

    base = Path(args.csv).resolve().parent
    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < MIN_PLATES:
        sys.exit(f"Only {len(rows)} plates; weigh at least {MIN_PLATES} (about 20 is better).")

    from backend.app.config import Settings
    from ml.predict import MassEstimator

    s = Settings()
    est = MassEstimator(s.model_dir, camera_zoom=s.camera_zoom)  # raw reading: no grams factor
    w, p = [], []
    for r in rows:
        im = ImageOps.exif_transpose(Image.open(base / r["photo"]))
        g = est.grams(im)
        w.append(float(r["weighed_g"]))
        p.append(g)
        print(f"{r['photo']}: weighed {w[-1]:.0f} g, model {g:.0f} g ({g - w[-1]:+.0f} g)")
    w, p = np.array(w), np.array(p)

    f = fit_factor(w, p)
    lo, hi = factor_interval(w, p)
    print(f"\n{len(w)} plates | mean abs error {np.abs(p - w).mean():.1f} g | mean bias {(p - w).mean():+.1f} g "
          f"(model: {est.name}, PLATE_CAMERA_ZOOM={s.camera_zoom})")
    q = leave_one_out(w, p)
    print(f"Correction factor {f:.3f} (95% interval {lo:.3f} to {hi:.3f}); with it, on plates it wasn't fitted on "
          f"(leave-one-out): mean abs error {np.abs(q - w).mean():.1f} g, mean bias {(q - w).mean():+.1f} g "
          f"(in-sample, optimistic: {np.abs(p * f - w).mean():.1f} g)")
    if lo > 1.0 or hi < 1.0:
        print(f"The model reads this site consistently {'low' if f > 1 else 'high'}. Set:  PLATE_GRAMS_FACTOR={f:.3f}")
    else:
        print("No clear bias at this site: leave PLATE_GRAMS_FACTOR at 1.0 and check again next week.")
    if s.grams_factor != 1.0:
        print(f"(Currently set: PLATE_GRAMS_FACTOR={s.grams_factor}. This check ignores it, so the new value replaces it.)")


if __name__ == "__main__":
    main()
