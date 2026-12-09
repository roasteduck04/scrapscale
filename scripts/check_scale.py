"""Weekly scale check for a canteen site: how far off is the model here, and what factor fixes it?

Weigh about 20 returned plates a week on a kitchen scale (subtract the empty plate's weight; food
only), photograph each with the mounted camera, and list them in a CSV per week:

    photo,weighed_g
    plates/0001.jpg,84
    plates/0002.jpg,212

Then pass every week's CSV so far (the check is cumulative):

    python scripts/check_scale.py week1.csv week2.csv week3.csv

Why cumulative: on leftover-sized plates one reading is off by ~17 g at random, so 20 plates pin a
steady bias down only to about +-7 g; about 100 plates (5 weeks) pin it to +-3 g (ml.analysis,
"scale_check_plates"). The factor is fitted on leftover-sized plates (under --max-g, 150 g by
default) because the model's bias depends on size, and leftovers are what the app measures.

Photo paths are relative to their CSV. It reads each photo the way the app does (with the site's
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
TARGET_HALF_WIDTH_G = 3.0  # when the bias is known this well, more weighing adds little


def leave_one_out(w: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Each plate corrected by a factor fitted on the other plates: an honest estimate of the error after
    correction on plates the factor hasn't seen (the in-sample figure flatters it)."""
    return np.array([p[i] * fit_factor(np.delete(w, i), np.delete(p, i)) for i in range(len(w))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="one CSV per week of weighing; pass them all")
    ap.add_argument("--max-g", type=float, default=150, help="fit on plates weighed under this (leftover-sized)")
    args = ap.parse_args()

    rows = []
    for path in args.csv:
        base = Path(path).resolve().parent
        with open(path, newline="") as f:
            rows += [{**r, "photo": str(base / r["photo"])} for r in csv.DictReader(f)]
    if len(rows) < MIN_PLATES:
        sys.exit(f"Only {len(rows)} plates; weigh at least {MIN_PLATES} (about 20 a week is better).")

    from backend.app.config import Settings
    from ml.predict import MassEstimator

    s = Settings()
    est = MassEstimator(s.model_dir, camera_zoom=s.camera_zoom)  # raw reading: no grams factor
    w, p = [], []
    for r in rows:
        im = ImageOps.exif_transpose(Image.open(r["photo"]))
        g = est.grams(im)
        w.append(float(r["weighed_g"]))
        p.append(g)
        print(f"{r['photo']}: weighed {w[-1]:.0f} g, model {g:.0f} g ({g - w[-1]:+.0f} g)")
    w_all, p_all = np.array(w), np.array(p)
    keep = w_all < args.max_g
    if keep.sum() >= MIN_PLATES:
        w, p = w_all[keep], p_all[keep]
        print(f"\nFitting on the {keep.sum()} plates under {args.max_g:.0f} g (leftover-sized); "
              f"{(~keep).sum()} heavier plates are listed above but left out of the fit.")
    else:
        w, p = w_all, p_all
        print(f"\nOnly {keep.sum()} plates under {args.max_g:.0f} g, so fitting on all {len(w)}.")

    f = fit_factor(w, p)
    lo, hi = factor_interval(w, p)
    print(f"\n{len(w)} plates | mean abs error {np.abs(p - w).mean():.1f} g | mean bias {(p - w).mean():+.1f} g "
          f"(model: {est.name}, PLATE_CAMERA_ZOOM={s.camera_zoom})")
    q = leave_one_out(w, p)
    print(f"Correction factor {f:.3f} (95% interval {lo:.3f} to {hi:.3f}); with it, on plates it wasn't fitted on "
          f"(leave-one-out): mean abs error {np.abs(q - w).mean():.1f} g, mean bias {(q - w).mean():+.1f} g "
          f"(in-sample, optimistic: {np.abs(p * f - w).mean():.1f} g)")
    r = p - w
    half = 1.96 * r.std(ddof=1) / np.sqrt(len(r))
    print(f"The bias is known to about +-{half:.1f} g so far.", end=" ")
    if half > TARGET_HALF_WIDTH_G:
        more = int(np.ceil((1.96 * r.std(ddof=1) / TARGET_HALF_WIDTH_G) ** 2)) - len(r)
        print(f"About {more} more weighed plates would pin it to +-{TARGET_HALF_WIDTH_G:.0f} g; keep adding weeks.")
    else:
        print("That is enough: weigh a few plates now and then to catch changes.")
    if lo > 1.0 or hi < 1.0:
        print(f"The model reads this site consistently {'low' if f > 1 else 'high'}. Set:  PLATE_GRAMS_FACTOR={f:.3f}")
    else:
        print("No clear bias at this site: leave PLATE_GRAMS_FACTOR at 1.0 and check again next week.")
    if s.grams_factor != 1.0:
        print(f"(Currently set: PLATE_GRAMS_FACTOR={s.grams_factor}. This check ignores it, so the new value replaces it.)")


if __name__ == "__main__":
    main()
