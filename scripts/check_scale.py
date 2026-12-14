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

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.scale_check import MIN_PLATES, site_report  # noqa: E402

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
    rep = site_report(w, p, max_g=args.max_g)
    if rep["fitted_on"] == "leftover_sized" and rep["plates_fitted"] < rep["plates"]:
        print(f"\nFitting on the {rep['plates_fitted']} plates the model read under {args.max_g:.0f} g (leftover-sized); "
              f"{rep['plates'] - rep['plates_fitted']} heavier readings are listed above but left out of the fit.")
    elif rep["fitted_on"] == "all":
        print(f"\nFewer than {MIN_PLATES} plates read under {args.max_g:.0f} g, so fitting on all {rep['plates']}.")
    print(f"\n{rep['plates_fitted']} plates | mean abs error {rep['mae_g']:.1f} g | mean bias {rep['bias_g']:+.1f} g "
          f"(model: {est.name}, PLATE_CAMERA_ZOOM={s.camera_zoom})")
    lo, hi = rep["interval"]
    print(f"Correction factor {rep['factor']:.3f} (95% interval {lo:.3f} to {hi:.3f}); with it, on plates it wasn't "
          f"fitted on (leave-one-out): mean abs error {rep['mae_g_after']:.1f} g, mean bias {rep['bias_g_after']:+.1f} g "
          f"(in-sample, optimistic: {rep['mae_g_after_in_sample']:.1f} g)")
    print(f"The bias is known to about +-{rep['bias_known_to_g']:.1f} g so far.", end=" ")
    if rep["more_plates_for_target"]:
        print(f"About {rep['more_plates_for_target']} more weighed plates would pin it to +-{rep['target_g']:.0f} g; "
              "keep adding weeks.")
    else:
        print("That is enough: weigh a few plates now and then to catch changes.")
    if rep["clear_bias"]:
        print(f"The model reads this site consistently {'low' if rep['factor'] > 1 else 'high'}. "
              f"Set:  PLATE_GRAMS_FACTOR={rep['factor']:.3f}  (or press Apply on the app's Setup page)")
    else:
        print("No clear bias at this site: leave PLATE_GRAMS_FACTOR at 1.0 and check again next week.")
    if s.grams_factor != 1.0:
        print(f"(Currently set: PLATE_GRAMS_FACTOR={s.grams_factor}. This check ignores it, so the new value replaces it.)")


if __name__ == "__main__":
    main()
