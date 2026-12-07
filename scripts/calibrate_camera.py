"""One-time camera calibration for a canteen site.

Mount the camera (phone/tablet on a stand above the tray return), put the canteen's standard plate
there empty, take 1-3 photos, then:

    python scripts/calibrate_camera.py [--plate-cm 24] plate1.jpg [plate2.jpg ...]

It prints the PLATE_CAMERA_ZOOM to set for the backend, so the camera's scale matches the training
photos, and PLATE_EMPTY_G: what the model reads for this empty plate. The model learned from plates
with food on them, so an empty plate still reads as some grams; the app flags readings close to this
one as a possible clean plate (use --no-model to skip this step). Give --plate-cm (the plate's diameter, or longer side if square) when you can measure it:
otherwise the plate is assumed to be the size of the training plates (about 26 cm, an assumption).
Re-run if the camera is moved.
"""

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.plate import REFERENCE_PLATE_CM, REFERENCE_PLATE_FRACTION, camera_zoom, plate_fraction  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--plate-cm", type=float, help="the plate's diameter (or longer side) in cm")
    ap.add_argument("--no-model", action="store_true", help="skip the empty-plate reading (no model load)")
    args = ap.parse_args()
    photos = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in args.photos]
    for path, im in zip(args.photos, photos):
        f = plate_fraction(im)
        print(f"{path}: plate spans {f:.0%} of the frame" if f else f"{path}: no plate found")
    if any(f and f >= 0.99 for f in map(plate_fraction, photos)):
        print("Warning: the plate touches the edge of the frame, so part of it is cut off. Raise the camera "
              "until the whole plate fits with a small border, then calibrate again.")
    factor = camera_zoom(photos, args.plate_cm)
    print(f"\nTraining photos: plate spans {REFERENCE_PLATE_FRACTION:.0%} of the frame.")
    if not args.plate_cm:
        print(f"No --plate-cm given: assuming your plate is about {REFERENCE_PLATE_CM:.0f} cm, like the training "
              "plates (an assumption). Measure it and pass --plate-cm for a better match.")
    if not 0.5 <= factor <= 2.0:
        print("Warning: the camera is far from the training framing; move it so the plate fills most of "
              "the frame, then calibrate again.")
    print(f"Set:  PLATE_CAMERA_ZOOM={factor:.3f}")
    if not args.no_model:
        from backend.app.config import Settings
        from ml.predict import MassEstimator

        model_dir = Settings().model_dir
        if not MassEstimator.available(model_dir):
            print(f"(No model in {model_dir}: skipping the empty-plate reading.)")
            return
        est = MassEstimator(model_dir, camera_zoom=factor)
        readings = sorted(est.grams(im) for im in photos)
        empty = readings[len(readings) // 2]
        print(f"The model reads this empty plate as {empty:.0f} g (it was trained on plates with food).")
        print(f"Set:  PLATE_EMPTY_G={empty:.0f}")


if __name__ == "__main__":
    main()
