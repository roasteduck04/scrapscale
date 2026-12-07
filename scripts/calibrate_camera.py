"""One-time camera calibration for a canteen site.

Mount the camera (phone/tablet on a stand above the tray return), put the canteen's standard plate
there empty, take 1-3 photos, then:

    python scripts/calibrate_camera.py plate1.jpg [plate2.jpg ...]

It prints the PLATE_CAMERA_ZOOM to set for the backend, so plates look the size they did in the
training photos. Re-run if the camera is moved.
"""

import sys
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.plate import REFERENCE_PLATE_FRACTION, camera_zoom, plate_fraction  # noqa: E402


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    photos = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in sys.argv[1:]]
    for path, im in zip(sys.argv[1:], photos):
        f = plate_fraction(im)
        print(f"{path}: plate spans {f:.0%} of the frame" if f else f"{path}: no plate found")
    if any(f and f >= 0.99 for f in map(plate_fraction, photos)):
        print("Warning: the plate touches the edge of the frame, so part of it is cut off. Raise the camera "
              "until the whole plate fits with a small border, then calibrate again.")
    factor = camera_zoom(photos)
    print(f"\nTraining photos: plate spans {REFERENCE_PLATE_FRACTION:.0%} of the frame.")
    if not 0.5 <= factor <= 2.0:
        print("Warning: the camera is far from the training framing; move it so the plate fills most of "
              "the frame, then calibrate again.")
    print(f"Set:  PLATE_CAMERA_ZOOM={factor:.3f}")


if __name__ == "__main__":
    main()
