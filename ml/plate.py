"""Find the plate in a photo: for one-time camera calibration, and a per-photo crop experiment.

Calibration (used): photograph the canteen's standard empty plate once from the mounted camera.
`camera_zoom` compares how big it looks with how big plates look in the training photos, and the
app then zooms every photo by that fixed factor. One factor per site keeps the real size differences
between a small bowl and a big plate, which the model relies on.

Per-photo crop (experiment, off by default): cropping every photo to its own plate removes camera
distance entirely but also removes plate size; on Nutrition5k it doubled the test error.
Detection works on light-coloured plates and bowls (the common canteen case).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

WORK = 256           # detection runs on a small copy
MIN_AREA = 0.06      # plate must cover 6%..98% of the image
MAX_AREA = 0.98
MARGIN = 0.04        # keep a little border around the plate


def _plate_box(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    import cv2

    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    light = ((s < 60) & (v > 140)).astype(np.uint8)
    # Cut thin bridges to a white background, then fill in the food sitting on the plate.
    k = max(3, round(min(h, w) * 0.07))
    light = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, labels, stats, cent = cv2.connectedComponentsWithStats(light, 8)
    if n <= 1:
        return None
    cx, cy = w / 2, h / 2
    best, best_score = None, -1.0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < MIN_AREA * h * w * 0.4:
            continue
        # Prefer big components near the centre that don't span the whole frame (a wall or tablecloth).
        touches = (x <= 1) + (y <= 1) + (x + bw >= w - 1) + (y + bh >= h - 1)
        dist = np.hypot(cent[i][0] - cx, cent[i][1] - cy) / np.hypot(cx, cy)
        score = area * (1 - dist) ** 2 * (0.25 if touches >= 3 else 1.0)
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None
    mask = (labels == best).astype(np.uint8)
    hull = cv2.convexHull(cv2.findNonZero(mask))
    x, y, bw, bh = cv2.boundingRect(hull)
    if not (MIN_AREA <= (bw * bh) / (w * h) <= MAX_AREA):
        return None
    return x, y, bw, bh


def _square(box, w, h, margin=MARGIN):
    x, y, bw, bh = box
    side = max(bw, bh) * (1 + 2 * margin)
    cx, cy = x + bw / 2, y + bh / 2
    left, top = cx - side / 2, cy - side / 2
    return (round(left), round(top), round(left + side), round(top + side))


def crop_to_plate(image: Image.Image) -> tuple[Image.Image, bool]:
    """Square crop around the plate (padded with edge colour if it runs off the frame)."""
    image = image.convert("RGB")
    w, h = image.size
    scale = WORK / max(w, h)
    small = np.asarray(image.resize((max(1, round(w * scale)), max(1, round(h * scale)))))
    box = _plate_box(small)
    if box is None:
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        return image.crop((left, top, left + side, top + side)), False
    box = tuple(v / scale for v in box)
    # crop() pads out-of-frame areas with black; fill from a blurred copy instead would be nicer,
    # but black matches what the model sees for the dark rig edges in Nutrition5k.
    return image.crop(_square(box, w, h)), True


def prepare(image: Image.Image, crop: str = "none") -> Image.Image:
    """The preprocessing shared by training and inference."""
    image = image.convert("RGB")
    return crop_to_plate(image)[0] if crop == "plate" else image


# Median plate size in Nutrition5k training photos: the plate's longer side as a share of the image's
# shorter side (measured with plate_fraction() on 393 of 400 random training images).
REFERENCE_PLATE_FRACTION = 0.95
# ASSUMED physical size of those plates (not published with the dataset; a typical large cafeteria
# plate). Only used when the site gives its own plate size, to match pixels per cm, not plate fill.
REFERENCE_PLATE_CM = 26.0


def plate_fraction(image: Image.Image) -> float | None:
    """The plate's longer side as a share of the photo's shorter side, or None if no plate is found."""
    image = image.convert("RGB")
    w, h = image.size
    scale = WORK / max(w, h)
    small = np.asarray(image.resize((max(1, round(w * scale)), max(1, round(h * scale)))))
    box = _plate_box(small)
    return None if box is None else max(box[2], box[3]) / min(small.shape[:2])


def camera_zoom(calibration_photos: list[Image.Image], plate_cm: float | None = None) -> float:
    """Zoom that makes this camera's scale match the training photos.

    Without plate_cm, the site's standard plate is assumed to be the size of the training plates,
    and is scaled to fill the frame the way they do. With plate_cm (the site plate's longer side),
    the zoom matches pixels per cm instead, so a larger or smaller plate keeps its true size.
    """
    fractions = [f for f in (plate_fraction(im) for im in calibration_photos) if f]
    if not fractions:
        raise ValueError("no plate found in the calibration photos")
    target = REFERENCE_PLATE_FRACTION * (plate_cm / REFERENCE_PLATE_CM if plate_cm else 1.0)
    return target / float(np.median(fractions))


def zoom(image: Image.Image, factor: float) -> Image.Image:
    """Zoom in (factor > 1: centre crop) or out (factor < 1: pad with the edge colour), same size out."""
    if abs(factor - 1) < 1e-3:
        return image
    w, h = image.size
    if factor > 1:
        cw, ch = round(w / factor), round(h / factor)
        left, top = (w - cw) // 2, (h - ch) // 2
        return image.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BICUBIC)
    a = np.asarray(image)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    canvas = Image.new("RGB", (w, h), tuple(int(v) for v in np.median(edge, axis=0)))
    small = image.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.BICUBIC)
    canvas.paste(small, ((w - small.width) // 2, (h - small.height) // 2))
    return canvas
