"""Checks on the real model code (no fakes): plate cropping and the shipped model in models/."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml.plate import crop_to_plate

REPO = Path(__file__).resolve().parents[2]


def plate_photo(size=(640, 480), plate_frac=0.6, portrait=False) -> Image.Image:
    """A white plate with some 'food' on a dark table, photographed from a given distance."""
    w, h = (size[1], size[0]) if portrait else size
    img = Image.new("RGB", (w, h), (60, 50, 45))
    d = ImageDraw.Draw(img)
    r = plate_frac * min(w, h) / 2
    cx, cy = w / 2, h / 2
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(245, 245, 240))
    d.ellipse([cx - r * 0.4, cy - r * 0.3, cx + r * 0.2, cy + r * 0.3], fill=(200, 120, 40))
    return img


def food_share(img: Image.Image) -> float:
    a = np.asarray(img.convert("RGB")).astype(int)
    return float(((a[..., 0] > 150) & (a[..., 2] < 90)).mean())


@pytest.mark.parametrize("plate_frac,portrait", [(0.4, False), (0.6, False), (0.9, False), (0.6, True)])
def test_plate_crop_makes_food_share_independent_of_camera_distance(plate_frac, portrait):
    crop, found = crop_to_plate(plate_photo(plate_frac=plate_frac, portrait=portrait))
    assert found
    reference, _ = crop_to_plate(plate_photo(plate_frac=0.6))
    assert food_share(crop) == pytest.approx(food_share(reference), rel=0.1)


def test_plate_crop_falls_back_to_centre_square():
    crop, found = crop_to_plate(Image.new("RGB", (400, 300), (30, 30, 30)))
    assert not found and crop.size == (300, 300)


@pytest.mark.slow
def test_shipped_model_loads_and_predicts():
    """Loads models/ exactly as the backend does (downloads DINOv2-small on first run)."""
    from ml.predict import MassEstimator

    model_dir = REPO / "models"
    if not MassEstimator.available(model_dir):
        pytest.skip("no model in models/")
    est = MassEstimator(model_dir)
    grams = est.grams(plate_photo())
    assert np.isfinite(grams) and 0 <= grams < 1500
