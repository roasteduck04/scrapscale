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
def test_fallback_model_loads_and_predicts():
    """Loads the committed fallback model in models/ exactly as the backend does (downloads the
    DINOv2-small config on first run)."""
    from ml.predict import MassEstimator

    model_dir = REPO / "models"
    # Fail, not skip: a missing model means the repo or image would ship without one.
    assert MassEstimator.available(model_dir), "no model in models/ (is it committed?)"
    est = MassEstimator(model_dir)
    grams = est.grams(plate_photo())
    assert np.isfinite(grams) and 0 <= grams < 1500


# --- camera calibration (scripts/calibrate_camera.py, PLATE_CAMERA_ZOOM) ---------------------------

from ml.plate import REFERENCE_PLATE_CM, REFERENCE_PLATE_FRACTION, camera_zoom, plate_fraction, zoom  # noqa: E402


def test_plate_fraction_measures_how_much_of_the_frame_the_plate_fills():
    assert plate_fraction(plate_photo(plate_frac=0.6)) == pytest.approx(0.6, abs=0.04)
    assert plate_fraction(Image.new("RGB", (400, 300), (30, 30, 30))) is None


def test_camera_zoom_undoes_a_higher_camera():
    # a camera mounted higher sees the plate at 0.5 of the frame; calibration zooms it back
    factor = camera_zoom([plate_photo(plate_frac=0.5)])
    assert factor == pytest.approx(REFERENCE_PLATE_FRACTION / 0.5, rel=0.08)
    assert plate_fraction(zoom(plate_photo(plate_frac=0.5), factor)) == pytest.approx(REFERENCE_PLATE_FRACTION, abs=0.05)


def test_camera_zoom_with_plate_size_keeps_real_size_differences():
    photo = plate_photo(plate_frac=0.6)
    same_size = camera_zoom([photo], plate_cm=REFERENCE_PLATE_CM)
    smaller_plate = camera_zoom([photo], plate_cm=REFERENCE_PLATE_CM / 2)
    assert same_size == pytest.approx(camera_zoom([photo]))
    assert smaller_plate == pytest.approx(same_size / 2)  # a small plate should stay small


def test_zoom_keeps_the_photo_size():
    img = plate_photo()
    for f in (0.6, 1.0, 1.5):
        assert zoom(img, f).size == img.size


@pytest.mark.slow
def test_shipped_half_precision_model_matches_the_scored_one():
    """models/base ships a float16 copy (scripts/fetch_model.py); it must read the same grams as the
    float32 model that was scored."""
    from ml.predict import MassEstimator

    full, half = REPO / "data" / "models", REPO / "models" / "base"
    if not (full / "mass_finetuned.pt").exists() or not (half / "mass_finetuned.pt").exists():
        pytest.skip("needs the float32 model in data/models and the fetched one in models/base")
    a, b = MassEstimator(full), MassEstimator(half)
    for frac in (0.4, 0.6, 0.8):
        ga, gb = a.grams(plate_photo(plate_frac=frac)), b.grams(plate_photo(plate_frac=frac))
        assert abs(ga - gb) <= max(1.0, 0.01 * ga), (ga, gb)


def test_error_table_follows_the_running_model():
    """The base model, the small fallback and the frozen head each get their own validation error table."""
    from backend.app.estimators import model_kind

    assert model_kind("facebook/dinov2-base fine-tuned") == "finetuned"
    assert model_kind("facebook/dinov2-small fine-tuned (calibrated)") == "finetuned_small"
    assert model_kind("facebook/dinov2-small + ridge") == "frozen"
    assert model_kind(None) == "frozen"


def test_installed_model_name_reads_the_checkpoint(tmp_path):
    """/api/stats picks the error table before the model loads: from the checkpoint's backbone, not the folder."""
    import torch

    from backend.app.estimators import installed_model_name, model_kind

    assert installed_model_name(tmp_path) is None
    torch.save({"backbone": "facebook/dinov2-base", "state_dict": {}}, tmp_path / "mass_finetuned.pt")
    assert model_kind(installed_model_name(tmp_path)) == "finetuned"
    small = tmp_path / "small"
    small.mkdir()
    torch.save({"backbone": "facebook/dinov2-small", "state_dict": {}}, small / "mass_finetuned.pt")
    assert model_kind(installed_model_name(small)) == "finetuned_small"


FIXTURE = REPO / "backend" / "tests" / "fixtures" / "nutrition5k_dish_1558030289.png"  # weighed 107 g


@pytest.mark.slow
def test_shipped_model_reads_a_test_photo_as_scored():
    """The shipped model (models/base, from scripts/fetch_model.py) reads a Nutrition5k test photo as the
    float32 model did when its numbers were computed (106.17 g; weighed 107 g). CI fetches the model and
    sets PLATE_REQUIRE_BASE=1, so there a missing model fails instead of skipping."""
    import os

    from ml.predict import MassEstimator

    base = REPO / "models" / "base"
    if not (base / "mass_finetuned.pt").exists():
        if os.environ.get("PLATE_REQUIRE_BASE") == "1":
            pytest.fail("models/base/mass_finetuned.pt is missing (run scripts/fetch_model.py)")
        pytest.skip("shipped model not fetched (python scripts/fetch_model.py)")
    est = MassEstimator(base)
    assert "dinov2-base" in est.name
    grams, framing = est.read(Image.open(FIXTURE))
    assert abs(grams - 106.17) <= 0.5
    # the committed framing check (ml.framing) belongs to this model, and passes a well-framed test photo
    assert framing is not None and framing["ok"]
    # ... and flags the same plate photographed 1.6x closer
    from ml.framing import reframe

    assert est.read(reframe(Image.open(FIXTURE).convert("RGB"), z=1.6))[1]["problem"] == "too_close"
