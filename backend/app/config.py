"""Settings from environment variables (all optional)."""

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _default_model_dir() -> Path:
    """Locally trained models in data/models win; then the shipped DINOv2-base model in models/base
    (python scripts/fetch_model.py); else the small model committed in models/."""
    local = REPO / "data" / "models"
    if any((local / f).exists() for f in ("mass_finetuned.pt", "mass_head.npz", "mass_head.joblib")):
        return local
    if (REPO / "models" / "base" / "mass_finetuned.pt").exists():
        return REPO / "models" / "base"
    return REPO / "models"


def _flag(name: str, default: str) -> str:
    return os.environ.get(name, default).strip().lower()


@dataclass
class Settings:
    db_path: Path = field(default_factory=lambda: Path(os.environ.get("PLATE_DB", REPO / "data" / "app.db")))
    upload_dir: Path = field(default_factory=lambda: Path(os.environ.get("PLATE_UPLOADS", REPO / "data" / "uploads")))
    model_dir: Path = field(default_factory=lambda: Path(os.environ.get("PLATE_MODEL_DIR", _default_model_dir())))
    # Vision LLM for dish identification and as the comparison baseline.
    # "auto": on when ANTHROPIC_API_KEY is set; "on": always try; "off": never.
    vision_llm: str = field(default_factory=lambda: _flag("PLATE_VISION_LLM", "auto"))
    vision_model: str = field(default_factory=lambda: os.environ.get("PLATE_VISION_MODEL", "claude-opus-5-5"))
    # Share of trays on which the vision model is asked for a comparison when it isn't needed (the dish
    # was picked and our model reads the grams). 1.0 = every tray.
    vision_sample: float = field(default_factory=lambda: float(os.environ.get("PLATE_VISION_SAMPLE", "0.1")))
    # Camera calibration for this site: run scripts/calibrate_camera.py on a photo of the empty
    # standard plate taken from the mounted camera. 1.0 = same framing as the training photos.
    camera_zoom: float = field(default_factory=lambda: float(os.environ.get("PLATE_CAMERA_ZOOM", "1.0")))
    # What the model reads for this site's empty plate (also printed by calibrate_camera.py). Readings
    # close to it are flagged as a possible clean plate. Unset: no flag.
    empty_plate_g: float | None = field(default_factory=lambda: (
        float(os.environ["PLATE_EMPTY_G"]) if os.environ.get("PLATE_EMPTY_G") else None))
    # Site scale correction: every reading is multiplied by this. Measure it from ~20 photos of plates
    # weighed on a kitchen scale (scripts/check_scale.py); 1.0 = no correction.
    grams_factor: float = field(default_factory=lambda: float(os.environ.get("PLATE_GRAMS_FACTOR", "1.0")))
    # The site's own framing check (python -m ml.framing --site photos/), retrained on ~50 photos of normal
    # plates from this stand. Unset: the check trained on Nutrition5k's camera rig.
    framing_head: str | None = field(default_factory=lambda: os.environ.get("PLATE_FRAMING_HEAD") or None)
    # The canteen's average ingredient cost per kg of cooked food (local currency). When set, the
    # dashboard also shows savings in money. Unset: kilograms and CO2e only.
    food_cost_per_kg: float | None = field(default_factory=lambda: (
        float(os.environ["PLATE_FOOD_COST_PER_KG"]) if os.environ.get("PLATE_FOOD_COST_PER_KG") else None))
    # Tray photos are kept this many days (for checking estimates), then deleted; the grams stay.
    # 0 = never store photos. Photo names are random, so they can't be guessed from a tray id.
    photo_days: int = field(default_factory=lambda: int(os.environ.get("PLATE_PHOTO_DAYS", "30")))
    # When set, recording trays (scan, clean plate) needs this key: X-Scan-Token header, saved on the
    # mounted phone once by opening #/capture?key=<key>. Unset: scanning is open (fine on a closed network).
    scan_token: str = field(default_factory=lambda: os.environ.get("PLATE_SCAN_TOKEN", ""))
    # When set, editing the menu and deleting trays need this token (X-Admin-Token header).
    admin_token: str = field(default_factory=lambda: os.environ.get("PLATE_ADMIN_TOKEN", ""))
    cors_origins: list[str] = field(default_factory=lambda: os.environ.get(
        "PLATE_CORS", "http://localhost:5173,http://127.0.0.1:5173").split(","))

    @property
    def vision_llm_enabled(self) -> bool:
        if self.vision_llm == "on":
            return True
        if self.vision_llm == "off":
            return False
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
