"""Turn a tray photo into (dish, grams left).

Two estimators, both optional:
  - MassModel: our trained model (ml/), photo -> grams of food on the plate.
  - VisionLLM: Claude vision, photo + menu -> dish name and leftover estimate. Used to identify the
    dish and as the comparison baseline for our model.
If neither can answer, the caller must supply the dish and/or leftover share by hand.
"""

from __future__ import annotations

import base64
import functools
import io
import json
import logging
import math
import os
import random
import threading
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps
from pydantic import BaseModel, Field, ValidationError

from .config import Settings

log = logging.getLogger(__name__)


@dataclass
class MenuItem:
    id: int
    name: str
    stall: str
    portion_g: float
    inedible_g: float = 0.0
    plates_per_day: float | None = None
    watch_since: str | None = None


@dataclass
class Analysis:
    menu_item_id: int
    leftover_g: float
    portion_g: float
    method: str        # model | vision_llm | manual
    dish_method: str   # vision_llm | manual
    llm_leftover_g: float | None = None
    notes: str = ""
    framing: dict | None = None  # ml.framing check of the photo, when the model has one
    raw_g: float | None = None  # the model's reading before the site's scale factor


# Concurrent scans queue for the model instead of each running a 1 GB model pass at once.
MODEL_SLOTS = threading.Semaphore(max(1, int(os.environ.get("PLATE_MODEL_CONCURRENCY", "1"))))


class EstimationError(ValueError):
    """The photo can't be analysed with what's available; the client should ask the user."""


# A small file can declare a huge image (a "decompression bomb"): a 150 KB PNG of 12,500 x 12,500
# pixels decodes to over 600 MB. Refuse anything above this many pixels before decoding it.
MAX_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
WORK_SIZE = 1600  # the model sees 224 px; this keeps detail for the stored photo and calibration


def load_photo(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))  # reads the header only
        if img.width * img.height > MAX_PIXELS:
            raise EstimationError(f"photo is too large ({img.width} x {img.height} pixels); send at most 40 megapixels")
        img.draft("RGB", (WORK_SIZE, WORK_SIZE))  # JPEG: decode at reduced size directly
        img = ImageOps.exif_transpose(img)  # phone photos carry rotation in EXIF
        img = img.convert("RGB")
        img.thumbnail((WORK_SIZE, WORK_SIZE))
        return img
    except EstimationError:
        raise
    except Image.DecompressionBombError as e:  # PIL's own guard, for images far over the limit
        raise EstimationError("photo is too large; send at most 40 megapixels") from e
    except Exception as e:  # noqa: BLE001 - any decode failure is the client's problem
        raise EstimationError(f"could not read the photo: {e}") from e


# ---------------------------------------------------------------- our model

METRICS = Path(__file__).resolve().parents[2] / "ml" / "results" / "metrics.json"


def model_kind(model_name: str | None) -> str:
    """Which error table applies: the shipped fine-tuned network (DINOv2-base), the small fine-tuned
    fallback committed in models/ (used when models/base wasn't fetched), or the frozen-feature head."""
    name = model_name or ""
    if "fine-tuned" not in name:
        return "frozen"
    return "finetuned_small" if "dinov2-small" in name else "finetuned"


@functools.lru_cache(maxsize=4)
def _tables(kind: str) -> dict:
    try:
        tables = json.loads(METRICS.read_text()).get("error_tables", {})
    except (OSError, ValueError):
        return {}
    return tables.get(kind) or tables.get("finetuned" if kind == "finetuned_small" else kind) or {}


@functools.lru_cache(maxsize=4)
def _error_buckets(kind: str) -> list[tuple[float, float, float, float, float | None]]:
    """(low g, high g, mean abs error g, mean bias g, bias standard error g) per bucket of the model's
    *reading*, for the model the app is running, scored the way the app predicts (four-turn average).

    From validation residuals (error_tables, written by `python -m ml.compare --split val`), so the
    test split never shapes what the app shows or advises. Bucketed by reading because that's all the
    app knows about a new plate. Older metrics files fall back to the test tables."""
    try:
        m = json.loads(METRICS.read_text())
    except (OSError, ValueError):
        return []
    tables = m.get("error_tables", {})
    rows = (tables.get(kind) or tables.get("finetuned" if kind == "finetuned_small" else kind) or {}).get("by_predicted_size")
    if not rows:
        head = m.get("frozen_head", m)  # older metrics files kept these keys at the top level
        best = head.get("results", {}).get(head.get("best_on_val", ""), {})
        src = m.get("finetuned", {}) if kind.startswith("finetuned") else best
        scored = src.get("test_rotation_average", {})
        rows = scored.get("by_predicted_size") or scored.get("by_size") or []
    out = []
    for r in rows:
        lo, _, hi = r["grams"].partition("-")
        out.append((float(lo), float(hi) if hi else float("inf"), float(r["mae_g"]), float(r.get("mean_bias_g", 0.0)),
                    r.get("bias_se_g")))
    return out


def _bucket(grams: float, model_name: str | None):
    for b in _error_buckets(model_kind(model_name)):
        if b[0] <= grams < b[1]:
            return b
    return None


def typical_error_g(grams: float, model_name: str | None) -> float | None:
    """The model's mean absolute error on held-out validation plates where it read about this many grams."""
    b = _bucket(grams, model_name)
    return b[2] if b else None


def typical_bias_g(grams: float, model_name: str | None) -> float | None:
    """How far, on average, the model read high (+) or low (-) on validation plates with this reading,
    only when that is clearly more than chance (at least two standard errors); otherwise None. A bias
    estimated from a few dozen plates is mostly noise, and the test split doesn't confirm such notes."""
    b = _bucket(grams, model_name)
    if not b:
        return None
    se = b[4]
    if se is None:  # older metrics files: no standard error, keep the old behaviour
        return b[3]
    return b[3] if abs(b[3]) >= 2 * se else None


def range_g(grams: float, model_name: str | None) -> tuple[float, float] | None:
    """80% range for a reading: split-conformal on validation residuals in log grams (ml.analysis),
    one width for readings under 150 g and one above. On test plates it held 80.5% of the time."""
    fit = _tables(model_kind(model_name)).get("range_80")
    if not fit:
        return None
    q = fit["below_150" if grams < 150 else "from_150"]["q_log"]
    lg = math.log1p(max(0.0, grams))
    return max(0.0, math.expm1(lg - q)), math.expm1(lg + q)


class MassModel:
    _instance = None

    @classmethod
    def get(cls, settings: Settings):
        """Load lazily and once; None if no trained model is present."""
        if cls._instance is None:
            from ml.predict import MassEstimator

            if not MassEstimator.available(settings.model_dir):
                return None
            log.info("loading mass model from %s", settings.model_dir)
            est = MassEstimator(settings.model_dir, camera_zoom=settings.camera_zoom,
                                grams_factor=settings.grams_factor, framing_head=settings.framing_head)
            if settings.framing_head and est.framing is None:
                log.warning("PLATE_FRAMING_HEAD=%s wasn't used: missing, or trained on another model", settings.framing_head)
            est.sha256_prefix = est.fingerprint()
            log.info("mass model: %s, %s (sha256 %s...)", est.name, est.path, est.sha256_prefix)
            cls._instance = est
        return cls._instance


@functools.lru_cache(maxsize=8)
def _checkpoint_name(path: str, mtime: float) -> str | None:
    import torch

    try:  # memory-mapped: reads the backbone name without loading the weights
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:  # noqa: BLE001 - an unreadable file just means "unknown"
        return None
    return f"{ckpt.get('backbone', 'unknown')} fine-tuned"


def installed_model_name(model_dir: Path) -> str | None:
    """The name the model in model_dir will have once loaded (it picks the error table), without loading it."""
    pt = model_dir / "mass_finetuned.pt"
    if pt.exists():
        return _checkpoint_name(str(pt), pt.stat().st_mtime) or "fine-tuned"
    if any((model_dir / f).exists() for f in ("mass_head.npz", "mass_head.joblib")):
        return "frozen"
    return None


# ---------------------------------------------------------------- vision LLM

# Added to a tray's notes when the vision model sees only bones, shells or garnish: the app then offers
# to record the plate as clean, like a reading near the empty plate.
INEDIBLE_NOTE = "(only inedible parts left)"


class TrayReading(BaseModel):
    dish: str = Field(description="Exact menu name of the dish on the plate, or 'unknown'")
    leftover_fraction: float = Field(description="Share of the original serving left on the plate, 0.0 to 1.0")
    inedible_only: bool = Field(description="True if what is left is only bones, shells, skins, sauce or garnish")
    notes: str = Field(description="One short sentence on what was left, e.g. 'most of the rice'")


PROMPT = """You are reading a photo of a canteen tray returned after a meal.

Menu (name: standard serving of food in grams):
{menu}

Identify which menu dish was served, and estimate what share of the original serving is still on \
the plate (0.0 = clean plate, 1.0 = untouched). Judge against the standard serving, not the plate size. \
Use the exact menu name for "dish", or "unknown" if none fits."""


class VisionLLM:
    def __init__(self, settings: Settings):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = settings.vision_model

    @staticmethod
    def _encode(img: Image.Image) -> str:
        img = img.copy()
        img.thumbnail((1024, 1024))  # plenty for a plate, keeps the request small
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.standard_b64encode(buf.getvalue()).decode()

    def read(self, img: Image.Image, menu: list[MenuItem]) -> TrayReading:
        import anthropic

        menu_text = "\n".join(f"- {m.name}: {m.portion_g:.0f} g" for m in menu)
        try:
            response = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=8000,  # room for the model's thinking before the short JSON answer
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": "low"},
                output_format=TrayReading,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": self._encode(img)}},
                        {"type": "text", "text": PROMPT.format(menu=menu_text)},
                    ],
                }],
            )
        except anthropic.AuthenticationError as e:
            raise EstimationError("vision model credentials are missing or invalid") from e
        except anthropic.RateLimitError as e:
            raise EstimationError("vision model is rate limited; try again shortly") from e
        except anthropic.APIConnectionError as e:
            raise EstimationError("could not reach the vision model") from e
        except anthropic.APIStatusError as e:
            raise EstimationError(f"vision model error ({e.status_code})") from e
        except ValidationError as e:  # empty or malformed reply, e.g. after a refusal
            raise EstimationError("vision model gave no usable answer for this photo") from e

        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise EstimationError("vision model gave no usable answer for this photo")
        reading = response.parsed_output
        reading.leftover_fraction = min(1.0, max(0.0, reading.leftover_fraction))
        return reading


# ---------------------------------------------------------------- pipeline

def analyze(
    img: Image.Image,
    menu: list[MenuItem],
    settings: Settings,
    menu_item_id: int | None = None,
    manual_fraction: float | None = None,
    vision: VisionLLM | None = None,
    mass_model=None,
) -> Analysis:
    """Turn one tray photo into a dish and grams left.

    Dish: the one staff picked (menu_item_id), else the vision model's match against the menu.
    Grams: staff's share of the serving (manual_fraction), else our mass model, else the vision model's
    share. The vision model is asked when it is needed (no dish picked, or no other estimate) and, as a
    comparison only, on a sample of trays (settings.vision_sample); a failure of an optional comparison
    never stops the tray being saved. Raises EstimationError when nothing can estimate the tray.
    """
    if not menu:
        raise EstimationError("the menu is empty; add dishes first")
    by_id = {m.id: m for m in menu}
    by_name = {m.name.lower(): m for m in menu}

    reading: TrayReading | None = None
    framing = None
    # Ask the LLM unless the user already gave both the dish and the leftover share. It is *needed*
    # only to identify the dish or when there is no other estimate; otherwise it is just a comparison,
    # and a failure there (rate limit, network, refusal) must not stop the tray being saved.
    # When it is only a comparison, ask on a sample of trays (PLATE_VISION_SAMPLE): a large vision model
    # takes seconds, and a scan at the tray return shouldn't wait for it every time.
    needed = menu_item_id is None or (manual_fraction is None and mass_model is None)
    sampled = random.random() < settings.vision_sample
    if vision is not None and (menu_item_id is None or manual_fraction is None) and (needed or sampled):
        try:
            reading = vision.read(img, menu)
        except EstimationError:
            if needed:
                raise
            log.warning("vision comparison skipped for this tray", exc_info=True)

    # 1. which dish
    if menu_item_id is not None:
        if menu_item_id not in by_id:
            raise EstimationError(f"unknown menu item {menu_item_id}")
        item, dish_method = by_id[menu_item_id], "manual"
    elif reading is not None and reading.dish.lower() in by_name:
        item, dish_method = by_name[reading.dish.lower()], "vision_llm"
    else:
        raise EstimationError("couldn't identify the dish; pick it from the menu")

    llm_g = round(reading.leftover_fraction * item.portion_g, 1) if reading is not None else None
    notes = reading.notes if reading is not None else ""

    # 2. how much is left
    if manual_fraction is not None:
        if not 0.0 <= manual_fraction <= 1.0:
            raise EstimationError("leftover share must be between 0 and 1")
        grams, method = manual_fraction * item.portion_g, "manual"
    elif mass_model is not None:
        factor = getattr(mass_model, "grams_factor", 1.0) or 1.0  # one snapshot, so raw and grams agree
        with MODEL_SLOTS:  # one model run at a time (each already uses every core): bounded memory
            if hasattr(mass_model, "read_raw"):
                raw, framing = mass_model.read_raw(img)
            elif hasattr(mass_model, "read"):
                g, framing = mass_model.read(img)
                raw = g / factor
            else:
                raw, framing = mass_model.grams(img) / factor, None
        grams = raw * factor
        method = "model"
        if reading is not None and reading.inedible_only:
            notes = (notes + " " + INEDIBLE_NOTE).strip()
    elif llm_g is not None:
        grams, method = llm_g, "vision_llm"
    else:
        raise EstimationError("no estimator is available; enter how much was left")

    if method != "model":
        raw = None
    return Analysis(
        raw_g=None if raw is None else round(raw, 1),
        menu_item_id=item.id,
        leftover_g=round(min(grams, item.portion_g * 1.5), 1),  # cap absurd over-estimates
        portion_g=item.portion_g,
        method=method,
        dish_method=dish_method,
        llm_leftover_g=llm_g if method != "vision_llm" else None,
        notes=notes,
        framing=framing,
    )
