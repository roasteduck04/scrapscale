"""HTTP API for the plate-waste tracker.

Run from the repo root:  uvicorn backend.app.main:app --reload
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import logging
import math
import os
import re
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from . import db, estimators, stats
from .config import REPO, Settings

log = logging.getLogger(__name__)


def _repo_relative(path) -> str | None:
    """A model file's path as /api/health shows it: relative to the repo when inside it."""
    if path is None:
        return None
    try:
        return Path(path).resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return str(path)


MAX_PHOTO_BYTES = 12 * 1024 * 1024
# A model reading up to this multiple of the site's empty-plate reading may be a clean plate.
CLEAN_MARGIN = 1.25
# How long after a scan staff can still mark it clean without the admin token.
CLEAN_WINDOW_MIN = 15
# How long after a scan staff can add the scale's weight without the admin token (the tray log can any time).
WEIGH_WINDOW_MIN = 60
# The framing check retrained in the app from the stand's own saved photos: how many it needs.
FRAMING_MIN_PHOTOS, FRAMING_GOOD_PHOTOS, FRAMING_MAX_PHOTOS = 20, 50, 120
# Above this share of scans saved despite a framing warning, the Setup page suggests retraining.
FRAMING_RETRAIN_SHARE = 0.15
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
MAX_DISH_NAME = 72  # so "<name> (small)" still fits in the 80 characters a name may have


class MenuIn(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)  # NaN/Infinity: a clean 422, not a 500

    name: Name
    stall: Annotated[str, StringConstraints(strip_whitespace=True, max_length=80)] = ""
    portion_g: float = Field(gt=0, le=3000)
    inedible_g: float = Field(default=0, ge=0, le=1000)
    # set when this dish is a small serving of an existing one: the dashboard then tracks whether
    # adding it cut waste, like a portion change
    small_of: int | None = None


class Weighed(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    # grams of food on the plate from the kitchen scale (the empty plate's weight subtracted); null clears it
    weighed_g: float | None = Field(ge=0, le=5000)
    # the empty plate's weight used for it: remembered for the dish, for the next weighing on any phone
    plate_g: float | None = Field(default=None, ge=0, le=3000)


class FoodCost(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    food_cost_per_kg: float | None = Field(default=None, gt=0, le=500)


class ScaleApply(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    reset: bool = False  # True: remove the in-app correction (back to PLATE_GRAMS_FACTOR, normally 1.0)
    factor: float | None = None  # the factor the user saw and confirmed


class MenuPatch(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    portion_g: float | None = Field(default=None, gt=0, le=3000)
    inedible_g: float | None = Field(default=None, ge=0, le=1000)
    # plates of this dish sold a day, for savings across every plate sold; 0 clears it
    plates_per_day: float | None = Field(default=None, ge=0, le=20000)
    # True: picked for a pilot change, so scan ~20 a day of it before and after; False: stop
    watch: bool | None = None
    # True: fixing a wrong number, not changing what the kitchen serves, so nothing is logged
    correction: bool = False


def create_app(settings: Settings | None = None, vision=None, mass_model=None) -> FastAPI:
    """vision / mass_model can be injected (tests); otherwise they are built from settings."""
    settings = settings or Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    conn = db.connect(settings.db_path)

    def site_setting(key: str) -> str | None:
        row = conn.execute("SELECT value FROM site_settings WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def save_site_setting(key: str, value: str):
        conn.execute("INSERT INTO site_settings (key, value) VALUES (?, ?) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))

    def delete_site_setting(key: str):
        conn.execute("DELETE FROM site_settings WHERE key = ?", (key,))

    # Set-up done in the app (Setup page) wins over the environment. The scale factor is kept per model
    # (a new model has a new bias), so it is applied once the model is loaded (sync_site_setup).
    env_grams_factor = settings.grams_factor
    if (v := site_setting("framing_head")) and Path(v).exists():
        settings.framing_head = v

    state = {"vision": vision, "mass_model": mass_model, "built": vision is not None or mass_model is not None}
    build_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app):
        # Load the model in the background when the server starts, so the first scan doesn't wait
        # ~15 s and /api/health answers at once ("loading") for a platform's health check.
        if not state["built"]:
            threading.Thread(target=get_estimators, daemon=True).start()
        yield

    app = FastAPI(title="ScrapScale", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, exc: RequestValidationError):
        # FastAPI's default echoes the rejected input, which fails to serialise for NaN/Infinity (a 500).
        return JSONResponse({"detail": [{"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
                                        for e in exc.errors()]}, status_code=422)

    @app.middleware("http")
    async def limit_upload_size(request, call_next):
        # Refuse oversized uploads before they are spooled to disk (the 12 MB check below runs after).
        if request.method == "POST" and request.url.path == "/api/trays":
            length = request.headers.get("content-length")
            if length is None:
                return JSONResponse({"detail": "uploads need a Content-Length"}, status_code=411)
            if not length.isdigit() or int(length) > MAX_PHOTO_BYTES + 1_000_000:
                return JSONResponse({"detail": "photo is larger than 12 MB"}, status_code=413)
        return await call_next(request)

    # One SQLite connection is shared by the thread-pool endpoints; serialise writes so one request's
    # commit can't include another's half-finished changes.
    write_lock = threading.Lock()

    def purge_old_photos():
        """Delete tray photos older than PLATE_PHOTO_DAYS (the grams and the rest of the tray stay)."""
        cutoff = (datetime.now() - timedelta(days=max(0, settings.photo_days))).isoformat(timespec="seconds")
        with write_lock:
            old = conn.execute("SELECT id, photo FROM trays WHERE photo IS NOT NULL AND created_at < ?",
                               (cutoff,)).fetchall()
            for row in old:
                (settings.upload_dir / row["photo"]).unlink(missing_ok=True)
            if old:
                conn.executemany("UPDATE trays SET photo = NULL WHERE id = ?", [(r["id"],) for r in old])
                conn.commit()

    purge_old_photos()

    def matches(given: str | None, secret: str) -> bool:
        return bool(given) and hmac.compare_digest(given.encode(), secret.encode())

    def require_admin(x_admin_token: str | None = Header(default=None)):
        """Menu edits, deletions and the tray log need PLATE_ADMIN_TOKEN when it is set."""
        if settings.admin_token and not matches(x_admin_token, settings.admin_token):
            raise HTTPException(401, "admin token required")

    def require_scan(x_scan_token: str | None = Header(default=None), x_admin_token: str | None = Header(default=None)):
        """Recording trays needs PLATE_SCAN_TOKEN (or the admin token) when it is set."""
        if settings.scan_token and not (matches(x_scan_token, settings.scan_token)
                                        or (settings.admin_token and matches(x_admin_token, settings.admin_token))):
            raise HTTPException(401, "scan key required")

    def photo_sig(name: str) -> str:
        """Per-photo signature, so a photo link works in an <img> without exposing the admin token."""
        return hmac.new(settings.admin_token.encode(), name.encode(), hashlib.sha256).hexdigest()[:32]

    @app.get("/uploads/{name}", include_in_schema=False)
    def photo(name: str, sig: str = ""):
        if not re.fullmatch(r"[0-9a-f]{32}\.jpg", name):
            raise HTTPException(404, "no such photo")
        if settings.admin_token and not matches(sig, photo_sig(name)):
            raise HTTPException(403, "photo links need the tray log's signature")
        path = settings.upload_dir / name
        if not path.exists():
            raise HTTPException(404, "no such photo")
        return FileResponse(path, media_type="image/jpeg")

    def get_estimators():
        # Endpoints run in a thread pool: concurrent first requests must wait for the (slow) model
        # load rather than see a half-built state with no model.
        with build_lock:
            if not state["built"]:
                if settings.vision_llm_enabled:
                    state["vision"] = estimators.VisionLLM(settings)
                try:
                    state["mass_model"] = estimators.MassModel.get(settings)
                except Exception:  # a broken model file shouldn't take the API down
                    log.exception("could not load mass model")
                sync_site_setup(state["mass_model"])
                state["built"] = True
        return state["vision"], state["mass_model"]

    def factor_key(mass) -> str:
        return f"grams_factor:{getattr(mass, 'name', None)}"

    def sync_site_setup(mass):
        """Apply the Setup page's choices to a freshly loaded model."""
        if mass is None:
            return
        v = site_setting(factor_key(mass))
        settings.grams_factor = float(v) if v is not None else env_grams_factor
        if hasattr(mass, "grams_factor"):
            mass.grams_factor = settings.grams_factor
        if getattr(mass, "framing_stale", False) and site_setting("framing_head"):
            # the stand's check was made for another model: back to the default until it is retrained
            with write_lock:
                delete_site_setting("framing_head")
                conn.commit()
            settings.framing_head = None
            framing_job.update(state="idle", message="The stand's framing check was made for a different model, "
                                                      "so the default check is back in use. Retrain it below.")

    def menu() -> list[estimators.MenuItem]:
        rows = conn.execute("SELECT id, name, stall, portion_g, inedible_g, plates_per_day, watch_since FROM menu_items "
                            "WHERE archived = 0 ORDER BY name")
        return [estimators.MenuItem(**dict(r)) for r in rows]

    # ------------------------------------------------------------ status

    @app.get("/api/leftover-kinds")
    def leftover_kinds():
        return list(db.LEFTOVER_KINDS)

    @app.get("/api/health")
    def health():
        if not state["built"]:
            # Never block a health check on the ~15 s model load: start (or join) it in the background,
            # wait briefly (enough when there's no model to load), and otherwise say it's loading.
            t = threading.Thread(target=get_estimators, daemon=True)
            t.start()
            t.join(timeout=2)
        if not state["built"]:
            return {"ok": True, "loading": True, "vision_llm": settings.vision_llm_enabled, "mass_model": None,
                    "admin_token_required": bool(settings.admin_token), "empty_plate_g": settings.empty_plate_g,
                    "grams_factor": settings.grams_factor, "framing_check": False}
        vision, mass = get_estimators()
        return {
            "ok": True,
            "vision_llm": vision is not None,
            "mass_model": getattr(mass, "name", None) if mass is not None else None,
            "mass_model_file": _repo_relative(getattr(mass, "path", None)),
            "mass_model_sha256": getattr(mass, "sha256_prefix", None),
            "admin_token_required": bool(settings.admin_token),
            "empty_plate_g": settings.empty_plate_g,
            "grams_factor": settings.grams_factor,
            "framing_check": getattr(mass, "framing", None) is not None,
            # "site": retrained on this canteen's photos (python -m ml.framing --site); "default": Nutrition5k's
            "framing_source": getattr(mass, "framing_source", None) if getattr(mass, "framing", None) is not None else None,
        }

    # ------------------------------------------------------------ menu

    @app.get("/api/menu")
    def list_menu():
        return [m.__dict__ for m in menu()]

    @app.post("/api/menu", status_code=201, dependencies=[Depends(require_admin)])
    def add_menu(item: MenuIn):
        try:
            with write_lock:
                parent = None
                if item.inedible_g >= item.portion_g:
                    raise HTTPException(422, "bones and shells must weigh less than the serving")
                if item.small_of is None and len(item.name) > MAX_DISH_NAME:
                    raise HTTPException(422, f"a dish name can have at most {MAX_DISH_NAME} characters")
                same = conn.execute("SELECT * FROM menu_items WHERE name = ? COLLATE NOCASE", (item.name,)).fetchone()
                if same is not None and not same["archived"]:
                    raise HTTPException(409, f"{same['name']} is already on the menu")
                if item.small_of is not None:
                    parent = conn.execute("SELECT * FROM menu_items WHERE id = ? AND archived = 0", (item.small_of,)).fetchone()
                    if parent is None:
                        raise HTTPException(404, "no such dish to add a small serving to")
                    if item.portion_g >= parent["portion_g"]:
                        raise HTTPException(422, "a small serving must be smaller than the standard one")
                if same is not None:
                    # adding back a dish (or small serving) that was taken off: restore it, so its history
                    # stays attached; a new serving size on a dish with trays is logged like any change
                    now = datetime.now().isoformat(timespec="seconds")
                    has_trays = conn.execute("SELECT 1 FROM trays WHERE menu_item_id = ? LIMIT 1", (same["id"],)).fetchone()
                    if has_trays and parent is None and item.portion_g != same["portion_g"]:
                        conn.execute("INSERT INTO portion_changes (menu_item_id, changed_at, old_g, new_g) VALUES (?, ?, ?, ?)",
                                     (same["id"], now, same["portion_g"], item.portion_g))
                    conn.execute("UPDATE menu_items SET archived = 0, stall = ?, portion_g = ?, inedible_g = ? WHERE id = ?",
                                 (item.stall, item.portion_g, item.inedible_g, same["id"]))
                    item_id = same["id"]
                else:
                    item_id = conn.execute("INSERT INTO menu_items (name, stall, portion_g, inedible_g) VALUES (?, ?, ?, ?)",
                                           (item.name, item.stall, item.portion_g, item.inedible_g)).lastrowid
                if parent is not None:
                    conn.execute(
                        "INSERT INTO portion_changes (menu_item_id, changed_at, old_g, new_g, kind, new_item_id) "
                        "VALUES (?, ?, ?, ?, 'small_option', ?)",
                        (parent["id"], datetime.now().isoformat(timespec="seconds"), parent["portion_g"],
                         item.portion_g, item_id))
                    # the change is made: the 14-day after-change target takes over from "watch first"
                    conn.execute("UPDATE menu_items SET watch_since = NULL WHERE id = ?", (parent["id"],))
                conn.commit()
        except db.sqlite3.IntegrityError:
            conn.rollback()
            raise HTTPException(409, "a dish with that name already exists")
        return dict(conn.execute("SELECT * FROM menu_items WHERE id = ?", (item_id,)).fetchone())

    @app.patch("/api/menu/{item_id}", dependencies=[Depends(require_admin)])
    def update_menu(item_id: int, patch: MenuPatch):
        with write_lock:
            row = conn.execute("SELECT * FROM menu_items WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                raise HTTPException(404, "no such dish")
            if row["archived"]:
                raise HTTPException(409, "this dish is off the menu; add it again to change it")
            portion = patch.portion_g if patch.portion_g is not None else row["portion_g"]
            bones = patch.inedible_g if patch.inedible_g is not None else row["inedible_g"]
            if bones >= portion:
                raise HTTPException(422, "bones and shells must weigh less than the serving")
            logged = False
            if patch.portion_g is not None and patch.portion_g != row["portion_g"]:
                # Log a portion change (for the dashboard's before/after check) only when it is one: the
                # dish already has trays at the old serving and this isn't a typo fix. Entering a new
                # canteen's menu on day one logs nothing.
                has_trays = conn.execute("SELECT 1 FROM trays WHERE menu_item_id = ? LIMIT 1", (item_id,)).fetchone()
                if has_trays and not patch.correction:
                    conn.execute("INSERT INTO portion_changes (menu_item_id, changed_at, old_g, new_g) VALUES (?, ?, ?, ?)",
                                 (item_id, datetime.now().isoformat(timespec="seconds"), row["portion_g"], patch.portion_g))
                    logged = True
                    # the change is made: the 14-day after-change target takes over from "watch first"
                    conn.execute("UPDATE menu_items SET watch_since = NULL WHERE id = ?", (item_id,))
                conn.execute("UPDATE menu_items SET portion_g = ? WHERE id = ?", (patch.portion_g, item_id))
            if patch.inedible_g is not None:
                conn.execute("UPDATE menu_items SET inedible_g = ? WHERE id = ?", (patch.inedible_g, item_id))
            if patch.watch is not None:
                conn.execute("UPDATE menu_items SET watch_since = ? WHERE id = ?",
                             (datetime.now().isoformat(timespec="seconds") if patch.watch else None, item_id))
            if patch.plates_per_day is not None:
                conn.execute("UPDATE menu_items SET plates_per_day = ? WHERE id = ?",
                             (patch.plates_per_day or None, item_id))
            conn.commit()
        return {**dict(conn.execute("SELECT * FROM menu_items WHERE id = ?", (item_id,)).fetchone()),
                "logged_change": logged}

    @app.delete("/api/menu/{item_id}", status_code=204, dependencies=[Depends(require_admin)])
    def archive_menu_item(item_id: int):
        """Take a dish off the menu. It is archived, not deleted: its trays and history keep their dish."""
        with write_lock:
            cur = conn.execute("UPDATE menu_items SET archived = 1, watch_since = NULL WHERE id = ?", (item_id,))
            conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(404, "no such dish")

    # ------------------------------------------------------------ trays

    # A plain def, not async: the model and the vision call are slow and blocking, so FastAPI runs
    # this in its thread pool instead of stalling every other request on the event loop.
    @app.post("/api/trays", status_code=201, dependencies=[Depends(require_scan)])
    def add_tray(
        photo: UploadFile | None = File(None),
        menu_item_id: int | None = Form(None),
        leftover_fraction: float | None = Form(None),
        mostly_left: str | None = Form(None),
        ignore_framing: bool = Form(False),
        est=Depends(get_estimators),
    ):
        """Record one returned tray: a photo (estimated) or, without a photo, a hand entry such as a clean
        plate. Stores the reading, the bones weight at the time, and which model read it; the photo is
        kept for PLATE_PHOTO_DAYS."""
        if mostly_left is not None and mostly_left not in db.LEFTOVER_KINDS:
            raise HTTPException(422, f"mostly_left must be one of {', '.join(db.LEFTOVER_KINDS)}")
        vision, mass = est
        img = None
        if photo is not None:
            data = photo.file.read(MAX_PHOTO_BYTES + 1)
            if len(data) > MAX_PHOTO_BYTES:
                raise HTTPException(413, "photo is larger than 12 MB")
            try:
                img = estimators.load_photo(data)
            except estimators.EstimationError as e:
                raise HTTPException(422, str(e))
        elif menu_item_id is None or leftover_fraction is None:
            # Without a photo there is nothing to estimate from: only a hand entry (e.g. a clean plate).
            raise HTTPException(422, "a photo is needed unless you pick the dish and enter the amount")
        try:
            result = estimators.analyze(img, menu(), settings, menu_item_id, leftover_fraction,
                                        vision if img is not None else None, mass if img is not None else None)
        except estimators.EstimationError as e:
            raise HTTPException(422, str(e))
        framing = result.framing
        if result.method == "model" and framing and not framing["ok"]:
            # A badly framed photo changes the reading a lot (too close: +85% on test plates), so it
            # isn't saved unless staff choose to keep it; the note marks it for the tray log.
            if not ignore_framing:
                raise HTTPException(409, {"message": framing["advice"], "framing": framing,
                                          "reading_g": round(result.leftover_g, 1)})
            result.notes = (result.notes + f" saved despite framing warning ({framing['problem'].replace('_', ' ')})").strip()

        name = None
        if img is not None and settings.photo_days > 0:
            name = f"{uuid.uuid4().hex}.jpg"
            img.thumbnail((1600, 1600))
            img.save(settings.upload_dir / name, format="JPEG", quality=85)
        try:
            tray_id = save_tray(result, name, mostly_left, mass)
        except Exception:
            if name:  # don't leave an orphan photo behind
                (settings.upload_dir / name).unlink(missing_ok=True)
            raise
        purge_old_photos()
        return tray(tray_id)

    def save_tray(result, name, mostly_left, mass) -> int:
        with write_lock:
            # read inside the lock, so a concurrent menu edit can't land between this and the insert
            bones = conn.execute("SELECT inedible_g FROM menu_items WHERE id = ?", (result.menu_item_id,)).fetchone()[0]
            cur = conn.execute(
                """INSERT INTO trays (created_at, menu_item_id, photo, leftover_g, portion_g, method,
                                      dish_method, llm_leftover_g, notes, mostly_left, inedible_g, model, raw_g)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (datetime.now().isoformat(timespec="seconds"), result.menu_item_id, name,
                 # a model reading takes the site factor in force at the moment it is saved, under the same
                 # lock as Apply, so a scan that overlaps Apply can't keep the old factor
                 result.leftover_g if result.raw_g is None
                 else round(min(result.raw_g * settings.grams_factor, result.portion_g * 1.5), 1),
                 result.portion_g, result.method, result.dish_method, result.llm_leftover_g, result.notes,
                 None if result.leftover_g - bones <= 0 else mostly_left, bones,
                 getattr(mass, "name", None) if result.method == "model" else None, result.raw_g))
            conn.commit()
        return cur.lastrowid

    def tray(tray_id: int) -> dict:
        row = conn.execute(
            """SELECT t.*, m.name, m.plate_g, COALESCE(t.inedible_g, m.inedible_g) AS bones_g
               FROM trays t JOIN menu_items m ON m.id = t.menu_item_id WHERE t.id = ?""", (tray_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "no such tray")
        out = dict(row)
        out["inedible_g"] = out.pop("bones_g")
        out["waste_g"] = max(0.0, out["leftover_g"] - out["inedible_g"])
        out["waste_share"] = out["waste_g"] / out["portion_g"] if out["portion_g"] else 0.0
        out["photo_url"] = None
        if out["photo"]:
            out["photo_url"] = f"/uploads/{out['photo']}" + (f"?sig={photo_sig(out['photo'])}" if settings.admin_token else "")
        out["uncertainty_g"] = out["typical_bias_g"] = out["waste_range_g"] = None
        if out["method"] == "model":
            # the model that read this tray (older rows: whichever is loaded now)
            name = out.get("model") or getattr(state["mass_model"], "name", None)
            out["uncertainty_g"] = estimators.typical_error_g(out["leftover_g"], name)
            rng = estimators.range_g(out["leftover_g"], name)
            if rng:  # the same range for the avoidable waste: bones/shells are a fixed deduction
                out["waste_range_g"] = [round(max(0.0, v - out["inedible_g"]), 1) for v in rng]
            if settings.grams_factor == 1.0:  # a site correction replaces the test-set bias
                out["typical_bias_g"] = estimators.typical_bias_g(out["leftover_g"], name)
        # The model was trained on plates with food, so an empty plate still reads as some grams. With the
        # site's empty-plate reading (from calibration, before any scale correction) we flag readings that
        # may be a clean plate.
        near_empty = bool(settings.empty_plate_g
                          and out["leftover_g"] <= settings.empty_plate_g * settings.grams_factor * CLEAN_MARGIN)
        out["looks_clean"] = bool(out["method"] == "model" and out["leftover_g"] > 0
                                  and (near_empty or estimators.INEDIBLE_NOTE in (out["notes"] or "")))
        return out

    @app.post("/api/trays/{tray_id}/clean", dependencies=[Depends(require_scan)])
    def mark_clean(tray_id: int):
        """Staff confirm a just-scanned plate was actually clean: record zero instead of the estimate."""
        with write_lock:
            row = conn.execute("SELECT created_at, leftover_g, notes FROM trays WHERE id = ? AND method != 'simulated'",
                               (tray_id,)).fetchone()
            if row is None:
                raise HTTPException(404, "no such tray")
            if row["leftover_g"] == 0:
                return tray(tray_id)  # already clean
            if datetime.now() - datetime.fromisoformat(row["created_at"]) > timedelta(minutes=CLEAN_WINDOW_MIN):
                raise HTTPException(409, f"only a tray scanned in the last {CLEAN_WINDOW_MIN} minutes can be "
                                         "marked clean; delete it from the Tray log instead")
            conn.execute("UPDATE trays SET leftover_g = 0, method = 'manual', mostly_left = NULL, "
                         "notes = TRIM(notes || ' marked clean after scan') WHERE id = ?", (tray_id,))
            conn.commit()
        return tray(tray_id)

    @app.delete("/api/trays/{tray_id}/recent", status_code=204, dependencies=[Depends(require_scan)])
    def undo_recent_tray(tray_id: int):
        """Staff at the tray return undo a scan they just made (wrong dish, bad photo): same window as
        marking clean, so the scan key can't delete history."""
        with write_lock:
            row = conn.execute("SELECT created_at, photo FROM trays WHERE id = ? AND method != 'simulated'",
                               (tray_id,)).fetchone()
            if row is None:
                raise HTTPException(404, "no such tray")
            if datetime.now() - datetime.fromisoformat(row["created_at"]) > timedelta(minutes=CLEAN_WINDOW_MIN):
                raise HTTPException(409, f"only a tray scanned in the last {CLEAN_WINDOW_MIN} minutes can be "
                                         "undone here; delete it from the Tray log instead")
            conn.execute("DELETE FROM trays WHERE id = ?", (tray_id,))
            conn.commit()
        if row["photo"]:
            (settings.upload_dir / row["photo"]).unlink(missing_ok=True)

    @app.get("/api/export/trays.csv", dependencies=[Depends(require_admin)])
    def export_trays(include_simulated: bool = False):
        """Every tray as CSV: for reporting upward, and a plain-text backup of the measurements."""
        where = "" if include_simulated else "WHERE t.method != 'simulated'"
        rows = conn.execute(
            f"""SELECT t.id, t.created_at, m.name AS dish, m.stall, t.leftover_g,
                      COALESCE(t.inedible_g, m.inedible_g) AS inedible_g, t.portion_g, t.method, t.model,
                      t.mostly_left, t.notes
               FROM trays t JOIN menu_items m ON m.id = t.menu_item_id {where} ORDER BY t.created_at""").fetchall()
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "created_at", "dish", "stall", "leftover_g", "inedible_g", "waste_g", "portion_g",
                    "method", "model", "mostly_left", "notes"])
        for r in rows:
            w.writerow([r["id"], r["created_at"], r["dish"], r["stall"], r["leftover_g"], r["inedible_g"],
                        round(max(0.0, r["leftover_g"] - r["inedible_g"]), 1), r["portion_g"], r["method"],
                        r["model"] or "", r["mostly_left"] or "", r["notes"]])
        stamp = datetime.now().strftime("%Y-%m-%d")
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="scrapscale-trays-{stamp}.csv"'})

    @app.get("/api/trays", dependencies=[Depends(require_admin)])
    def list_trays(limit: int = 50, include_simulated: bool = False):
        where = "" if include_simulated else "WHERE method != 'simulated'"
        ids = [r[0] for r in conn.execute(
            f"SELECT id FROM trays {where} ORDER BY created_at DESC LIMIT ?", (max(1, min(limit, 500)),))]
        return [tray(i) for i in ids]

    @app.get("/api/trays/{tray_id}", dependencies=[Depends(require_admin)])
    def get_tray(tray_id: int):
        return tray(tray_id)

    @app.delete("/api/trays/{tray_id}", status_code=204, dependencies=[Depends(require_admin)])
    def delete_tray(tray_id: int):
        with write_lock:
            row = conn.execute("SELECT photo FROM trays WHERE id = ?", (tray_id,)).fetchone()
            if row is None:
                raise HTTPException(404, "no such tray")
            conn.execute("DELETE FROM trays WHERE id = ?", (tray_id,))
            conn.commit()
        if row["photo"]:
            (settings.upload_dir / row["photo"]).unlink(missing_ok=True)

    # ------------------------------------------------------------ analytics

    @app.get("/api/quota")
    def quota():
        """Real trays per dish over the last 7 days, and how many a week advice needs; for dishes picked for
        a pilot change or changed in the last two weeks, today's scans against the daily target the
        before/after check needs."""
        return {"per_dish": stats.weekly_quota(conn), "needed_per_week": stats.MIN_TRAYS,
                "daily_target_today": stats.daily_target_today(conn), "needed_per_day": stats.DAILY_TARGET}

    @app.get("/api/stalls")
    def list_stalls():
        return stats.stalls(conn)

    @app.get("/api/stats")
    def get_stats(days: int = 28, real_only: bool = False, stall: str | None = None):
        # Which model's error table applies, without loading the model: the fine-tuned one wins when present.
        mass = state["mass_model"]
        name = getattr(mass, "name", None) if mass is not None else estimators.installed_model_name(settings.model_dir)
        # once the site's own scale check has set a factor, the test-set bias no longer applies; the
        # readings are still a model's, so the advice keeps its sampling margin (a zero bias, not None)
        # the sampling margin is about how few trays there are, not the model, so it always applies (a zero
        # bias without a model or after a site correction; the validation bias only before one)
        bias_at = lambda g: 0.0  # noqa: E731
        if name and settings.grams_factor == 1.0:
            bias_at = lambda g: estimators.typical_bias_g(g, name)  # noqa: E731
        return stats.summary(conn, max(1, min(days, 365)), bias_at=bias_at, real_only=real_only,
                             cost_per_kg=food_cost_per_kg(), stall=stall or None)

    # ------------------------------------------------------------ site set-up: food cost

    def food_cost_per_kg() -> float | None:
        """S$ of ingredients per kg of food, so savings show in money: set on the Setup page, else
        PLATE_FOOD_COST_PER_KG, else none."""
        v = site_setting("food_cost_per_kg")
        return float(v) if v is not None else settings.food_cost_per_kg

    @app.get("/api/food-cost")
    def get_food_cost():
        return {"food_cost_per_kg": food_cost_per_kg(), "env": settings.food_cost_per_kg,
                "set_in_app": site_setting("food_cost_per_kg") is not None}

    @app.put("/api/food-cost", dependencies=[Depends(require_admin)])
    def put_food_cost(body: FoodCost):
        """Set the cost per kg (None: back to the server's setting)."""
        with write_lock:
            if body.food_cost_per_kg is None:
                delete_site_setting("food_cost_per_kg")
            else:
                save_site_setting("food_cost_per_kg", repr(float(body.food_cost_per_kg)))
            conn.commit()
        return get_food_cost()

    # ------------------------------------------------------------ site set-up: weekly scale check

    @app.put("/api/trays/{tray_id}/weighed", dependencies=[Depends(require_scan)])
    def set_weighed(tray_id: int, body: Weighed, x_admin_token: str | None = Header(default=None)):
        """The kitchen scale's grams of food for a scanned plate, for the weekly scale check. Staff at the
        tray return can add it within an hour of the scan; with the admin token (Tray log, Setup), any time."""
        admin = not settings.admin_token or matches(x_admin_token, settings.admin_token)
        with write_lock:
            row = conn.execute("SELECT created_at FROM trays WHERE id = ? AND method != 'simulated'", (tray_id,)).fetchone()
            if row is None:
                raise HTTPException(404, "no such tray")
            if not admin and datetime.now() - datetime.fromisoformat(row["created_at"]) > timedelta(minutes=WEIGH_WINDOW_MIN):
                raise HTTPException(409, f"only a tray scanned in the last {WEIGH_WINDOW_MIN} minutes can be weighed "
                                         "here; add it from the Tray log (admin token) instead")
            conn.execute("UPDATE trays SET weighed_g = ? WHERE id = ?", (body.weighed_g, tray_id))
            # 0 means "this time the scale was zeroed with the plate on it", not the plate's weight: keeping
            # it would pre-fill 0 for the next person, who may not zero the scale and weigh the bowl as food
            if body.plate_g:
                conn.execute("UPDATE menu_items SET plate_g = ? WHERE id = (SELECT menu_item_id FROM trays WHERE id = ?)",
                             (body.plate_g, tray_id))
            conn.commit()
        return tray(tray_id)

    def scale_check_report() -> dict:
        from ml.scale_check import site_report

        mass = state["mass_model"]
        name = getattr(mass, "name", None) if mass is not None else estimators.installed_model_name(settings.model_dir)
        # the model's own readings (before any site factor) of plates that were also weighed, by the model
        # in use: a different model has a different bias
        rows = conn.execute("SELECT t.id, t.created_at, t.weighed_g, t.raw_g, m.name FROM trays t "
                            "JOIN menu_items m ON m.id = t.menu_item_id WHERE t.weighed_g IS NOT NULL "
                            "AND t.raw_g IS NOT NULL AND t.method = 'model' AND t.model IS ? ORDER BY t.id",
                            (name,)).fetchall()
        weighed_any = conn.execute("SELECT COUNT(*) FROM trays WHERE weighed_g IS NOT NULL AND method != 'simulated'").fetchone()[0]
        rep = site_report([r["weighed_g"] for r in rows], [r["raw_g"] for r in rows])
        # flag plates far off the site's usual ratio (a wrong tare, cutlery left on): 3 robust SDs in log
        lr = [math.log((r["weighed_g"] + 1) / (r["raw_g"] + 1)) for r in rows]
        med = sorted(lr)[len(lr) // 2] if lr else 0.0
        mad = sorted(abs(v - med) for v in lr)[len(lr) // 2] * 1.4826 if lr else 0.0
        plates = [{"id": r["id"], "created_at": r["created_at"], "name": r["name"], "weighed_g": r["weighed_g"],
                   "reading_g": round(r["raw_g"] * settings.grams_factor, 1),
                   "outlier": len(lr) >= 10 and abs(v - med) > 3 * max(mad, 0.1)} for r, v in zip(rows, lr)]
        return {**rep, "current_factor": settings.grams_factor, "env_factor": env_grams_factor,
                "set_in_app": site_setting(factor_key(mass)) is not None if mass is not None else False,
                "applied_at": site_setting(factor_key(mass) + ":at") if mass is not None else None,
                "model": name, "weighed_trays": weighed_any, "weighed": plates[::-1][:100]}

    @app.get("/api/scale-check")
    def get_scale_check():
        """The cumulative scale check from every weighed plate so far (as scripts/check_scale.py)."""
        return scale_check_report()

    @app.post("/api/scale-check/apply", dependencies=[Depends(require_admin)])
    def apply_scale_check(body: ScaleApply):
        """Use the suggested factor (replacing the current one), or remove the in-app correction (back to
        PLATE_GRAMS_FACTOR, normally 1.0). It applies to every reading by this model, past and future: the
        bias belongs to the site and the model, not the week. `factor` is the value the user confirmed; if
        the suggestion has changed since (more plates weighed), nothing is applied."""
        _, mass = get_estimators()
        if mass is None:
            raise HTTPException(409, "no model is loaded")
        rep = scale_check_report()
        if body.reset:
            f = env_grams_factor
        elif not rep["ready"]:
            raise HTTPException(409, f"weigh at least {rep['min_plates']} scanned plates first ({rep['plates']} so far)")
        else:
            f = float(rep["suggested_factor"])
            if body.factor is not None and abs(body.factor - f) > 1e-9:
                raise HTTPException(409, f"the suggested factor is now {f:.3f}; reload the page and check it again")
        with write_lock:
            settings.grams_factor = f
            if hasattr(mass, "grams_factor"):
                mass.grams_factor = f
            conn.execute("UPDATE trays SET leftover_g = ROUND(MIN(raw_g * ?, portion_g * 1.5), 1) "
                         "WHERE method = 'model' AND raw_g IS NOT NULL AND model IS ?", (f, rep["model"]))
            if body.reset:
                delete_site_setting(factor_key(mass))
                delete_site_setting(factor_key(mass) + ":at")
            else:
                save_site_setting(factor_key(mass), repr(f))
                save_site_setting(factor_key(mass) + ":at", datetime.now().isoformat(timespec="seconds"))
            conn.commit()
        log.info("site scale factor for %s set to %s", rep["model"], f)
        return scale_check_report()

    # ------------------------------------------------------------ site set-up: framing check

    framing_job: dict = {"state": "idle", "message": "", "result": None, "photos_used": None, "installed": None}
    framing_lock = threading.Lock()

    def framing_photos(exclude_warned: bool) -> list[Path]:
        """The stand's own saved photos of real trays, newest first: one per tray, so one per plate. Once a
        site check is in use, photos it warned on are left out (they may really be badly framed)."""
        q = "SELECT photo FROM trays WHERE photo IS NOT NULL AND method != 'simulated'"
        if exclude_warned:
            q += " AND notes NOT LIKE '%saved despite framing warning%'"
        rows = conn.execute(q + " ORDER BY id DESC LIMIT ?", (FRAMING_MAX_PHOTOS,)).fetchall()
        return [p for p in (settings.upload_dir / r["photo"] for r in rows) if p.exists()]

    def framing_in_use() -> dict:
        """Since the current check was set up: scans it warned on that staff saved anyway (a normal photo
        it wrongly flagged, or a bad one kept), out of all model scans. A high share means: retrain."""
        since = site_setting("framing_trained_at") or ""
        row = conn.execute("SELECT COUNT(*) AS n, SUM(notes LIKE '%saved despite framing warning%') AS warned "
                           "FROM trays WHERE method = 'model' AND created_at >= ?", (since,)).fetchone()
        return {"since": since or None, "scans": row["n"], "saved_despite_warning": row["warned"] or 0}

    def framing_status() -> dict:
        mass = state["mass_model"]
        source = getattr(mass, "framing_source", None) if getattr(mass, "framing", None) is not None else None
        return {"in_use": framing_in_use(),
                "available": getattr(mass, "embed", None) is not None and getattr(mass, "path", None) is not None,
                "source": source, "photos": len(framing_photos(source == "site")),
                "minimum": FRAMING_MIN_PHOTOS, "recommended": FRAMING_GOOD_PHOTOS,
                "retrain_above": FRAMING_RETRAIN_SHARE, "photo_days": settings.photo_days, **framing_job}

    @app.get("/api/framing-setup")
    def get_framing_setup():
        return framing_status()

    def site_head_path() -> Path:
        # named after the database, so the demo and the real database never share a check
        return settings.db_path.with_name(settings.db_path.stem + ".framing_head.npz")

    def train_framing(mass, paths: list[Path]):
        from PIL import Image, ImageOps

        from ml.framing import FramingHead, fit_site, save_head

        def slot_embed(ims):  # take turns with live scans, as every model pass does
            with estimators.MODEL_SLOTS:
                return mass.embed(ims)

        def photos():  # opened one at a time and shrunk: the model looks at 224 px anyway
            for p in paths:
                with Image.open(p) as im:
                    small = mass.prepared(ImageOps.exif_transpose(im))
                small.thumbnail((512, 512))
                yield small

        try:
            mean, scale, ridge, limits, oof = fit_site(slot_embed, photos(), [p.name for p in paths])
            fa = oof["untouched"]["warned"]
            if fa > FRAMING_RETRAIN_SHARE:
                framing_job.update(state="done", installed=False, result=oof,
                                   message=f"Not switched: on photos it held out, the retrained check would warn on "
                                           f"{fa:.0%} of normal photos. Kept the current check; scan more plates "
                                           "and retrain.", finished_at=datetime.now().isoformat(timespec="seconds"))
                return
            out = site_head_path()
            tmp = out.with_name(out.stem + ".tmp.npz")
            save_head(tmp, mean, scale, ridge, limits, slot_embed)
            os.replace(tmp, out)  # atomic: a restart never finds half a file
            head = FramingHead.load(out, lambda im: mass._predict([im])[1])
            if head is None:
                raise RuntimeError("the retrained check doesn't match the loaded model")
            mass.framing, mass.framing_source, mass.framing_stale = head, "site", False
            settings.framing_head = str(out)
            with write_lock:
                save_site_setting("framing_head", str(out))
                save_site_setting("framing_trained_at", datetime.now().isoformat(timespec="seconds"))
                conn.commit()
            framing_job.update(state="done", installed=True, message="", result=oof,
                               finished_at=datetime.now().isoformat(timespec="seconds"))
            log.info("framing check retrained on %d site photos: %s", len(paths), oof["untouched"])
        except Exception as e:  # noqa: BLE001 - reported on the Setup page
            log.exception("framing retrain failed")
            framing_job.update(state="error", message=str(e))

    @app.post("/api/framing-setup", status_code=202, dependencies=[Depends(require_admin)])
    def start_framing_setup():
        """Retrain the "retake this photo?" check on this stand's own saved photos, in the background
        (a minute or two on a CPU; scans keep working, taking turns with it). Same method as
        python -m ml.framing --site. The new check is used only if, on photos it held out, it warns on
        at most FRAMING_RETRAIN_SHARE of normal ones."""
        _, mass = get_estimators()
        with framing_lock:
            st = framing_status()
            if not st["available"]:
                raise HTTPException(409, "the loaded model has no framing check to retrain")
            if framing_job["state"] == "training":
                raise HTTPException(409, "already retraining")
            paths = framing_photos(st["source"] == "site")
            if len(paths) < FRAMING_MIN_PHOTOS:
                raise HTTPException(409, f"needs at least {FRAMING_MIN_PHOTOS} saved photos of real trays "
                                         f"({len(paths)} so far; about {FRAMING_GOOD_PHOTOS} is better)")
            framing_job.update(state="training", message="", result=None, photos_used=len(paths), installed=None,
                               started_at=datetime.now().isoformat(timespec="seconds"), finished_at=None)
        threading.Thread(target=train_framing, args=(mass, paths), daemon=True).start()
        return framing_status()

    @app.post("/api/framing-setup/reset", dependencies=[Depends(require_admin)])
    def reset_framing_setup():
        """Go back to the default check (trained on Nutrition5k)."""
        from ml.framing import HEAD_FILE, FramingHead

        _, mass = get_estimators()
        if getattr(mass, "path", None) is None or framing_job["state"] == "training":
            raise HTTPException(409, "nothing to reset now")
        head = FramingHead.load(Path(mass.path).parent / HEAD_FILE, lambda im: mass._predict([im])[1])
        mass.framing, mass.framing_source = head, "default" if head is not None else None
        settings.framing_head = None
        with write_lock:
            delete_site_setting("framing_head")
            delete_site_setting("framing_trained_at")
            conn.commit()
        framing_job.update(state="idle", message="", result=None, installed=None)
        return framing_status()

    # ------------------------------------------------------------ built frontend (production)

    if FRONTEND_DIST.exists():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path == "api" or path.startswith("api/"):
                raise HTTPException(404, "no such API route")
            # files at the build's top level (favicon.svg and the like), but nothing outside it
            root = FRONTEND_DIST.resolve()
            target = (root / path).resolve()
            if path and target.is_file() and root in target.parents:
                return FileResponse(target)
            # The page names the current hashed assets, so browsers must check it again after an update;
            # otherwise a phone at the tray return keeps running the old app.
            return FileResponse(FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-cache"})

    if state["built"]:  # a model handed in (tests): apply the Setup page's choices now
        sync_site_setup(state["mass_model"])
    app.state.conn = conn
    return app


app = create_app()
