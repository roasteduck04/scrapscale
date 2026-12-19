"""Build the web demo for GitHub Pages: the app's own screens, answered from recorded responses.

Usage:  python scripts/build_demo.py [--out frontend/dist-demo] [--pages-only]
        (about three minutes; needs npm install first. --pages-only rebuilds the screens, keeping the recording)

The result is published as the gh-pages branch: https://roasteduck04.github.io/scrapscale/

Runs the real app in this process (model, database, API) on the simulated sample history, and saves:
  * every dashboard view (range x stall) as it is at the start and after really applying each combination
    of the suggested changes;
  * the shipped model's own reading of three sample plates (data/external: python scripts/download_external.py).
frontend/src/demo.tsx replays them. Nothing in the demo is computed by hand.
Sample photos: Food Waste Dataset (AI Service Centre Berlin-Brandenburg / HPI, 2025) and Nutrition5k
(Google Research), both CC BY 4.0.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)
LEFTOVER = "train/480660/193"  # of the 51 photos the default framing check passes, the median reading error
CENTRE = (831, 584)  # that plate's centre in the photo


def sample_photos() -> list[tuple[dict, bytes]]:
    from PIL import Image

    from ml.external_eval import hf_rows

    def jpeg(im) -> bytes:  # as the scan page sends a photo: at most 1600 px, JPEG
        im = im.convert("RGB")
        im.thumbnail((1600, 1600))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=88)
        return out.getvalue()

    plate = next(r for r in hf_rows() if r["key"] == LEFTOVER)["load"]().convert("RGB")
    w, h = plate.size
    cw, ch = w * 2 / 3, h * 2 / 3
    x, y = min(max(CENTRE[0] - cw / 2, 0), w - cw), min(max(CENTRE[1] - ch / 2, 0), h - ch)
    close = plate.crop((x, y, x + cw, y + ch)).resize((w, h), Image.LANCZOS)
    n5k = Image.open("backend/tests/fixtures/nutrition5k_dish_1558030289.png")
    fwd, g = "Photo: Food Waste Dataset, AI Service Centre Berlin-Brandenburg / HPI, CC BY 4.0", "Photo: Nutrition5k, Google Research, CC BY 4.0"
    return [({"file": "leftover.jpg", "label": "Weighed leftover: 140 g on the scale", "credit": fwd}, jpeg(plate)),
            ({"file": "too-close.jpg", "label": "Same photo, cropped as if too close", "credit": fwd}, jpeg(close)),
            ({"file": "cafeteria.jpg", "label": "Cafeteria plate from the test set", "credit": g}, jpeg(n5k))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="frontend/dist-demo")
    ap.add_argument("--pages-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    for old in (out / "assets").glob("*"):
        old.unlink()
    subprocess.run(["npx", "vite", "build", "--outDir", str(out), f"--emptyOutDir={str(not args.pages_only).lower()}", "--base", "./"], cwd="frontend", check=True,
                   shell=os.name == "nt", env={**os.environ, "VITE_DEMO": "1"}, stdout=subprocess.DEVNULL)
    if args.pages_only:
        return
    data = out / "demo"
    data.mkdir()

    from fastapi.testclient import TestClient

    from backend.app import seed
    from backend.app.config import Settings
    from backend.app.main import create_app

    now = datetime.now()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        app = create_app(Settings(db_path=Path(tmp) / "demo.db", upload_dir=Path(tmp) / "up", vision_llm="off", photo_days=0,
                                  admin_token="", scan_token="", grams_factor=1.0))
        c, conn = TestClient(app), app.state.conn

        def reset():
            conn.executescript("DELETE FROM trays; DELETE FROM portion_changes; DELETE FROM menu_items;")
            seed.seed_menu(conn)
            seed.simulate(conn, 28, end=now)
            seed.demo_settings(conn)

        def get(path, **params):
            r = c.get(path, params=params)
            r.raise_for_status()
            return r.json()

        reset()
        while not get("/api/health")["mass_model"]:
            time.sleep(1)
        fixed = {p: get(p) for p in ("/api/health", "/api/stalls", "/api/quota", "/api/food-cost", "/api/scale-check", "/api/framing-setup")}
        dish = next(m for m in get("/api/menu") if m["name"] == "Fried rice")  # no bones: the reading as it is
        samples = []
        for info, photo in sample_photos():
            (data / info["file"]).write_bytes(photo)
            r = c.post("/api/trays", files={"photo": ("tray.jpg", photo, "image/jpeg")}, data={"menu_item_id": dish["id"]})
            assert r.status_code in (201, 409), r.text
            body = r.json()
            if r.status_code == 409:
                body = body["detail"]
            samples.append({**info, "status": r.status_code, "body": body})
            print(info["file"], r.status_code, round(body.get("leftover_g", body.get("reading_g", 0))), "g")

        reset()
        steps = [{"key": f"{s['menu_item_id']}-{s['suggested_portion_g']:.0f}", "menu_item_id": s["menu_item_id"], "kind": s["kind"],
                  "portion_g": s["suggested_portion_g"]} for s in get("/api/stats", days=28)["suggestions"] if s["kind"] in ("cut", "small_option")]
        menu = {m["id"]: m for m in get("/api/menu")}
        for n in range(len(steps) + 1):
            for chosen in itertools.combinations(steps, n):
                reset()
                for s in chosen:
                    m = menu[s["menu_item_id"]]
                    r = (c.patch(f"/api/menu/{m['id']}", json={"portion_g": s["portion_g"]}) if s["kind"] == "cut" else
                         c.post("/api/menu", json={"name": f"{m['name']} (small)", "stall": m["stall"], "portion_g": s["portion_g"],
                                                   "inedible_g": m["inedible_g"], "small_of": m["id"]}))
                    r.raise_for_status()
                stats = {}
                for stall in ["", *fixed["/api/stalls"]]:
                    for days in (7, 14, 28):
                        v = get("/api/stats", days=days, real_only=False, **({"stall": stall} if stall else {}))
                        # the recording day is only part of a day, and the demo is opened later
                        v["daily"] = [d for d in v["daily"] if d["date"] != now.date().isoformat()]
                        stats[f"{days}|{stall}"] = v
                name = "+".join(s["key"] for s in chosen) or "start"
                (data / f"state-{name}.json").write_text(json.dumps({"menu": get("/api/menu"), "stats": stats}, separators=(",", ":")), encoding="utf-8")
        (data / "recorded.json").write_text(json.dumps({"samples": samples, "steps": steps, "get": fixed}), encoding="utf-8")
        conn.close()
    (out / ".nojekyll").touch()  # GitHub Pages: serve the files as they are
    print(len(steps), "suggestions,", len(list(data.glob("state-*.json"))), "states,", round(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6, 1), "MB in", out)


if __name__ == "__main__":
    main()
