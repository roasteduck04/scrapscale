"""Retake the README screenshots from a running app (docs/dashboard.png, docs/scan-result.png).

Usage:  python scripts/screenshots.py [--url http://localhost:8000]

Needs `pip install playwright pandas && playwright install chromium`, the app running with the demo
history (python -m backend.app.seed --simulate), and the Food Waste Dataset downloaded
(python scripts/download_external.py). The scan-result shot runs one real scan through the capture page
on a real leftover: of the dataset's 16 meals, the one with the median error of the model's average
reading (the 8th of 16 when sorted, from ml/results/external_predictions.csv; chosen by that rule, not
for looking good), and of its photos the one with the median reading (lower middle), filed under a temporary dish with the meal's own serving. Staff then
type the meal's weighed leftover into "Weighed it on the scale?", as in the weekly scale check. The
tray and the temporary dish are removed afterwards.
Photo: Food Waste Dataset, AI Service Centre Berlin-Brandenburg / HPI (2025), CC BY 4.0.
"""

import argparse
import csv
import io
import json
import sqlite3
import tempfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HF_DIR = REPO / "data" / "external" / "foodwaste_hf"


def median_error_meal() -> dict:
    """The Food Waste Dataset meal with the median error (lower middle of 16), with its photos sorted by the
    model's reading, so the screenshot can use the median one (a meal's 12-40 photos read quite differently)."""
    import numpy as np
    import pandas as pd

    with open(REPO / "ml" / "results" / "external_predictions.csv", newline="") as f:
        read = {r["key"]: float(r["read_g"]) for r in csv.DictReader(f) if r["source"] == "foodwaste_hf"}
    meals: dict[str, dict] = {}
    for f in sorted(HF_DIR.glob("*.parquet")):  # same keys as ml.external_eval.hf_rows
        split = "train" if "train" in f.name else "test"
        for k, (_, r) in enumerate(pd.read_parquet(f).iterrows()):
            m = meals.setdefault(str(r["bonid"]), {"dish": str(r["Gericht"]).strip(), "served_g": float(r["Gewicht_vorher"]),
                                                    "true_g": float(np.sum(r["Menge_Rückläufer"])), "photos": []})
            m["photos"].append((f"{split}/{r['bonid']}/{k}", r["image"]["bytes"]))
    ranked = sorted(meals.values(), key=lambda m: abs(np.mean([read[k] for k, _ in m["photos"]]) - m["true_g"]))
    meal = ranked[(len(ranked) - 1) // 2]
    meal["photos"].sort(key=lambda kp: read[kp[0]])
    meal["read"] = {k: read[k] for k, _ in meal["photos"]}
    return meal


def api(url: str, method: str = "GET", body: dict | None = None):
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r) if r.status != 204 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--db", default=str(REPO / "data" / "app.db"),
                    help="the running app's database, to drop the temporary dish afterwards ('' to keep it archived)")
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright

    meal = median_error_meal()
    key, photo = meal["photos"][(len(meal["photos"]) - 1) // 2]  # the median reading of that meal's photos
    name = f"{meal['dish'][:60]} (test photo)"
    dish = api(args.url + "/api/menu", "POST", {"name": name, "stall": "", "portion_g": meal["served_g"]})
    from PIL import Image
    fmt = (Image.open(io.BytesIO(photo)).format or "jpeg").lower()
    tmp = Path(tempfile.mkdtemp()) / f"leftover.{'jpg' if fmt == 'jpeg' else fmt}"
    tmp.write_bytes(photo)  # the dataset's own file, unchanged
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900}, color_scheme="light",
                                    device_scale_factor=1)
            page.goto(args.url + "/#/")
            page.get_by_text("Suggested portion changes").wait_for()
            page.wait_for_timeout(1200)  # let the charts finish animating
            page.screenshot(path=str(REPO / "docs" / "dashboard.png"), full_page=True)

            phone = browser.new_page(viewport={"width": 420, "height": 900}, color_scheme="light", device_scale_factor=2)
            phone.goto(args.url + "/#/capture")
            phone.locator("#photo").set_input_files(str(tmp))
            phone.get_by_role("radio", name=name).click()
            phone.get_by_role("button", name="Analyse tray").click()
            # The demo's framing check is the dataset default, trained on another camera; it asks for a
            # retake on most of these photos until a site retrains it (Setup page). Staff tap Save anyway.
            done = phone.get_by_text("left uneaten")
            anyway = phone.get_by_role("button", name="Save anyway")
            done.or_(anyway).wait_for(timeout=120_000)
            if anyway.is_visible():
                anyway.click()
            done.wait_for(timeout=120_000)
            phone.get_by_role("button", name="Weighed it on the scale? Add the grams").click()
            phone.locator("#w-read").fill(f"{meal['true_g']:g}")
            phone.locator("#w-tare").fill("0")
            phone.get_by_role("button", name="Save", exact=True).click()
            phone.get_by_text("Weighed:").wait_for()
            phone.evaluate("window.scrollTo(0, 0)")  # else the sticky header is drawn mid-page
            phone.wait_for_timeout(500)
            phone.screenshot(path=str(REPO / "docs" / "scan-result.png"), full_page=True)
            browser.close()
    finally:
        # remove the tray and the temporary dish, so the demo stays demo-only
        for t in api(args.url + "/api/trays?limit=5"):
            if t["menu_item_id"] == dish["id"]:
                api(f"{args.url}/api/trays/{t['id']}", "DELETE")
        api(f"{args.url}/api/menu/{dish['id']}", "DELETE")  # archived by the API ...
        if args.db:  # ... and dropped from the local demo database, now that it has no trays
            with sqlite3.connect(args.db) as conn:
                conn.execute("DELETE FROM menu_items WHERE id = ? AND NOT EXISTS "
                             "(SELECT 1 FROM trays WHERE menu_item_id = ?)", (dish["id"], dish["id"]))
    print(f"wrote docs/dashboard.png and docs/scan-result.png (meal {key}, cached reading {meal['read'][key]} g: {meal['dish']}, "
          f"weighed {meal['true_g']:g} g left of {meal['served_g']:g} g)")


if __name__ == "__main__":
    main()
