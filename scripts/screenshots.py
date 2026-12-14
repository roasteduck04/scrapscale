"""Retake the README screenshots from a running app (docs/dashboard.png, docs/scan-result.png).

Usage:  python scripts/screenshots.py [--url http://localhost:8000]

Needs `pip install playwright && playwright install chromium`, and the app running with the demo
history (python -m backend.app.seed --simulate). The scan-result shot runs one real scan through the
capture page: the photo is the Nutrition5k test plate closest to 100 g among those with rice and at least
three ingredients, like the "Economy rice" it is filed under (chosen by that rule, not by how well the model
does on it), and the tray is deleted again afterwards.
Photo: Nutrition5k (Google Research, CC BY 4.0).
"""

import argparse
import csv
import json
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DISH = "Economy rice (2 veg 1 meat)"  # a mixed plate, the closest menu match to a cafeteria plate


def ingredients() -> dict[str, list[str]]:
    out = {}
    for cafe in (1, 2):
        with open(REPO / "data" / "nutrition5k" / "metadata" / f"dish_metadata_cafe{cafe}.csv", newline="") as f:
            for row in csv.reader(f):  # dish_id, 5 totals, then 7 fields per ingredient (name second)
                out[row[0]] = [row[i + 1].strip().lower() for i in range(6, len(row) - 1, 7)]
    return out


def test_plate_near(grams: float) -> dict:
    ing = ingredients()
    with open(REPO / "data" / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"
                and len(ing.get(r["dish_id"], [])) >= 3 and any("rice" in n for n in ing[r["dish_id"]])]
    return min(rows, key=lambda r: abs(float(r["mass_g"]) - grams))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright

    plate = test_plate_near(100)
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
        phone.locator("#photo").set_input_files(str(REPO / plate["image"]))
        phone.get_by_role("radio", name=DISH).click()
        phone.get_by_role("button", name="Analyse tray").click()
        phone.get_by_text("left uneaten").wait_for(timeout=120_000)
        phone.wait_for_timeout(500)
        phone.screenshot(path=str(REPO / "docs" / "scan-result.png"), full_page=True)
        browser.close()

    # remove the tray this created, so the demo stays demo-only
    with urllib.request.urlopen(args.url + "/api/trays?limit=5") as r:
        trays = json.load(r)
    for t in trays:
        if t["method"] == "model":
            urllib.request.urlopen(urllib.request.Request(f"{args.url}/api/trays/{t['id']}", method="DELETE"))
    print(f"wrote docs/dashboard.png and docs/scan-result.png (test plate {plate['dish_id']}, "
          f"weighed {float(plate['mass_g']):.0f} g)")


if __name__ == "__main__":
    main()
