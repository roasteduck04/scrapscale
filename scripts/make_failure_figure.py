"""Where the model fails: docs/model-failures.png, from saved predictions (no model runs).

Usage:  python scripts/make_failure_figure.py      (after python -m ml.analysis --near-empty)

Six photos, each a kind of failure found by looking at the largest errors (ml.analysis): a label
error in the dataset, heaped dense food read low, food in a bowl read high, an inedible part read as
food, and light leafy food read high. Photos: Nutrition5k (Google Research, CC BY 4.0).
"""

import json
import os
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TEXT, TEXT_2 = "#191919", "#666666"
ROOT = Path("data/nutrition5k/imagery/realsense_overhead")

# (dish, caption) - the readings come from metrics.json / the prediction CSVs below
TILES = [
    ("dish_1566501575", "A label error in the dataset:\nlabelled 'brownies only'; it's rice salad"),
    ("dish_1563478751", "Heaped, dense food reads low\n(beef pasta)"),
    ("dish_1566316757", "Large plates read low\n(regression to the mean)"),
    ("dish_1562786103", "Food in a deep bowl reads high\n(frozen yoghurt)"),
    ("dish_1558635865", "Inedible parts count as food\n(the cob of a corn cob)"),
    ("dish_1565727738", "Light, leafy food reads high\n(a plate of mixed greens)"),
]


def readings() -> dict[str, tuple[float, float]]:
    import csv

    out = {}
    with open("data/manifest.csv", newline="") as f:
        truth = {r["dish_id"]: float(r["mass_g"]) for r in csv.DictReader(f)}
    with open("ml/results/experiments/b224e15/predictions_seed1.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["dish_id"] in truth:
                out[r["dish_id"]] = (truth[r["dish_id"]], float(r["pred_g"]))
    ne = json.loads(Path("ml/results/metrics.json").read_text())["analysis"].get("near_empty_plates", {})
    for p in ne.get("plates", []):
        out[p["dish_id"]] = (p["true_g"], p["read_g"])
    return out


def main():
    import matplotlib.pyplot as plt

    got = readings()
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.4), dpi=110)
    for ax, (dish, caption) in zip(axes.flat, TILES):
        img = Image.open(ROOT / dish / "rgb.png").convert("RGB")
        w, h = img.size
        s = min(w, h)
        ax.imshow(img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        t, p = got[dish]
        ax.set_title(f"{caption}\nweighed {t:.0f} g · model {p:.0f} g", fontsize=9.5, color=TEXT, pad=4,
                     linespacing=1.35)
    fig.suptitle("Where the model goes wrong (found by looking at its largest errors)", fontsize=12, color=TEXT,
                 x=0.02, ha="left", y=0.99)
    fig.text(0.02, 0.01, "Photos: Nutrition5k (Google Research, CC BY 4.0). Test plates except the corn cob "
             "(validation) and the greens (9 g: under the 10 g floor, so left out of training and scoring).", fontsize=8, color=TEXT_2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.04, wspace=0.05, hspace=0.42)
    fig.savefig("docs/model-failures.png", facecolor="white")
    print("wrote docs/model-failures.png")


if __name__ == "__main__":
    main()
