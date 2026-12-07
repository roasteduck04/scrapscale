"""Build a clean manifest of Nutrition5k overhead images with their mass and train/val/test split.

Usage:  python -m ml.prepare [--root data/nutrition5k] [--out data/manifest.csv]

Writes one row per dish: dish_id, image (path relative to repo), mass_g, split.
Split: Nutrition5k's official rgb test split is our test set; 10% of the official train split
(fixed seed) becomes validation. Dishes outside [MIN_G, MAX_G] are dropped as likely
mis-weighed (the raw data has a few 1 g and 3 kg plates).
"""

import argparse
import csv
import random
from pathlib import Path

MIN_G = 10.0
MAX_G = 1500.0
VAL_FRACTION = 0.10
SEED = 42


def read_mass(root: Path) -> dict[str, float]:
    mass = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        with open(root / "metadata" / name, newline="") as f:
            # Rows have a variable number of ingredient columns; the first 3 are id, kcal, mass.
            for row in csv.reader(f):
                if row:
                    mass[row[0]] = float(row[2])
    return mass


def read_ids(path: Path) -> set[str]:
    return set(path.read_text().split())


def build(root: Path) -> tuple[list[dict], dict]:
    mass = read_mass(root)
    overhead = root / "imagery" / "realsense_overhead"
    images = {p.parent.name: p for p in overhead.glob("*/rgb.png")}
    train_ids = read_ids(root / "dish_ids" / "splits" / "rgb_train_ids.txt")
    test_ids = read_ids(root / "dish_ids" / "splits" / "rgb_test_ids.txt")

    rng = random.Random(SEED)
    rows, dropped = [], {"no_mass": 0, "out_of_range": 0, "no_split": 0}
    for dish_id in sorted(images):
        if dish_id not in mass:
            dropped["no_mass"] += 1
            continue
        g = mass[dish_id]
        if not MIN_G <= g <= MAX_G:
            dropped["out_of_range"] += 1
            continue
        if dish_id in test_ids:
            split = "test"
        elif dish_id in train_ids:
            split = "val" if rng.random() < VAL_FRACTION else "train"
        else:
            dropped["no_split"] += 1
            continue
        rows.append({"dish_id": dish_id, "image": images[dish_id].as_posix(), "mass_g": round(g, 2), "split": split})
    return rows, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/nutrition5k")
    ap.add_argument("--out", default="data/manifest.csv")
    args = ap.parse_args()

    rows, dropped = build(Path(args.root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dish_id", "image", "mass_g", "split"])
        w.writeheader()
        w.writerows(rows)

    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    print(f"wrote {len(rows)} rows to {out}: {counts}; dropped {dropped}")


if __name__ == "__main__":
    main()
