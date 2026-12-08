"""Build a clean manifest of Nutrition5k overhead images with their mass and train/val/test split.

Usage:  python -m ml.prepare [--root data/nutrition5k] [--out data/manifest.csv]

Writes one row per dish: dish_id, image (path relative to repo), mass_g, split.
Split: Nutrition5k's official rgb test split is our test set; about 10% of the official train split
becomes validation. Dishes outside [MIN_G, MAX_G] are dropped as likely mis-weighed (the raw data
has a few 1 g and 3 kg plates).

Validation is drawn by capture session, not by single dish. Nutrition5k dish ids are Unix
timestamps and plates were built one ingredient at a time, so dishes seconds apart are often the
same plate with one more item. A per-dish random split put 86% of validation dishes within a minute
of a training dish, so validation scores were optimistic and model choice leaked. Dishes closer
than SESSION_GAP_S to the previous one belong to the same session; whole sessions go to validation
(fixed seed) until it holds VAL_FRACTION of the training pool.
"""

import argparse
import csv
import json
import random
from pathlib import Path

MIN_G = 10.0
MAX_G = 1500.0
VAL_FRACTION = 0.10
SEED = 42
SESSION_GAP_S = 300  # a new capture session starts after 5 minutes with no dish


def timestamp(dish_id: str) -> int:
    return int(dish_id.rsplit("_", 1)[1])


def sessions(dish_ids: list[str]) -> list[list[str]]:
    """Group dish ids into capture sessions: consecutive dishes less than SESSION_GAP_S apart."""
    groups: list[list[str]] = []
    for d in sorted(dish_ids, key=timestamp):
        if groups and timestamp(d) - timestamp(groups[-1][-1]) < SESSION_GAP_S:
            groups[-1].append(d)
        else:
            groups.append([d])
    return groups


def pick_val(pool: list[str]) -> set[str]:
    """Whole sessions, in a seeded random order, until about VAL_FRACTION of the pool is in val."""
    groups = sessions(pool)
    random.Random(SEED).shuffle(groups)
    val, target = set(), VAL_FRACTION * len(pool)
    for g in groups:
        if len(val) >= target:
            break
        if len(val) + len(g) <= target * 1.1:  # skip a session that would overshoot by much
            val.update(g)
    return val


def near_neighbour_share(a: list[str], b: list[str], within_s: int = 60) -> float:
    """Share of dishes in a with a dish of b less than within_s seconds away (leakage check)."""
    import bisect
    tb = sorted(timestamp(d) for d in b)
    hit = 0
    for d in a:
        t = timestamp(d)
        i = bisect.bisect_left(tb, t)
        near = [abs(tb[j] - t) for j in (i - 1, i) if 0 <= j < len(tb)]
        hit += bool(near) and min(near) < within_s
    return hit / len(a) if a else 0.0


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
            split = "train"  # val is carved out below, by session
        else:
            dropped["no_split"] += 1
            continue
        rows.append({"dish_id": dish_id, "image": images[dish_id].as_posix(), "mass_g": round(g, 2), "split": split})
    val = pick_val([r["dish_id"] for r in rows if r["split"] == "train"])
    for r in rows:
        if r["dish_id"] in val:
            r["split"] = "val"
    return rows, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/nutrition5k")
    ap.add_argument("--out", default="data/manifest.csv")
    ap.add_argument("--metrics", default="ml/results/metrics.json", help="where to record the split statistics")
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
    ids = {s: [r["dish_id"] for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    # For comparison: the per-dish random split this replaced (same pool, same fraction, same seed).
    pool = sorted(ids["train"] + ids["val"])
    rng = random.Random(SEED)
    rand_val = [d for d in pool if rng.random() < VAL_FRACTION]
    rand_train = sorted(set(pool) - set(rand_val))
    stats = {
        "counts": counts, "dropped": dropped, "session_gap_s": SESSION_GAP_S,
        "capture_sessions_in_train_pool": len(sessions(pool)),
        "within_60s_of_a_train_dish": {
            "val": near_neighbour_share(ids["val"], ids["train"]),
            "test": near_neighbour_share(ids["test"], ids["train"]),
            "val_if_split_per_dish_at_random": near_neighbour_share(rand_val, rand_train)},
    }
    for k, v in stats["within_60s_of_a_train_dish"].items():
        print(f"{k}: {v:.1%} of dishes within 60 s of a train dish")
    path = Path(args.metrics)
    if path.parent.exists():
        report = json.loads(path.read_text()) if path.exists() else {}
        report["splits"] = stats
        path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
