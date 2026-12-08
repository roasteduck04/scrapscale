"""Make the model figures in docs/ from the test split, scored exactly as the app runs the model.

Usage:  python scripts/make_figures.py [--model-dir data/models] [--manifest data/manifest.csv]

Writes:
  ml/results/test_predictions.csv   true and predicted grams for every test photo
  docs/model-examples.png           8 test plates spread evenly across the size range (not hand-picked)
  docs/model-accuracy.png           predicted vs true grams, and typical error by plate size

Photos: Nutrition5k (Google Research, CC BY 4.0).
"""

import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.predict import MassEstimator  # noqa: E402
from ml.train import by_size  # noqa: E402

BLUE = "#257de0"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"


def predictions(model_dir, manifest, out_csv):
    if os.path.exists(out_csv):
        with open(out_csv, newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            return rows
    with open(manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    est = MassEstimator(model_dir)
    out = []
    for i, r in enumerate(rows):
        g = est.grams(Image.open(r["image"]))
        out.append({"dish_id": r["dish_id"], "image": r["image"], "true_g": f"{float(r['mass_g']):.1f}",
                    "predicted_g": f"{g:.1f}"})
        if i % 50 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dish_id", "true_g", "predicted_g", "image"])
        w.writeheader()
        w.writerows(out)
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def examples(rows, path):
    import matplotlib.pyplot as plt

    rows = sorted(rows, key=lambda r: float(r["true_g"]))
    # Evenly spaced through the sorted test set: small to large plates, good and bad predictions alike.
    picks = [rows[int(q * (len(rows) - 1))] for q in np.linspace(0.06, 0.94, 8)]
    fig, axes = plt.subplots(2, 4, figsize=(10, 6.6), dpi=110)
    for ax, r in zip(axes.flat, picks):
        img = Image.open(r["image"]).convert("RGB")
        w, h = img.size
        s = min(w, h)
        ax.imshow(img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        t, p = float(r["true_g"]), float(r["predicted_g"])
        ax.set_title(f"Weighed {t:.0f} g · model {p:.0f} g\noff by {abs(p - t):.0f} g ({abs(p - t) / t:.0%})",
                     fontsize=10, color=TEXT, pad=4, linespacing=1.4)
    fig.suptitle("Test plates the model never saw, from small to large", fontsize=12, color=TEXT, x=0.02,
                 ha="left", y=0.99)
    fig.text(0.02, 0.01, "Photos: Nutrition5k (Google Research, CC BY 4.0). Plates chosen at even steps through "
             "the test set sorted by weight, not picked by hand.", fontsize=8, color=TEXT_2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.05, wspace=0.05, hspace=0.32)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def accuracy(rows, path):
    import matplotlib.pyplot as plt

    y = np.array([float(r["true_g"]) for r in rows])
    p = np.array([float(r["predicted_g"]) for r in rows])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.3), dpi=110, gridspec_kw={"width_ratios": [1.1, 1]})

    style(a)
    lo, hi = 8, 1600
    xs = np.array([lo, hi])
    a.fill_between(xs, xs * 0.8, xs * 1.2, color=GRID, alpha=0.6, linewidth=0)
    a.plot(xs, xs, color=TEXT_2, linewidth=1)
    a.scatter(y, p, s=14, color=BLUE, alpha=0.55, edgecolors="white", linewidths=0.4)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_locator(FixedLocator([10, 30, 100, 300, 1000]))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a.set_xlabel("Weighed on a scale (g)", color=TEXT_2, fontsize=9)
    a.set_ylabel("Model's estimate (g)", color=TEXT_2, fontsize=9)
    within = np.mean(np.abs(p - y) <= 0.2 * y)
    a.set_title(f"Estimate vs scale, {len(y)} test photos", fontsize=11, color=TEXT, loc="left")
    a.text(12, 1100, f"Grey band: within 20%\n({within:.0%} of photos)", fontsize=8.5, color=TEXT_2, va="top")

    style(b)
    b.grid(axis="x", visible=False)
    buckets = by_size(y, p)
    labels = []
    for k in buckets:
        lo_g, hi_g = k["grams"].split("-")
        labels.append((f"{lo_g}–{hi_g} g" if hi_g else f"{lo_g} g+") + f"\n{k['n']} plates")
    vals = [k["mae_g"] for k in buckets]
    bars = b.bar(range(len(vals)), vals, color=BLUE, width=0.62)
    for rect, v in zip(bars, vals):
        b.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.0f} g", ha="center", fontsize=9, color=TEXT)
    b.set_xticks(range(len(vals)), labels)
    b.set_ylabel("Average error (g)", color=TEXT_2, fontsize=9)
    b.set_title("Typical error by plate weight", fontsize=11, color=TEXT, loc="left")
    b.set_ylim(0, max(vals) * 1.18)

    fig.text(0.01, 0.01, f"Nutrition5k test split (n={len(y)}), each photo averaged over four quarter turns as the "
             f"app runs it. Mean absolute error about {np.mean(np.abs(p - y)):.0f} g.", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="data/models")
    ap.add_argument("--manifest", default="data/manifest.csv")
    args = ap.parse_args()
    rows = predictions(args.model_dir, args.manifest, "ml/results/test_predictions.csv")
    examples(rows, "docs/model-examples.png")
    accuracy(rows, "docs/model-accuracy.png")
    print("wrote docs/model-examples.png and docs/model-accuracy.png")


if __name__ == "__main__":
    main()
