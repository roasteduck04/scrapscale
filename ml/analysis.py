"""Error analysis and honest uncertainty for the shipped model, from saved predictions.

Usage:  python -m ml.analysis [--near-empty]

Everything here reads the prediction CSVs in ml/results (no training, no new model choices), and
writes "analysis" into ml/results/metrics.json. --near-empty also runs the shipped model on the
nearly empty plates (1-9 g) that ml.prepare leaves out, about a minute on a CPU.

  1. Session-aware intervals. Nutrition5k photographs one plate several times as ingredients are
     added, so test plates come in capture sessions, not one by one. Resampling whole sessions
     gives honest 95% intervals (the per-plate bootstrap in ml.compare is too narrow).
  2. Label errors. Two test plates whose weight clearly doesn't match their photo (ml/results/
     label_issues.csv) were found by looking at the largest errors. The headline numbers keep them;
     this reports what changes without them, as a sensitivity check.
  3. The dataset paper's own models on the same test dishes (Thames et al. 2021, Table 3).
  4. An 80% range for every reading (split conformal on validation residuals, two size groups),
     and its coverage on test. The app shows this range; the test split only reports how well it holds.
  5. Where it fails: bias by main food on leftover-sized plates, error by number of ingredients,
     the largest errors, same-plate pairs by size of change, and plates near a training photo.
  6. How many weighed plates a site needs to measure a few-gram bias.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ml.prepare import sessions, timestamp
from ml.train import by_predicted_size

RESULTS = Path("ml/results")
METRICS = RESULTS / "metrics.json"
MANIFEST = Path("data/manifest.csv")
META = Path("data/nutrition5k/metadata")
SHIPPED = RESULTS / "experiments" / "b224e15" / "predictions_seed1.csv"
LABEL_ISSUES = RESULTS / "label_issues.csv"
SMALL = 150      # leftover-sized plates
LEVEL = 0.80     # the app's range: fixed before looking (a common choice for a "likely range")
DRAWS = 4000

# Thames et al., "Nutrition5k", CVPR 2021, Table 3: total-mass MAE on the overhead test dishes
# (dish_ids/splits/depth_test_ids.txt: 507 dishes, our 502 test plates plus 5 under 10 g).
PUBLISHED = {
    "source": "Thames et al. 2021 (Nutrition5k, CVPR), Table 3, overhead test dishes",
    "predict_the_mean_g": 124.6,
    "rgb_direct_g": 40.4,
    "rgb_plus_depth_channel_g": 40.7,
    "depth_volume_g": 29.4,
    "note": "their training recipe and filtering differ; our 502 test plates omit 5 under 10 g",
}


def read(path: Path, col: str) -> dict[str, float]:
    with open(path, newline="") as f:
        return {r["dish_id"]: float(r[col]) for r in csv.DictReader(f)}


def ingredients() -> dict[str, list[tuple[str, float]]]:
    out = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        with open(META / name, newline="") as f:
            for row in csv.reader(f):
                if row:
                    out[row[0]] = [(row[k + 1], float(row[k + 2])) for k in range(6, len(row) - 6, 7)]
    return out


def session_index(ids: list[str]) -> np.ndarray:
    where = {d: k for k, grp in enumerate(sessions(ids)) for d in grp}
    return np.array([where[i] for i in ids])


def cluster_ci(fn, groups: np.ndarray, draws: int = DRAWS, seed: int = 0) -> list[float]:
    """95% interval of fn(indices), resampling whole capture sessions with replacement."""
    rng = np.random.default_rng(seed)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    vals = [fn(np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]))
            for _ in range(draws)]
    return [round(float(v), 2) for v in np.percentile(vals, [2.5, 97.5])]


def conformal(y: np.ndarray, p: np.ndarray, level: float = LEVEL) -> dict:
    """Half-width in log1p space per reading group, so the range is [expm1(l - q), expm1(l + q)]."""
    out = {}
    r = np.abs(np.log1p(y) - np.log1p(p))
    for key, m in (("below_150", p < SMALL), ("from_150", p >= SMALL)):
        n = int(m.sum())
        k = min(n, int(np.ceil(level * (n + 1))))  # split-conformal finite-sample quantile
        out[key] = {"q_log": float(np.sort(r[m])[k - 1]), "n": n}
    return out


def in_range(y, p, q) -> np.ndarray:
    qq = np.where(p < SMALL, q["below_150"]["q_log"], q["from_150"]["q_log"])
    lp = np.log1p(p)
    return (y >= np.expm1(lp - qq)) & (y <= np.expm1(lp + qq))


def bias_se(y: np.ndarray, p: np.ndarray, groups: np.ndarray, draws: int = 2000) -> list[dict]:
    """Mean bias by reading bucket with its standard error, resampling whole capture sessions (plates
    in a session share food and lighting, so they aren't independent). The app only mentions a bias
    that is at least two of these standard errors."""
    out = []
    rng = np.random.default_rng(0)
    for b in by_predicted_size(y, p):
        lo, _, hi = b["grams"].partition("-")
        m = (p >= float(lo)) & (p < (float(hi) if hi else np.inf))
        r, g = (p - y)[m], groups[m]
        members = [np.where(g == k)[0] for k in np.unique(g)]
        se = None
        if len(members) > 1:
            means = [r[np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])].mean()
                     for _ in range(draws)]
            se = float(np.std(means, ddof=1))
        out.append({**b, "bias_se_g": se, "bias_se_what": "session bootstrap"})
    return out


def near_empty() -> list[dict]:
    """The shipped model on the very light plates (1-9 g) ml.prepare drops: one is an empty plate
    ("plate only"), the rest a few grams of food (leaves, bacon, almonds). The empty one is the only
    evidence on what the model reads for a clean plate."""
    import torch
    from PIL import Image

    from ml.finetune import MassRegressor, make_transform

    root = Path("data/nutrition5k/imagery/realsense_overhead")
    split_dir = Path("data/nutrition5k/dish_ids/splits")
    known = set()
    for name in ("rgb_train_ids.txt", "rgb_test_ids.txt"):
        known |= set((split_dir / name).read_text().split())
    mass = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        with open(META / name, newline="") as f:
            mass.update({r[0]: float(r[2]) for r in csv.reader(f) if r})
    ids = sorted((p.parent.name for p in root.glob("*/rgb.png")
                  if p.parent.name in known and 0 < mass.get(p.parent.name, 99) < 10), key=lambda i: mass[i])
    ck = torch.load("models/base/mass_finetuned.pt", map_location="cpu", weights_only=True)
    model = MassRegressor(ck["backbone"], pretrained=False)
    model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    model.eval()
    tf = make_transform(False, int(ck.get("size", 224)))
    out = []
    for i in ids:
        im = Image.open(root / i / "rgb.png").convert("RGB")
        with torch.inference_mode():
            logs = model(torch.stack([tf(im.rotate(a, expand=True) if a else im) for a in (0, 90, 180, 270)])).numpy()
        out.append({"dish_id": i, "true_g": mass[i], "read_g": round(float(np.expm1(logs.mean())), 1)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--near-empty", action="store_true", help="also run the model on nearly empty plates (~1 min)")
    args = ap.parse_args()

    with open(MANIFEST, newline="") as f:
        man = {r["dish_id"]: r for r in csv.DictReader(f)}
    ship = read(SHIPPED, "pred_g")
    frozen_t = read(RESULTS / "test_predictions_both.csv", "frozen_g")
    dec8 = read(RESULTS / "experiments" / "shipped_dec8" / "test_predictions_both.csv", "finetuned_g")
    ids_t = sorted((i for i in man if man[i]["split"] == "test"), key=timestamp)
    ids_v = sorted((i for i in man if man[i]["split"] == "val"), key=timestamp)
    y = np.array([float(man[i]["mass_g"]) for i in ids_t])
    p = np.array([ship[i] for i in ids_t])
    fz = np.array([frozen_t[i] for i in ids_t])
    d8 = np.array([dec8[i] for i in ids_t])
    yv = np.array([float(man[i]["mass_g"]) for i in ids_v])
    pv = np.array([ship[i] for i in ids_v])
    st, sv = session_index(ids_t), session_index(ids_v)
    small, small_v = y < SMALL, yv < SMALL
    out: dict = {"what": "error analysis of the shipped model (b224e15 seed 1, four-turn average) from saved "
                         "predictions; test plates are only scored here, never used to choose anything"}

    # 1. session-aware intervals
    def mae(i):
        return np.abs(p[i] - y[i]).mean()

    def gain_fz(i):
        return np.abs(fz[i] - y[i]).mean() - mae(i)

    def gain_d8(i):
        return np.abs(d8[i] - y[i]).mean() - mae(i)

    def bias_t(i):
        return (p[i][small[i]] - y[i][small[i]]).mean()

    def bias_v(i):
        return (pv[i][small_v[i]] - yv[i][small_v[i]]).mean()

    every, every_v = np.arange(len(y)), np.arange(len(yv))
    out["session_intervals"] = {
        "what": "95% intervals resampling whole capture sessions (one plate photographed as ingredients "
                "were added), not single plates",
        "test_sessions": int(len(np.unique(st))), "val_sessions": int(len(np.unique(sv))),
        "test_mae_g": {"value": round(float(mae(every)), 2), "ci95": cluster_ci(mae, st)},
        "gain_vs_frozen_head_g": {"value": round(float(gain_fz(every)), 2), "ci95": cluster_ci(gain_fz, st)},
        "gain_vs_dec8_model_g": {"value": round(float(gain_d8(every)), 2), "ci95": cluster_ci(gain_d8, st)},
        "test_bias_below_150g": {"value": round(float(bias_t(every)), 2), "ci95": cluster_ci(bias_t, st)},
        "val_bias_below_150g": {"value": round(float(bias_v(every_v)), 2), "ci95": cluster_ci(bias_v, sv)},
    }

    # 2. label errors: sensitivity, not a cleaned headline
    with open(LABEL_ISSUES, newline="") as f:
        issues = list(csv.DictReader(f))
    bad = np.array([i in {r["dish_id"] for r in issues} for i in ids_t])

    def summary(m):
        s = m & small
        rng = np.random.default_rng(0)
        idx = np.where(s)[0][rng.integers(0, s.sum(), size=(4000, 30))]
        return {"plates": int(m.sum()), "mae_g": round(float(np.abs(p[m] - y[m]).mean()), 1),
                "mae_below_150g": round(float(np.abs(p[s] - y[s]).mean()), 1),
                "bias_below_150g": round(float((p[s] - y[s]).mean()), 1),
                "avg_error_30_plates_below_150g": round(float(np.abs((p[idx] - y[idx]).mean(1)).mean()), 1),
                "frozen_avg_error_30_plates_below_150g": round(float(np.abs((fz[idx] - y[idx]).mean(1)).mean()), 1)}
    out["label_issues"] = {"what": "found by looking at the largest test errors; a sensitivity check, the "
                                   "headline keeps all 502 plates", "plates": issues,
                           "all_test_plates": summary(np.ones_like(bad)), "without_them": summary(~bad)}

    # 3. published baselines
    out["published_baselines"] = PUBLISHED

    # 4. the app's 80% range: fitted on validation, coverage reported on test
    q = conformal(yv, pv)
    cov = in_range(y, p, q)
    out["range_80"] = {"what": f"split-conformal {LEVEL:.0%} range on log grams, fitted on validation, two "
                               "groups by reading (< / >= 150 g); coverage measured once on test",
                       "fit": q, "test_coverage": round(float(cov.mean()), 3),
                       "test_coverage_true_below_150g": round(float(cov[small].mean()), 3),
                       "example_50g": [round(float(np.expm1(np.log1p(50) + s * q["below_150"]["q_log"])))
                                       for s in (-1, 1)],
                       "old_plus_minus_coverage": None}
    tables = json.loads(METRICS.read_text())["error_tables"]
    edges = [(b["grams"], b["mae_g"]) for b in tables["finetuned"]["by_predicted_size"]]

    def old_band(g):
        for name, m in edges:
            lo, _, hi = name.partition("-")
            if float(lo) <= g < (float(hi) if hi else np.inf):
                return m
    out["range_80"]["old_plus_minus_coverage"] = round(float(np.mean([abs(a - b) <= old_band(a) for a, b in zip(p, y)])), 3)

    # 5. where it fails
    ing = ingredients()
    main_food = np.array([max(ing[i], key=lambda x: x[1])[0] if ing.get(i) else "none" for i in ids_t])
    rows = []
    for food, n in Counter(main_food[small & ~bad]).most_common():
        m = small & ~bad & (main_food == food)
        if n >= 8:
            r = p[m] - y[m]
            rows.append({"main_food": food, "plates": int(n), "mean_true_g": round(float(y[m].mean())),
                         "bias_g": round(float(r.mean()), 1), "bias_se_g": round(float(r.std(ddof=1) / np.sqrt(n)), 1)})
    rows.sort(key=lambda r: r["bias_g"])
    n_ing = np.array([len(ing.get(i, [])) for i in ids_t])
    e = p - y
    worst = []
    for k in np.argsort(-np.abs(e))[:12]:
        worst.append({"dish_id": ids_t[k], "true_g": float(y[k]), "read_g": round(float(p[k]), 1),
                      "label_issue": bool(bad[k]),
                      "main_foods": [n for n, _ in sorted(ing.get(ids_t[k], []), key=lambda x: -x[1])[:3]]})
    pairs_ = [(a, b) for a, b in zip(range(len(ids_t) - 1), range(1, len(ids_t)))
              if timestamp(ids_t[b]) - timestamp(ids_t[a]) < 120]
    dt = np.array([y[b] - y[a] for a, b in pairs_])
    dp = np.array([p[b] - p[a] for a, b in pairs_])
    dz = np.array([fz[b] - fz[a] for a, b in pairs_])
    by_change = []
    for lo, hi in ((5, 20), (20, 50), (50, 100), (100, None)):
        m = (np.abs(dt) >= lo) & ((np.abs(dt) < hi) if hi else True)
        by_change.append({"true_change_g": f"{lo}-{hi}" if hi else f"{lo}+", "pairs": int(m.sum()),
                          "right_direction": round(float(np.mean(np.sign(dp[m]) == np.sign(dt[m]))), 3),
                          "frozen_right_direction": round(float(np.mean(np.sign(dz[m]) == np.sign(dt[m]))), 3)})
    train_t = np.sort([timestamp(i) for i in man if man[i]["split"] == "train"])
    def nearest_gap(t):
        j = np.searchsorted(train_t, t)
        return min(abs(train_t[k] - t) for k in (j - 1, j) if 0 <= k < len(train_t))
    gap = np.array([nearest_gap(timestamp(i)) for i in ids_t])
    near = gap < 60
    rng = np.random.default_rng(0)
    per_type = []
    for r in rows:
        m = np.where(small & ~bad & (main_food == r["main_food"]))[0]
        idx = m[rng.integers(0, len(m), size=(2000, 30))]
        per_type.append(float(np.abs((p[idx] - y[idx]).mean(1)).mean()))
    out["where_it_fails"] = {
        "bias_by_main_food_below_150g": rows,
        "avg_error_30_plates_same_food_g": {"mean": round(float(np.mean(per_type)), 1),
                                             "min": round(float(np.min(per_type)), 1),
                                             "max": round(float(np.max(per_type)), 1)},
        "by_ingredient_count": [
            {"ingredients": name, "plates": int(m.sum()), "mae_g": round(float(np.abs(e[m]).mean()), 1),
             "mape_pct": round(float(np.mean(np.abs(e[m]) / y[m]) * 100))}
            for name, m in (("1", n_ing == 1), ("2-3", (n_ing >= 2) & (n_ing < 4)), ("4-7", (n_ing >= 4) & (n_ing < 8)),
                            ("8+", n_ing >= 8)) if m.any()],
        "largest_errors": worst,
        "same_plate_pairs_by_change": by_change,
        "near_a_training_photo": {"within_60s": int(near.sum()),
                                  "mae_without_them_g": round(float(np.abs(e[~near]).mean()), 1)},
    }

    # 6. how many weighed plates measure a bias (leftover-sized plates, label issues left out)
    r = (p - y)[small & ~bad]
    rng = np.random.default_rng(1)
    out["scale_check_plates"] = {
        "what": "95% half-width of a site's measured bias from n weighed leftover-sized plates (bootstrap of "
                "test residuals under 150 g)",
        **{str(n): round(float(np.diff(np.percentile(r[rng.integers(0, len(r), size=(4000, n))].mean(1), [2.5, 97.5]))[0] / 2), 1)
           for n in (20, 60, 100, 200)}}

    if args.near_empty:
        ne = near_empty()
        reads = np.array([x["read_g"] for x in ne])
        out["near_empty_plates"] = {"what": "plates of 1-9 g, left out of training and scoring: one empty plate "
                                            "(1 g, 'plate only'), the rest a few grams of food", "plates": ne,
                                    "empty_plate_read_g": next((x["read_g"] for x in ne if x["true_g"] <= 1), None),
                                    "median_read_g": round(float(np.median(reads)), 1),
                                    "range_g": [float(reads.min()), float(reads.max())]}
    else:
        old = json.loads(METRICS.read_text()).get("analysis", {}).get("near_empty_plates")
        if old:
            out["near_empty_plates"] = old

    report = json.loads(METRICS.read_text())
    report["analysis"] = out
    # The app's range and bias notes, from validation only (see estimators.range_g / typical_bias_g).
    et = report["error_tables"]
    et["finetuned"]["range_80"] = q
    et["finetuned"]["by_predicted_size"] = bias_se(yv, pv, sv)
    fv = read(RESULTS / "val_predictions_both.csv", "frozen_g")
    keep = np.array([i in fv for i in ids_v])
    yfv, pfv = yv[keep], np.array([fv[i] for i in ids_v if i in fv])
    et["frozen"]["range_80"] = conformal(yfv, pfv)
    et["frozen"]["by_predicted_size"] = bias_se(yfv, pfv, sv[keep])
    sv8 = read(RESULTS / "experiments" / "shipped_dec8" / "val_predictions_both.csv", "finetuned_g")
    keep = np.array([i in sv8 for i in ids_v])
    ysv, psv = yv[keep], np.array([sv8[i] for i in ids_v if i in sv8])
    et.setdefault("finetuned_small", {})["range_80"] = conformal(ysv, psv)
    et["finetuned_small"]["by_predicted_size"] = bias_se(ysv, psv, sv[keep])
    METRICS.write_text(json.dumps(report, indent=2))

    s = out["session_intervals"]
    print(f"test MAE {s['test_mae_g']}; gain vs frozen {s['gain_vs_frozen_head_g']}; vs Dec 8 {s['gain_vs_dec8_model_g']}")
    print(f"bias <150 g: test {s['test_bias_below_150g']}, val {s['val_bias_below_150g']}")
    print("label issues:", out["label_issues"]["all_test_plates"], "->", out["label_issues"]["without_them"])
    print("80% range:", out["range_80"]["test_coverage"], out["range_80"]["test_coverage_true_below_150g"],
          out["range_80"]["example_50g"], "old ± coverage", out["range_80"]["old_plus_minus_coverage"])
    print("pairs by change:", by_change)
    print("scale check:", out["scale_check_plates"])
    print("near training photo:", out["where_it_fails"]["near_a_training_photo"])
    print("food bias:", [(r["main_food"], r["bias_g"]) for r in rows])
    print("30-plate same food:", out["where_it_fails"]["avg_error_30_plates_same_food_g"])
    if "near_empty_plates" in out:
        print("near empty:", out["near_empty_plates"]["median_read_g"], out["near_empty_plates"]["range_g"])


if __name__ == "__main__":
    main()
