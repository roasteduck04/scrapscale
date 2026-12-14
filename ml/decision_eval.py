"""Does the model's error change the advice? A decision-level check on CPU, from cached readings.

The dashboard's portion advice is the product; grams per plate are only a means. This runs the app's own
pipeline (the simulated canteen from backend.app.seed, then stats.summary) twice per draw: once on the
true grams (a perfect scale on every tray) and once on what the model would have read, and compares the
advice dish by dish.

What the model "would have read" comes from real errors on real leftovers: the German care-home photos
(Food Waste Dataset, 16 weighed meals; ml/results/external_predictions.csv). Errors are split into a
per-meal part (the same food read high or low every time) and a per-photo part; each simulated dish draws
one meal's bias for all its trays, so a dish can be read consistently high, as happens with real food.
A second error source, Nutrition5k test plates under 150 g, has no meal grouping (each plate's error
drawn independently), so it shows the friendlier, average-out case.

Three ways of running the app: on true grams; on raw model readings (with the validation bias allowance
the app uses before a site has weighed plates); and after the site's scale check (20 weighed trays, the
app's rule in ml.scale_check.site_report, factor applied only when the bias is clear).

    python -m ml.decision_eval [--draws 200]

Writes metrics.json["decision_agreement"].
"""

import argparse
import csv
import json
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from backend.app import db, estimators, seed, stats
from ml.scale_check import site_report

METRICS = Path("ml/results/metrics.json")
EXT_CACHE = Path("ml/results/external_predictions.csv")
TEST_PRED = Path("ml/results/test_predictions.csv")
AGREE_G = 10  # two servings within 10 g count as the same advice (servings are rounded to 10 g)
SITE_PLATES = 20


def german_errors() -> tuple[np.ndarray, np.ndarray]:
    """Per-meal log bias and per-photo log residuals around it, from the German real-leftover photos."""
    from ml.external_eval import hf_rows

    read = {r["key"]: float(r["read_g"]) for r in csv.DictReader(EXT_CACHE.open(encoding="utf-8"))}
    rows = [r for r in hf_rows() if r["key"] in read and r["true_g"] > 0]
    groups = np.array([r["group"] for r in rows])
    lr = np.log(np.array([max(read[r["key"]], 1.0) for r in rows]) / np.array([r["true_g"] for r in rows]))
    meals = sorted(set(groups))
    bias = np.array([lr[groups == m].mean() for m in meals])
    within = np.concatenate([lr[groups == m] - lr[groups == m].mean() for m in meals])
    return bias, within


def n5k_errors() -> np.ndarray:
    rows = [r for r in csv.DictReader(TEST_PRED.open(encoding="utf-8")) if 10 <= float(r["true_g"]) < 150]
    return np.log(np.array([float(r["predicted_g"]) for r in rows]) / np.array([float(r["true_g"]) for r in rows]))


def base_canteen(days: int = 28) -> sqlite3.Connection:
    tmp = Path(tempfile.mkdtemp()) / "truth.db"
    conn = db.connect(tmp)
    seed.seed_menu(conn)
    seed.simulate(conn, days)
    return conn


def copy(conn: sqlite3.Connection) -> sqlite3.Connection:
    out = sqlite3.connect(":memory:")
    conn.backup(out)
    out.row_factory = sqlite3.Row
    return out


def cuts(summary: dict) -> dict[int, dict]:
    return {s["menu_item_id"]: s for s in summary["suggestions"] if s["kind"] == "cut"}


def compare(truth: dict[int, dict], model: dict[int, dict], dishes: list[int]) -> dict:
    agree = false_cut = missed = too_deep = agree_needed = 0
    for d in dishes:
        t, m = truth.get(d), model.get(d)
        if t is None and m is None:
            agree += 1
        elif t is None:
            false_cut += 1
        elif m is None:
            missed += 1
        else:
            diff = m["suggested_portion_g"] - t["suggested_portion_g"]
            agree += abs(diff) <= AGREE_G
            agree_needed += abs(diff) <= AGREE_G
            too_deep += diff < -AGREE_G
    return {"agree": agree, "false_cut": false_cut, "missed": missed, "too_deep": too_deep, "dishes": len(dishes),
            "agree_needed": agree_needed, "needed": len(truth)}


def run(draws: int, seed_: int = 0) -> dict:
    rng = np.random.default_rng(seed_)
    truth_conn = base_canteen()
    trays = [(r["id"], r["menu_item_id"], r["leftover_g"]) for r in truth_conn.execute(
        "SELECT id, menu_item_id, leftover_g FROM trays")]
    dishes = sorted({t[1] for t in trays})
    truth_sum = stats.summary(truth_conn, 28)
    truth_cuts = cuts(truth_sum)
    truth_kg = sum(s["projected_saving_kg_per_week"] for s in truth_cuts.values())
    name = estimators.installed_model_name(Path("models/base"))
    bias_at = (lambda g: estimators.typical_bias_g(g, name)) if name else None

    bias, within = german_errors()
    n5k = n5k_errors()
    sources = {
        "german_real_leftovers": lambda: (lambda d: rng.choice(bias), lambda n: rng.choice(within, n)),
        "nutrition5k_under_150g": lambda: (lambda d: 0.0, lambda n: rng.choice(n5k, n)),
    }
    out = {}
    for src, make in sources.items():
        tallies = {"raw": [], "after_scale_check": []}
        kg = {"raw": [], "after_scale_check": []}
        factor_used = []
        for _ in range(draws):
            dish_bias, photo = make()
            b = {d: dish_bias(d) for d in dishes}
            read = {tid: max(0.0, g * float(np.exp(b[dish] + photo(1)[0]))) for tid, dish, g in trays}
            conn = copy(truth_conn)
            conn.executemany("UPDATE trays SET leftover_g = ? WHERE id = ?", [(read[t[0]], t[0]) for t in trays])
            raw = stats.summary(conn, 28, bias_at=bias_at)
            tallies["raw"].append(compare(truth_cuts, cuts(raw), dishes))
            kg["raw"].append(sum(s["projected_saving_kg_per_week"] for s in cuts(raw).values()))
            # the site's scale check: 20 weighed trays, factor applied only if the bias is clear (app rule)
            pick = rng.choice(len(trays), SITE_PLATES, replace=False)
            rep = site_report([trays[i][2] for i in pick], [read[trays[i][0]] for i in pick])
            f = rep.get("suggested_factor", 1.0)
            factor_used.append(f != 1.0)
            conn.executemany("UPDATE trays SET leftover_g = ? WHERE id = ?", [(read[t[0]] * f, t[0]) for t in trays])
            fixed = stats.summary(conn, 28, bias_at=None if f != 1.0 else bias_at)
            tallies["after_scale_check"].append(compare(truth_cuts, cuts(fixed), dishes))
            kg["after_scale_check"].append(sum(s["projected_saving_kg_per_week"] for s in cuts(fixed).values()))
            conn.close()
        res = {}
        for k, ts in tallies.items():
            n = sum(t["dishes"] for t in ts)
            res[k] = {
                "advice_agrees": round(sum(t["agree"] for t in ts) / n, 3),
                "same_cut_where_one_is_needed": round(sum(t["agree_needed"] for t in ts) / max(1, sum(t["needed"] for t in ts)), 3),
                "cut_nobody_needs": round(sum(t["false_cut"] for t in ts) / n, 3),
                "needed_cut_missed": round(sum(t["missed"] for t in ts) / n, 3),
                "cut_too_deep_by_over_10g": round(sum(t["too_deep"] for t in ts) / n, 3),
                "saving_estimate_vs_truth": [round(float(np.percentile(np.array(kg[k]) / truth_kg, q)), 2)
                                             for q in (10, 50, 90)] if truth_kg else None,
            }
        res["scale_factor_applied_share"] = round(float(np.mean(factor_used)), 3)
        out[src] = res
    return {
        "what": "the app's portion advice (cuts) on model readings vs on true grams, dish by dish, in the "
                "simulated canteen (10 dishes, 28 days); readings = true grams x real model errors",
        "draws": draws, "agree_within_g": AGREE_G, "site_plates": SITE_PLATES,
        "truth_cuts": {s["name"]: s["suggested_portion_g"] for s in truth_cuts.values()},
        "saving_estimate_vs_truth_is": "10th, 50th, 90th percentile of (model's projected kg saved) / (truth's)",
        **out,
    }


def german_meal_bootstrap(draws: int = 2000, seed_: int = 0) -> dict:
    """95% intervals for the German real-leftover headline numbers, resampling whole meals (16 of them; a
    meal's photos are not independent): per-photo error raw and after the app's leave-one-meal-out scale
    check, and the 80% range's coverage as shipped and after the check."""
    from ml.external_eval import hf_rows

    read = {r["key"]: float(r["read_g"]) for r in csv.DictReader(EXT_CACHE.open(encoding="utf-8"))}
    rows = [r for r in hf_rows() if r["key"] in read]
    y = np.array([r["true_g"] for r in rows])
    p = np.array([read[r["key"]] for r in rows])
    groups = np.array([r["group"] for r in rows])
    meals = sorted(set(groups))
    q = p.copy()
    for m in meals:
        out = groups == m
        q[out] = p[out] * site_report(y[~out], p[~out])["suggested_factor"]
    fit = json.loads(METRICS.read_text(encoding="utf-8"))["analysis"]["range_80"]["fit"]
    qs, qb = fit["below_150"]["q_log"], fit["from_150"]["q_log"]

    def inside(read_g):
        w = np.where(read_g < 150, qs, qb)
        lg = np.log1p(np.maximum(read_g, 0.0))
        return (y >= np.maximum(0.0, np.expm1(lg - w))) & (y <= np.expm1(lg + w))

    per = {"mae_raw_g": np.abs(p - y), "mae_after_scale_check_g": np.abs(q - y),
           "range_coverage_as_shipped": inside(p).astype(float),
           "range_coverage_after_scale_check": inside(q).astype(float)}
    idx = {m: np.flatnonzero(groups == m) for m in meals}
    rng = np.random.default_rng(seed_)
    boots = {k: [] for k in per}
    for _ in range(draws):
        pick = np.concatenate([idx[m] for m in rng.choice(meals, len(meals))])
        for k, v in per.items():
            boots[k].append(v[pick].mean())
    return {"what": "95% interval resampling whole meals (16), per photo as the app runs",
            "photos": int(len(y)), "meals": len(meals),
            **{k: {"value": round(float(v.mean()), 3), "ci95": [round(float(np.percentile(boots[k], 2.5)), 3),
                                                              round(float(np.percentile(boots[k], 97.5)), 3)]}
               for k, v in per.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=200)
    args = ap.parse_args()
    res = run(args.draws)
    m = json.loads(METRICS.read_text(encoding="utf-8"))
    m["decision_agreement"] = res
    m["external"]["foodwaste_hf"]["meal_bootstrap_95"] = boot = german_meal_bootstrap()
    print(json.dumps(boot, indent=2))
    METRICS.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
