"""Does the model's error change the advice? A decision-level check on CPU, from cached readings.

The dashboard's portion advice is the product; grams per plate are only a means. Each draw builds a
different simulated canteen (backend.app.seed with each dish's share left, which dishes are one fixed
scoop, and the random stream all redrawn), then runs the app's own advice (stats.summary) on the true
grams and on what the model would have read, and compares every option per dish: the cut (its size) and
whether a small serving is suggested, wherever they sit on the card (lead option or "or instead").

What the model "would have read", by plate size:
- under 5 g: staff tap "Clean plate" (one tap in the app), so the reading is 0;
- 5-20 g: the true grams plus an over-read drawn from Nutrition5k's near-empty test plates (1-9 g food,
  read 11-88 g; `analysis.near_empty_plates`), since a nearly clean plate gets an additive error;
- 20 g and more: true grams x a real error. Source "german_real_leftovers": the German test-kitchen photos
  (16 weighed meals); errors split into a per-meal part (the same food read high or low every time) and a
  per-photo part; each simulated dish draws one meal's bias for all its trays. Source
  "nutrition5k_under_150g": test plates of 10-150 g, each plate's error drawn independently (the
  friendlier case where errors average out).

Two ways the app runs on readings: raw (with the validation bias allowance it uses before a site has
weighed plates) and after the site's scale check (20 weighed trays, the app's rule in
ml.scale_check.site_report, factor applied only when the bias is clear; the sampling margin stays).
Truth is the advice from every plate sold at true grams, with no sampling margin. The app sees a pilot's
sample (SCANS_PER_WEEK per dish a week) plus each dish's plates a day, and applies its own rules, margin
included. A third row runs the app on true grams ("perfect scale through the app"), which separates what
the margin holds back from what the model's error changes. (In the app, the 20 weighed plates' scale grams
could also replace those trays' readings; here they keep the model reading, which is slightly pessimistic.)

    python -m ml.decision_eval [--draws 300]   # about 4 minutes on a laptop CPU

Writes metrics.json["decision_agreement"] and metrics.json["external"]["foodwaste_hf"]["meal_bootstrap_95"].
"""

import argparse
import contextlib
import csv
import json
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from backend.app import db, estimators, seed, stats
from ml.scale_check import site_report

METRICS = Path("ml/results/metrics.json")
EXT_CACHE = Path("ml/results/external_predictions.csv")
TEST_PRED = Path("ml/results/test_predictions.csv")
AGREE_G = 10  # two servings within 10 g count as the same advice (servings are rounded to 10 g)
SITE_PLATES = 20
SCANS_PER_WEEK = 30  # the pilot plan: at least 30 scans per dish a week
CLEAN_G, NEAR_EMPTY_G = 5.0, 20.0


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


def near_empty_overread() -> np.ndarray:
    plates = json.loads(METRICS.read_text(encoding="utf-8"))["analysis"]["near_empty_plates"]["plates"]
    return np.array([p["read_g"] - p["true_g"] for p in plates])


@contextlib.contextmanager
def random_canteen(rng: np.random.Generator):
    """Redraw the simulation's dishes: share left per dish (x/÷ about 1.4), which are one fixed scoop."""
    profile, fixed = dict(seed.PROFILE), set(seed.FIXED_SCOOP)
    try:
        seed.PROFILE = {n: (w, float(np.clip(s * np.exp(rng.normal(0, 0.35)), 0.03, 0.40)))
                        for n, (w, s) in profile.items()}
        seed.FIXED_SCOOP = {n for n in profile if rng.random() < 0.35}
        yield
    finally:
        seed.PROFILE, seed.FIXED_SCOOP = profile, fixed


def canteen(rng: np.random.Generator, days: int = 28) -> sqlite3.Connection:
    conn = db.connect(Path(tempfile.mkdtemp()) / "truth.db")
    seed.seed_menu(conn)
    with random_canteen(rng):
        seed.simulate(conn, days, seed=int(rng.integers(1 << 30)))
    return conn


def copy(conn: sqlite3.Connection) -> sqlite3.Connection:
    out = sqlite3.connect(":memory:")
    conn.backup(out)
    out.row_factory = sqlite3.Row
    return out


def options(summary: dict) -> dict[int, dict]:
    """Every option the dashboard offers per dish, lead card or "or instead": the cut and the small serving."""
    out: dict[int, dict] = {}
    for card in summary["suggestions"]:
        for s in [card, *card.get("alternatives", [])]:
            o = out.setdefault(s["menu_item_id"], {"cut": None, "small": False, "lead": card["kind"]})
            if s["kind"] == "cut":
                o["cut"] = s["suggested_portion_g"]
            elif s["kind"] == "small_option":
                o["small"] = True
    return out


def lead_saving(summary: dict) -> float:
    """kg a week the dashboard's cards promise: across every plate sold where it knows the plates a day."""
    return sum(c.get("saving_kg_per_week_all_sold") or c["projected_saving_kg_per_week"] for c in summary["suggestions"])


def tally(truth: dict[int, dict], model: dict[int, dict], dishes: list[int]) -> dict:
    t = dict.fromkeys(["need_cut", "same_cut", "missed_cut", "too_deep", "too_shallow", "no_cut_needed",
                       "invented_cut", "small_truth", "small_same", "no_small_truth", "invented_small",
                       "lead_same", "dishes"], 0)
    none = {"cut": None, "small": False, "lead": None}
    for d in dishes:
        a, b = truth.get(d, none), model.get(d, none)
        t["dishes"] += 1
        t["lead_same"] += a["lead"] == b["lead"]
        if a["cut"] is not None:
            t["need_cut"] += 1
            if b["cut"] is None:
                t["missed_cut"] += 1
            else:
                diff = b["cut"] - a["cut"]
                t["same_cut"] += abs(diff) <= AGREE_G
                t["too_deep"] += diff < -AGREE_G
                t["too_shallow"] += diff > AGREE_G
        else:
            t["no_cut_needed"] += 1
            t["invented_cut"] += b["cut"] is not None
        if a["small"]:
            t["small_truth"] += 1
            t["small_same"] += b["small"]
        else:
            t["no_small_truth"] += 1
            t["invented_small"] += b["small"]
    return t


def rates(ts: list[dict], ratios: list[float]) -> dict:
    s = {k: sum(t[k] for t in ts) for k in ts[0]}
    r = lambda a, b: round(s[a] / s[b], 3) if s[b] else None  # noqa: E731
    return {
        "needed_cuts": s["need_cut"],
        "same_cut_where_one_is_needed": r("same_cut", "need_cut"),
        "needed_cut_missed": r("missed_cut", "need_cut"),
        "cut_too_deep_by_over_10g": r("too_deep", "need_cut"),
        "cut_too_shallow_by_over_10g": r("too_shallow", "need_cut"),
        "dishes_needing_no_cut": s["no_cut_needed"],
        "cut_nobody_needs": r("invented_cut", "no_cut_needed"),
        "small_serving_needed": s["small_truth"],
        "small_serving_also_suggested": r("small_same", "small_truth"),
        "small_serving_nobody_needs": r("invented_small", "no_small_truth"),
        "lead_option_same_kind": r("lead_same", "dishes"),
        "saving_estimate_vs_truth": [round(float(np.percentile(ratios, q)), 2) for q in (10, 50, 90)] if ratios else None,
    }


def pilot_sample(conn: sqlite3.Connection, rng: np.random.Generator) -> set[int]:
    """The trays staff would scan: up to SCANS_PER_WEEK per dish per calendar week, at random."""
    by: dict[tuple, list[int]] = {}
    for r in conn.execute("SELECT id, menu_item_id, created_at FROM trays"):
        wk = datetime.fromisoformat(r["created_at"]).isocalendar()[:2]
        by.setdefault((r["menu_item_id"], wk), []).append(r["id"])
    keep: set[int] = set()
    for ids in by.values():
        keep.update(ids if len(ids) <= SCANS_PER_WEEK else rng.choice(ids, SCANS_PER_WEEK, replace=False).tolist())
    return keep


def pick_score(truth: dict[int, dict], summary: dict, n: int = 2) -> dict:
    """The pilot's week-1 decision: the app's top n cards are the dishes it would change. For each, does
    truth (every plate sold, true grams) suggest the same kind of change, and is a cut more than 10 g too deep?"""
    out = {"picks": 0, "justified": 0, "unneeded": 0, "cut_picks_justified": 0, "too_deep": 0}
    for card in summary["suggestions"][:n]:
        t = truth.get(card["menu_item_id"], {"cut": None, "small": False})
        out["picks"] += 1
        if card["kind"] == "cut":
            if t["cut"] is None:
                out["unneeded"] += 1
            else:
                out["justified"] += 1
                out["cut_picks_justified"] += 1
                out["too_deep"] += card["suggested_portion_g"] < t["cut"] - AGREE_G
        elif t["small"]:
            out["justified"] += 1
        else:
            out["unneeded"] += 1
    return out


def week1(app: sqlite3.Connection, rng: np.random.Generator) -> sqlite3.Connection:
    """What the app has at the end of the pilot's week 1: SCANS_PER_WEEK random scans per dish from the
    first 7 days of the pilot's sample, plus plates a day."""
    rows = app.execute("SELECT id, menu_item_id, created_at FROM trays").fetchall()
    start = min(datetime.fromisoformat(r["created_at"]) for r in rows).replace(hour=0, minute=0, second=0)
    first = [r for r in rows if (datetime.fromisoformat(r["created_at"]) - start).days < 7]
    keep: set[int] = set()
    for d in {r["menu_item_id"] for r in first}:
        ids = [r["id"] for r in first if r["menu_item_id"] == d]
        keep.update(ids if len(ids) <= SCANS_PER_WEEK else rng.choice(ids, SCANS_PER_WEEK, replace=False).tolist())
    conn = copy(app)
    conn.executemany("DELETE FROM trays WHERE id = ?", [(r["id"],) for r in rows if r["id"] not in keep])
    conn.commit()
    return conn


def run(draws: int, seed_: int = 0) -> dict:
    rng = np.random.default_rng(seed_)
    name = estimators.installed_model_name(Path("models/base"))
    # as the app: the validation bias with a model, else a zero bias (the sampling margin always applies)
    bias_raw = (lambda g: estimators.typical_bias_g(g, name)) if name else (lambda g: 0.0)
    gbias, gwithin = german_errors()
    n5k, add = n5k_errors(), near_empty_overread()
    srcs = ("german_real_leftovers", "nutrition5k_under_150g")
    arms = ["perfect_scale_through_the_app"] + [f"{s}:{v}" for s in srcs for v in ("raw", "after_scale_check")]
    ts = {k: [] for k in arms}
    ratios = {k: [] for k in arms}
    applied = {s: [] for s in srcs}
    w1_arms = ("perfect_scale", "german_raw", "german_after_scale_check")
    w1 = {k: [] for k in w1_arms}
    for _ in range(draws):
        base = canteen(rng)
        rows = base.execute("SELECT id, menu_item_id, leftover_g, portion_g, created_at FROM trays").fetchall()
        dishes = sorted({r["menu_item_id"] for r in rows})
        # truth: every plate sold, true grams, no sampling margin
        truth_sum = stats.summary(base, 28)
        truth, truth_kg = options(truth_sum), lead_saving(truth_sum)
        # what the app sees: the pilot's sample of trays, and each dish's real plates a day from the till
        keep = pilot_sample(base, rng)
        days = truth_sum["window"]["days_with_data"]
        app = copy(base)
        app.executemany("DELETE FROM trays WHERE id = ?", [(r["id"],) for r in rows if r["id"] not in keep])
        app.executemany("UPDATE menu_items SET plates_per_day = ? WHERE id = ?",
                        [(sum(r["menu_item_id"] == d for r in rows) / days, d) for d in dishes])
        app.commit()
        kept = [r for r in rows if r["id"] in keep]
        by_id = {r["id"]: r for r in rows}
        true_all = {r["id"]: r["leftover_g"] for r in rows}

        def score(arm: str, summary: dict):
            ts[arm].append(tally(truth, options(summary), dishes))
            if truth_kg:
                ratios[arm].append(lead_saving(summary) / truth_kg)

        # a perfect scale through the app: true grams, but the app's own rules (sampling margin included)
        score(arms[0], stats.summary(app, 28, bias_at=lambda g: 0.0))
        for src in srcs:
            dish_bias = {d: (rng.choice(gbias) if src == srcs[0] else 0.0) for d in dishes}
            photo = gwithin if src == srcs[0] else n5k

            def read(r) -> float:
                g = r["leftover_g"]
                if g < NEAR_EMPTY_G:
                    out = g + float(rng.choice(add))
                else:
                    out = g * float(np.exp(dish_bias[r["menu_item_id"]] + rng.choice(photo)))
                return min(out, r["portion_g"] * 1.5)  # the app caps a reading at 1.5 servings

            got = {r["id"]: (None if r["leftover_g"] < CLEAN_G else read(r)) for r in kept}
            conn = copy(app)

            def write(f: float):
                # a clean plate is one tap: stored as 0 g by hand, outside the model's readings
                conn.executemany("UPDATE trays SET leftover_g = ?, method = ? WHERE id = ?",
                                 [(0.0, "manual", i) if g is None else (min(g * f, r_portion[i] * 1.5), "model", i)
                                  for i, g in got.items()])

            r_portion = {r["id"]: r["portion_g"] for r in kept}
            write(1.0)
            score(f"{src}:raw", stats.summary(conn, 28, bias_at=bias_raw))
            # the scale check: 20 weighed trays (of those read by the model), the app's rule
            model_ids = [i for i, g in got.items() if g is not None]
            pick = rng.choice(model_ids, SITE_PLATES, replace=False)
            true_g = {r["id"]: r["leftover_g"] for r in kept}
            f = site_report([true_g[i] for i in pick], [got[i] for i in pick]).get("suggested_factor", 1.0)
            applied[src].append(f != 1.0)
            write(f)
            score(f"{src}:after_scale_check", stats.summary(conn, 28, bias_at=bias_raw if f == 1.0 else (lambda g: 0.0)))
            conn.close()
            if src != srcs[0]:
                continue
            # the pilot's actual decision point: end of week 1, 30 scans per dish, 20 weighed plates from them
            wk = week1(app, rng)
            w1["perfect_scale"].append(pick_score(truth, stats.summary(wk, 7, bias_at=lambda g: 0.0)))
            ids = [r[0] for r in wk.execute("SELECT id FROM trays")]
            g1 = {i: (None if true_all[i] < CLEAN_G else read(by_id[i])) for i in ids}
            wk.executemany("UPDATE trays SET leftover_g = ?, method = ? WHERE id = ?",
                           [(0.0, "manual", i) if g is None else (g, "model", i) for i, g in g1.items()])
            w1["german_raw"].append(pick_score(truth, stats.summary(wk, 7, bias_at=bias_raw)))
            m_ids = [i for i, g in g1.items() if g is not None]
            pick1 = rng.choice(m_ids, min(SITE_PLATES, len(m_ids)), replace=False)
            f1 = site_report([true_all[i] for i in pick1], [g1[i] for i in pick1]).get("suggested_factor", 1.0)
            wk.executemany("UPDATE trays SET leftover_g = ? WHERE id = ?",
                           [(min(g * f1, by_id[i]["portion_g"] * 1.5), i) for i, g in g1.items() if g is not None])
            w1["german_after_scale_check"].append(
                pick_score(truth, stats.summary(wk, 7, bias_at=bias_raw if f1 == 1.0 else (lambda g: 0.0))))
            wk.close()
        app.close()
        base.close()
    out: dict = {"perfect_scale_through_the_app": rates(ts[arms[0]], ratios[arms[0]])}
    for s in srcs:
        out[s] = {v: rates(ts[f"{s}:{v}"], ratios[f"{s}:{v}"]) for v in ("raw", "after_scale_check")}
        out[s]["scale_factor_applied_share"] = round(float(np.mean(applied[s])), 3)

    def w1rates(xs: list[dict]) -> dict:
        t = {k: sum(x[k] for x in xs) for k in xs[0]}
        return {"picks": t["picks"], "justified": round(t["justified"] / t["picks"], 3) if t["picks"] else None,
                "unneeded": round(t["unneeded"] / t["picks"], 3) if t["picks"] else None,
                "cut_too_deep_by_over_10g": round(t["too_deep"] / t["cut_picks_justified"], 3) if t["cut_picks_justified"] else None}

    out["week1_pick"] = {
        "what": "the pilot's decision point: the app's top 2 cards after week 1 (30 scans per dish, 20 weighed plates "
                "from them), scored against truth from every plate sold over 28 days: justified = truth suggests the "
                "same kind of change for that dish; unneeded = it doesn't; too deep = a justified cut over 10 g deeper",
        **{k: w1rates(v) for k, v in w1.items()}}
    return {
        "what": "the app's portion advice from a pilot-sized sample (30 scans per dish a week, plates a day from the "
                "till) vs the margin-free advice from every plate sold at true grams; every option per dish (cut "
                "size, small serving, lead or alternative), over randomly drawn simulated canteens (10 dishes, 28 "
                "days each); readings = true grams with real model errors (see ml/decision_eval.py)",
        "draws": draws, "agree_within_g": AGREE_G, "site_plates": SITE_PLATES, "scans_per_dish_week": SCANS_PER_WEEK,
        "saving_estimate_vs_truth_is": "10th, 50th, 90th percentile of (kg a week the app's cards promise across every "
                                       "plate sold) / (truth's)",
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
    ap.add_argument("--draws", type=int, default=300)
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
