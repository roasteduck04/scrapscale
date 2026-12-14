"""The shipped model on real leftovers, weighed by other people: no new training, no tuning.

Usage:
    python scripts/download_external.py           # the two datasets below, ~180 MB, into data/external/
    python -m ml.external_eval [--model-dir models/base] [--limit N]

Nutrition5k (what the model learned on) has full plates. These two public datasets have plates after
a meal, weighed on a scale, photographed by other teams with their own cameras:

  * Food Waste Dataset (AI Service Centre Berlin-Brandenburg / HPI, 2025, CC BY 4.0): 16 meals from a
    care-home catering test kitchen in Germany, each photographed 12-40 times from above after eating,
    with the grams of every ingredient scraped off and weighed. Truth = the sum of those grams.
  * LeFood-Set (Sari, Nakazawa & Wani, PLOS ONE 2025, CC BY 4.0): Indonesian hospital food, one item
    per plate, weighed before and after eating, photographed at 45 degrees (not from above). A trained
    observer also rated each leftover on a 7-level visual scale, a version of the quarter-waste method
    used in plate-waste research. The paper does not say whether the observer rated the real plate or
    the photo, so the comparison is with a trained observer's judgement, not strictly a photo-only one.

Everything is reported as the app would run it (four turns averaged, no site calibration), plus what
a site's scale check would do: a correction factor fitted on 20 weighed plates and scored on the rest.
Per-photo readings are cached in ml/results/external_predictions.csv; results merge into
ml/results/metrics.json under "external". Only the model's readings are saved, not the photos.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

EXT = Path("data/external")
HF_DIR = EXT / "foodwaste_hf"
LEFOOD_DIR = EXT / "lefood" / "LeFood-Set Leftovers Food Dataset" / "LeFood-Set"
CACHE = Path("ml/results/external_predictions.csv")
METRICS = Path("ml/results/metrics.json")
SITE_PLATES = 20  # a site's first weekly scale check
# The observer's 7 levels as a share of the serving left. Levels 2 ("one bite consumed") and 6 ("one bite
# remaining") are defined in bites, not shares: 90% and 5% are OUR choice. The others are as the dataset defines them.
OBSERVER_SHARE = {1: 1.0, 2: 0.9, 3: 0.75, 4: 0.5, 5: 0.25, 6: 0.05, 7: 0.0}


def hf_rows(limit: int = 0) -> list[dict]:
    import pandas as pd

    rows = []
    for f in sorted(HF_DIR.glob("*.parquet")):
        t = pd.read_parquet(f)
        split = "train" if "train" in f.name else "test"
        for k, (_, r) in enumerate(t.iterrows()):
            rows.append({"source": "foodwaste_hf", "key": f"{split}/{r['bonid']}/{k}", "group": str(r["bonid"]),
                         "true_g": float(np.sum(r["Menge_Rückläufer"])), "served_g": float(r["Gewicht_vorher"]),
                         "dish": str(r["Gericht"]), "load": (lambda b=r["image"]["bytes"]: Image.open(io.BytesIO(b)))})
    return rows[:limit] if limit else rows


def lefood_rows(limit: int = 0) -> list[dict]:
    import pandas as pd

    x = pd.read_excel(LEFOOD_DIR / "data_original.xlsx")
    files = {p.name: p for p in (LEFOOD_DIR / "leftover dataset").rglob("*") if p.is_file()}
    rows = []
    for _, r in x.iterrows():
        for when, img_col, g_col in (("before", "Image Before Eaten", "Weight Before Eaten (g)"),
                                     ("after", "Image After Eaten", "Weight After Eaten (g)")):
            p = files.get(str(r[img_col]))
            if p is None:
                continue
            rows.append({"source": f"lefood_{when}", "key": f"{int(r['ID'])}/{when}", "group": str(int(r["ID"])),
                         "true_g": float(r[g_col]), "served_g": float(r["Weight Before Eaten (g)"]),
                         "dish": str(r["Name of the food"]),
                         "observer_level": int(r["Visual Estimation by Observer (1-7)"]),
                         "load": (lambda p=p: Image.open(p))})
    return rows[:limit] if limit else rows


def read_all(rows: list[dict], model_dir: str) -> dict[str, dict]:
    """Model reading and framing verdict per photo, cached by key."""
    from PIL import ImageOps

    from ml.predict import MassEstimator

    cache = {}
    if CACHE.exists():
        with open(CACHE, newline="", encoding="utf-8") as f:
            cache = {r["key"]: r for r in csv.DictReader(f)}
    todo = [r for r in rows if r["key"] not in cache]
    if todo:
        est = MassEstimator(model_dir)
        for i, r in enumerate(todo):
            g, framing = est.read(ImageOps.exif_transpose(r["load"]()).convert("RGB"))
            cache[r["key"]] = {"key": r["key"], "source": r["source"], "read_g": round(g, 1),
                               "framing_ok": "" if framing is None else int(framing["ok"]),
                               "framing_problem": (framing or {}).get("problem") or ""}
            if i % 50 == 0:
                print(f"{i}/{len(todo)}", flush=True)
                write_cache(cache)
        write_cache(cache)
    return cache


def write_cache(cache: dict):
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["key", "source", "read_g", "framing_ok", "framing_problem"])
        w.writeheader()
        w.writerows(sorted(cache.values(), key=lambda r: r["key"]))


def site_correction(y: np.ndarray, p: np.ndarray, draws: int = 500, seed: int = 0) -> dict:
    """A site's scale check: fit the correction factor on SITE_PLATES random plates, score the rest."""
    from ml.scale_check import fit_factor

    rng = np.random.default_rng(seed)
    maes, factors = [], []
    for _ in range(draws):
        idx = rng.permutation(len(y))
        fit, rest = idx[:SITE_PLATES], idx[SITE_PLATES:]
        f = fit_factor(y[fit], p[fit])
        factors.append(f)
        maes.append(np.abs(p[rest] * f - y[rest]).mean())
    return {"plates_weighed": SITE_PLATES, "mae_g_after_correction": round(float(np.median(maes)), 1),
            "mae_g_range_90pct": [round(float(v), 1) for v in np.percentile(maes, [5, 95])],
            "factor_median": round(float(np.median(factors)), 3)}


def leave_one_meal_out(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> dict:
    """Scale check fitted on all other meals, applied to the held-out meal: per meal (its photos averaged)
    and per photo (what the app does: one photo per tray). Reports the plain fit_factor and the app's
    gated rule (site_factor: only use the factor when its 95% interval excludes 1.0)."""
    from ml.scale_check import fit_factor, site_factor

    meals = sorted(set(groups))
    ym = np.array([y[groups == m][0] for m in meals])
    pm = np.array([p[groups == m].mean() for m in meals])
    out = {}
    for rule, fn in (("fit_factor", fit_factor), ("site_factor_gated", site_factor)):
        f = {m: fn(np.delete(ym, i), np.delete(pm, i)) for i, m in enumerate(meals)}
        fm = np.array([f[m] for m in meals])
        fp = np.array([f[g] for g in groups])
        out[rule] = {"per_meal": summary(ym, pm * fm), "per_photo": summary(y, p * fp),
                     "factor_range": [round(float(fm.min()), 3), round(float(fm.max()), 3)]}
    return out


def one_photo_per_meal(y: np.ndarray, p: np.ndarray, groups: np.ndarray, draws: int = 500, seed: int = 0) -> dict:
    """What the app sees: one photo per plate. Raw error with one random photo of each meal, repeated."""
    rng = np.random.default_rng(seed)
    meals = sorted(set(groups))
    idx = [np.flatnonzero(groups == m) for m in meals]
    maes = [np.abs(np.array([p[rng.choice(i)] - y[i[0]] for i in idx])).mean() for _ in range(draws)]
    return {"mae_g_median": round(float(np.median(maes)), 1),
            "mae_g_range_90pct": [round(float(v), 1) for v in np.percentile(maes, [5, 95])]}


def plates_needed(ym: np.ndarray, pm: np.ndarray, ks=(3, 5, 8, 12), draws: int = 500, seed: int = 0) -> dict:
    """Fit the factor on k weighed meals, score the meals not weighed. One site, one consistent bias."""
    from ml.scale_check import fit_factor

    rng = np.random.default_rng(seed)
    out = {"no_correction": round(float(np.abs(pm - ym).mean()), 1)}
    for k in ks:
        e = []
        for _ in range(draws):
            i = rng.permutation(len(ym))
            f = fit_factor(ym[i[:k]], pm[i[:k]])
            e.append(np.abs(pm[i[k:]] * f - ym[i[k:]]).mean())
        out[str(k)] = {"mae_g_median": round(float(np.median(e)), 1),
                       "mae_g_range_90pct": [round(float(v), 1) for v in np.percentile(e, [5, 95])]}
    return out


def constant_baseline(y: np.ndarray, draws: int = 500, seed: int = 0) -> dict:
    """No model: weigh SITE_PLATES random plates and guess their median for every other plate."""
    rng = np.random.default_rng(seed)
    maes = []
    for _ in range(draws):
        i = rng.permutation(len(y))
        maes.append(np.abs(np.median(y[i[:SITE_PLATES]]) - y[i[SITE_PLATES:]]).mean())
    return {"mae_g": round(float(np.median(maes)), 1),
            "what": f"no model: the median of {SITE_PLATES} weighed plates guessed for every other plate"}


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    e = p - y
    return {"n": int(len(y)), "mae_g": round(float(np.abs(e).mean()), 1), "median_ae_g": round(float(np.median(np.abs(e))), 1),
            "bias_g": round(float(e.mean()), 1), "mean_true_g": round(float(y.mean()), 1),
            "correlation": round(float(np.corrcoef(y, p)[0, 1]), 2) if len(y) > 2 else None}


def framing_site_adaptation(hf: list[dict], got: dict, model_dir: str, sizes=(0, 50, 20), seed: int = 0) -> dict:
    """The framing check, retrained the way a new site would (ml.framing.fit_site) on photos from the
    Food Waste Dataset's 12 training meals, then scored once on its 4 test meals: normal photos and
    re-framings. Run with all 215 training photos and with random subsets of 50 and 20 (the sizes the
    setup guide asks for). Test meals never enter training; folds inside fit_site are by meal."""
    import random

    from ml.framing import PROBES, _embedder, _embed_all, fit_site, reframe, summarise, warns

    embed = _embedder(Path(model_dir) / "mass_finetuned.pt")
    train = [r for r in hf if r["key"].startswith("train/")]
    test = [r for r in hf if r["key"].startswith("test/")]
    ims, names, meal, err = [], [], [], []
    for r in test:
        im = r["load"]().convert("RGB")
        for name, p in PROBES.items():
            ims.append(reframe(im, **p))
            names.append(name)
            meal.append(r["group"])
            err.append(abs(float(got[r["key"]]["read_g"]) - r["true_g"]) if name == "untouched" else np.nan)
    x = _embed_all(embed, ims)[0]
    names, meal, err = np.array(names), np.array(meal), np.array(err)
    u = names == "untouched"
    out = {"what": "the framing check retrained on photos of the 12 training meals from the new site (no labels), "
                   "limits chosen out-of-fold by meal; scored once on the 4 test meals (160 photos, each also "
                   "re-framed 4 ways). mae_g_* compare the model's error on normal test photos the check "
                   "warns on vs passes.", "runs": {}}
    for size in sizes:
        pick = train if not size else random.Random(seed).sample(train, size)
        mean, scale, ridge, limits, oof = fit_site(embed, [r["load"]() for r in pick], [r["group"] for r in pick])
        pred = ((x - mean) / scale) @ ridge.coef_.T + ridge.intercept_
        w = warns(pred, **limits)
        out["runs"][str(len(pick))] = {
            "photos": len(pick), "meals": len({r["group"] for r in pick}), "limits": limits,
            "train_out_of_fold": oof, "test": summarise(pred, names, limits, abs_err=err),
            "test_false_alarms_per_meal": {m: round(float(w[u & (meal == m)].mean()), 3) for m in sorted(set(meal))}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/base")
    ap.add_argument("--limit", type=int, default=0, help="per dataset (0 = all), for a smoke test")
    args = ap.parse_args()

    hf, lf = hf_rows(args.limit), lefood_rows(args.limit)
    got = read_all(hf + lf, args.model_dir)
    out: dict = {"what": "the shipped model, unchanged, on leftovers weighed by other teams (four-turn average, "
                         "no site calibration unless stated)", "model_dir": args.model_dir}

    # --- Food Waste Dataset: overhead photos of real leftovers
    y = np.array([r["true_g"] for r in hf])
    p = np.array([float(got[r["key"]]["read_g"]) for r in hf])
    groups = np.array([r["group"] for r in hf])
    meals = sorted(set(groups))
    ym = np.array([y[groups == m][0] for m in meals])
    pm = np.array([p[groups == m].mean() for m in meals])
    spread = [float(np.std(p[groups == m]) / max(1.0, p[groups == m].mean())) for m in meals]
    ok = np.array([str(got[r["key"]]["framing_ok"]) == "1" for r in hf])
    out["foodwaste_hf"] = {
        "source": "AI Service Centre Berlin-Brandenburg / HPI (2025), Food Waste Dataset, CC BY 4.0",
        "what": "after-meal photos from above; truth = grams scraped off the plate and weighed",
        "per_photo": summary(y, p),
        "per_meal": {**summary(ym, pm), "what": "readings of all photos of a meal averaged; 16 meals"},
        "same_plate_spread": {"median_relative_sd": round(float(np.median(spread)), 3),
                              "what": "how much the reading moves between photos of the same plate"},
        "framing_warned": round(float(1 - ok.mean()), 3),
        "per_photo_framing_ok_only": summary(y[ok], p[ok]) if ok.sum() > 2 else None,
        "site_correction": site_correction(ym, pm) if len(ym) > SITE_PLATES else None,
        "one_photo_per_meal_raw": one_photo_per_meal(y, p, groups),
        "leave_one_meal_out": leave_one_meal_out(y, p, groups),
        "plates_needed": {**plates_needed(ym, pm), "what": "per-meal error on the meals not weighed, after a factor "
                                                            "fitted on k weighed meals (500 random draws)"},
        "baseline_mean_of_other_meals": {
            "per_meal_mae_g": round(float(np.abs(np.array([np.delete(ym, i).mean() for i in range(len(ym))]) - ym).mean()), 1),
            "what": "no model: guess each meal's leftover as the average of the other 15 meals"},
        "framing_problems": {k: int(n) for k, n in zip(*np.unique(
            [got[r["key"]]["framing_problem"] or "ok" for r in hf], return_counts=True))},
    }

    # --- LeFood-Set: before/after pairs at 45 degrees, single items
    pairs = {}
    for r in lf:
        pairs.setdefault(r["group"], {})[r["source"].split("_")[1]] = r
    both = [v for v in pairs.values() if "before" in v and "after" in v]
    yb = np.array([v["before"]["true_g"] for v in both])
    ya = np.array([v["after"]["true_g"] for v in both])
    pb = np.array([float(got[v["before"]["key"]]["read_g"]) for v in both])
    pa = np.array([float(got[v["after"]["key"]]["read_g"]) for v in both])
    lvl = np.array([v["after"]["observer_level"] for v in both])
    fr_ok = np.array([str(got[v["after"]["key"]]["framing_ok"]) == "1" and str(got[v["before"]["key"]]["framing_ok"]) == "1"
                      for v in both])
    true_share = np.clip(ya / np.maximum(yb, 1), 0, 1)
    model_share = np.clip(pa / np.maximum(pb, 1), 0, 1)
    observer_share = np.array([OBSERVER_SHARE[int(v)] for v in lvl])
    eaten_some = (yb - ya) >= 5
    clean = ya == 0
    from scipy.stats import spearmanr

    out["lefood"] = {
        "source": "Sari, Nakazawa & Wani (2025), LeFood-Set, PLOS ONE 20(5): e0320426, CC BY 4.0",
        "what": "Indonesian hospital food, one item per plate, photographed at 45 degrees before and after eating",
        "pairs": int(len(both)),
        "after_meal": summary(ya, pa),
        "before_meal": summary(yb, pb),
        "less_after_than_before": {"pairs_with_5g_or_more_eaten": int(eaten_some.sum()),
                                   "model_right": round(float(np.mean(pa[eaten_some] < pb[eaten_some])), 3)},
        "share_left": {
            "what": "share of the serving left (after / before): the model's two readings vs a trained observer's "
                    "7-level visual rating, against the scale",
            "model_mae": round(float(np.abs(model_share - true_share).mean()), 3),
            "observer_mae": round(float(np.abs(observer_share - true_share).mean()), 3),
            "model_spearman": round(float(spearmanr(model_share, true_share)[0]), 2),
            "observer_spearman": round(float(spearmanr(observer_share, true_share)[0]), 2),
        },
        "clean_plates": {"n": int(clean.sum()), "median_read_g": round(float(np.median(pa[clean])), 1) if clean.any() else None,
                         "what": "fully eaten plates (0 g left): what the model still reads"},
        "framing_warned_after_photos": round(float(np.mean([str(got[v["after"]["key"]]["framing_ok"]) != "1" for v in both])), 3),
        "framing_problems": {k: int(n) for k, n in zip(*np.unique(
            [got[v["after"]["key"]]["framing_problem"] or "ok" for v in both], return_counts=True))},
        "pairs_framing_ok": int(fr_ok.sum()),
        "after_meal_site_correction": site_correction(ya[ya > 0], pa[ya > 0]) if (ya > 0).sum() > 2 * SITE_PLATES else None,
        "after_meal_baseline_median_of_20": constant_baseline(ya[ya > 0]),
        "share_left_baseline_constant_mae": round(float(np.abs(true_share.mean() - true_share).mean()), 3),
    }

    if not args.limit:
        out["framing_site_adaptation"] = framing_site_adaptation(hf, got, args.model_dir)

    report = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    report["external"] = out
    METRICS.write_text(json.dumps(report, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
