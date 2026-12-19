"""The shipped model on real leftovers, weighed by other people: no new training, no tuning.

Usage:
    python scripts/download_external.py           # the two datasets below, ~180 MB, into data/external/
    python -m ml.external_eval [--model-dir models/base] [--limit N]

Nutrition5k (what the model learned on) has full plates. These two public datasets have plates after
a meal, weighed on a scale, photographed by other teams with their own cameras:

  * Food Waste Dataset (AI Service Centre Berlin-Brandenburg / HPI, 2025, CC BY 4.0): 16 meals from a
    catering test kitchen in Germany (its company supplies care homes), each photographed 12-40 times from above after eating,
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


def app_rule_leave_one_meal_out(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> dict:
    """The app's own scale check (ml.scale_check.site_report: fitted on readings under 150 g, applied only
    when its 95% interval excludes 1.0) fitted on every photo of the other meals, applied to the held-out
    meal's photos. Error per photo, on all of them, on the plates weighed under 150 g and on the larger ones
    (the factor is fitted on small readings but the app applies it to every reading; this checks the large
    plates aren't made worse)."""
    from ml.scale_check import site_report

    q = p.copy()
    factors = []
    for m in sorted(set(groups)):
        out = groups == m
        f = site_report(y[~out], p[~out])["suggested_factor"]
        factors.append(f)
        q[out] = p[out] * f
    small = y < 150
    return {"all_photos": summary(y, q), "photos_under_150g": summary(y[small], q[small]),
            "uncorrected_under_150g": summary(y[small], p[small]),
            "photos_150g_and_over": summary(y[~small], q[~small]),
            "uncorrected_150g_and_over": summary(y[~small], p[~small]),
            "factor_range": [round(float(min(factors)), 3), round(float(max(factors)), 3)]}


def range_coverage(y: np.ndarray, p: np.ndarray, groups: np.ndarray, fit: dict) -> dict:
    """How often the app's 80% range holds the scale's grams on another site's real leftovers: as shipped
    (widths fitted on Nutrition5k validation), after the leave-one-meal-out scale correction, and with
    the widths also re-fitted on the other meals' photos (what a site could do from its weighed plates).
    The range is reading ×/÷ exp(q) on log1p grams, one q under 150 g and one from 150 g (as the app)."""
    from ml.scale_check import site_report

    def inside(true, read, q_small, q_big):
        q = np.where(read < 150, q_small, q_big)
        lg = np.log1p(np.maximum(read, 0.0))
        return (true >= np.maximum(0.0, np.expm1(lg - q))) & (true <= np.expm1(lg + q))

    qs, qb = fit["below_150"]["q_log"], fit["from_150"]["q_log"]
    corrected, refit = np.zeros(len(y), bool), np.zeros(len(y), bool)
    for m in sorted(set(groups)):
        out = groups == m
        f = site_report(y[~out], p[~out])["suggested_factor"]
        corrected[out] = inside(y[out], p[out] * f, qs, qb)
        # widths re-fitted on the other meals, after their own correction: the 80th percentile of the
        # absolute log error, per reading group (falls back to the shipped width with under 10 photos)
        r, t = p[~out] * f, y[~out]
        res = np.abs(np.log1p(t) - np.log1p(r))
        q2 = [float(np.quantile(res[sel], 0.8)) if sel.sum() >= 10 else q0
              for sel, q0 in ((r < 150, qs), (r >= 150, qb))]
        refit[out] = inside(y[out], p[out] * f, *q2)
    raw = inside(y, p, qs, qb)
    per_meal = lambda ok: float(np.mean([ok[groups == m].mean() for m in sorted(set(groups))]))  # noqa: E731
    return {"what": "share of photos whose scale grams fall inside the app's 80% range (per photo; per meal = "
                    "each meal counted once)",
            "as_shipped": round(float(raw.mean()), 3), "as_shipped_per_meal": round(per_meal(raw), 3),
            "after_scale_check": round(float(corrected.mean()), 3),
            "after_scale_check_per_meal": round(per_meal(corrected), 3),
            "widths_refitted_on_site": round(float(refit.mean()), 3),
            "widths_refitted_on_site_per_meal": round(per_meal(refit), 3)}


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


def _probe_set(embed, rows: list[dict]):
    """Each test photo as taken plus its PROBES re-framings, embedded once."""
    from ml.framing import PROBES, _embed_all, reframe

    ims, names = [], []
    for r in rows:
        im = r["load"]().convert("RGB")
        for name, p in PROBES.items():
            ims.append(reframe(im, **p))
            names.append(name)
    return _embed_all(embed, ims)[0], np.array(names)


def _score(e: dict, xt: np.ndarray, names: np.ndarray, margin: float) -> dict:
    from ml.framing import PROBES, fit_site_from, warns

    mean, scale, ridge, limits, _ = fit_site_from(e, margin=margin)
    w = warns(((xt - mean) / scale) @ ridge.coef_.T + ridge.intercept_, **limits)
    return {name: float(w[names == name].mean()) for name in PROBES}


def _spread(runs: list[dict]) -> dict:
    return {k: {"median": round(float(np.median([r[k] for r in runs])), 3),
                "range_80pct": [round(float(v), 3) for v in np.percentile([r[k] for r in runs], [10, 90])]}
            for k in runs[0]}


SITE_MARGINS = (1.0, 1.25, 1.5)
MAX_FALSE_ALARMS = 0.10  # rule for picking the margin, written before the results


def framing_site_experiment(hf: list[dict], lf: list[dict], model_dir: str, draws: int = 20, seed: int = 0) -> dict:
    """The framing check retrained per site (ml.framing.fit_site), as the app's Setup page does, scored
    on photos of plates it never saw, over many random draws of the site's photos (one draw can be lucky).

    * LeFood-Set: one fixed tripod camera and 524 distinct plates, so "N photos from the stand" really is
      N different plates. Pool of 150 plates to draw from, 150 other plates to test on.
    * Food Waste Dataset: only 16 distinct plates (12 to draw photos from, 4 to test on), each photographed
      many times: a site with little variety.

    Margin: the warning limits picked out-of-fold can be widened by a margin. Rule fixed before the
    results: use the smallest margin in SITE_MARGINS whose median false-alarm rate on LeFood's test plates
    with 50 site photos is at most MAX_FALSE_ALARMS; the Food Waste Dataset is then only reported."""
    from ml.framing import _embedder, site_embeddings, subset

    embed = _embedder(Path(model_dir) / "mass_finetuned.pt")
    rng = np.random.default_rng(seed)
    cache = EXT / "framing_site_cache"  # embeddings take ~30 min on a CPU; the draws and fits don't

    def cached(name, make):
        f = cache / f"{name}.npz"
        if f.exists():
            return dict(np.load(f, allow_pickle=False))
        d = make()
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(f, **d)
        return d

    out: dict = {"what": framing_site_experiment.__doc__.split("\n\n")[0].replace("\n    ", " "),
                 "draws": draws, "margins": list(SITE_MARGINS), "rule": f"smallest margin with median false alarms "
                 f"<= {MAX_FALSE_ALARMS:.0%} on LeFood test plates with 50 site photos"}

    after = [r for r in lf if r["source"] == "lefood_after"]
    order = rng.permutation(len(after))
    pool, test = [after[i] for i in order[:150]], [after[i] for i in order[150:300]]
    e = cached("lefood_pool", lambda: site_embeddings(embed, [r["load"]() for r in pool], [r["group"] for r in pool]))
    t = cached("lefood_test", lambda: dict(zip(("x", "names"), _probe_set(embed, test))))
    xt, nt = t["x"], t["names"]
    lefood = {}
    for size in (20, 50, 100):
        for m in SITE_MARGINS:
            runs = [_score(subset(e, rng.choice(len(pool), size, replace=False)), xt, nt, m) for _ in range(draws)]
            lefood[f"{size}_photos_margin_{m}"] = _spread(runs)
    out["lefood"] = lefood
    ok = [m for m in SITE_MARGINS if lefood[f"50_photos_margin_{m}"]["untouched"]["median"] <= MAX_FALSE_ALARMS]
    out["chosen_margin"] = ok[0] if ok else None

    train = [r for r in hf if r["key"].startswith("train/")]
    test = [r for r in hf if r["key"].startswith("test/")]
    e = cached("hf_pool", lambda: site_embeddings(embed, [r["load"]() for r in train], [r["group"] for r in train]))
    t = cached("hf_test", lambda: dict(zip(("x", "names"), _probe_set(embed, test))))
    xt, nt = t["x"], t["names"]
    german = {}
    for size in (20, 50, len(train)):
        for m in sorted({1.0, out["chosen_margin"] or 1.0}):
            runs = [_score(subset(e, rng.choice(len(train), size, replace=False)), xt, nt, m)
                    for _ in range(draws if size < len(train) else 1)]
            german[f"{size}_photos_margin_{m}"] = _spread(runs)
    out["foodwaste_hf"] = german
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
        "app_rule_leave_one_meal_out": app_rule_leave_one_meal_out(y, p, groups),
        "range_80_coverage": range_coverage(y, p, groups, json.loads(METRICS.read_text())["analysis"]["range_80"]["fit"]),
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
        out["framing_site"] = framing_site_experiment(hf, lf, args.model_dir)

    report = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    report["external"] = out
    METRICS.write_text(json.dumps(report, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
