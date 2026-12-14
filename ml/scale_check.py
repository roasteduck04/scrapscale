"""Site scale check: fit one correction factor from a few weighed plates, and test that idea.

A model trained on US cafeteria photos can read a site's plates consistently high or low (a bias).
Per-plate errors partly cancel when the dashboard averages many trays; a bias does not. The fix a
pilot can run: weigh about 20 plates on a kitchen scale, photograph them with the site camera,
and multiply every later reading by

    factor = exp(median(log(weighed / predicted)))

(a median, so one mis-weighed plate can't drag it), but only when its 95% bootstrap interval excludes
1.0: with no clear bias, a factor from 20 plates adds noise instead of removing it. scripts/check_scale.py does this for a site.

    python -m ml.scale_check [--plates 20] [--draws 1000]

simulates it on Nutrition5k's test split: it fits the factor on N random test plates, scores the
other plates with and without it, and repeats. Reads ml/results/test_predictions_both.csv (from
python -m ml.compare) and writes "site_scale_check" into ml/results/metrics.json. Nothing here
chooses or changes the model; it measures the pilot procedure.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SMALL_G = 150  # leftover-sized plates, as in ml.train.small_plate_summary
GROUP = 30     # trays averaged per dish decision, as in ml.train.small_plate_summary


def fit_factor(weighed, predicted) -> float:
    """Multiplicative correction from weighed plates: exp(median log ratio)."""
    w, p = np.asarray(weighed, float), np.asarray(predicted, float)
    ok = (w > 0) & (p > 0)
    if ok.sum() == 0:
        return 1.0
    return float(np.exp(np.median(np.log(w[ok] / p[ok]))))


def factor_interval(weighed, predicted, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of the factor, to tell a real bias from noise."""
    w, p = np.asarray(weighed, float), np.asarray(predicted, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(w), size=(draws, len(w)))
    fs = [fit_factor(w[i], p[i]) for i in idx]
    lo, hi = np.percentile(fs, [2.5, 97.5])
    return float(lo), float(hi)


def group_average_error(y, p, idx) -> float:
    """Mean abs error of the average of each row of plates in idx (what a per-dish decision sees)."""
    return float(np.abs(p[idx].mean(1) - y[idx].mean(1)).mean())


def site_factor(weighed, predicted, draws: int = 300) -> float:
    """The rule scripts/check_scale.py follows: use the factor only if its 95% interval excludes 1.0."""
    lo, hi = factor_interval(weighed, predicted, draws=draws)
    return fit_factor(weighed, predicted) if lo > 1.0 or hi < 1.0 else 1.0


MIN_PLATES = 10            # fewer weighed plates than this: too few to say anything
TARGET_HALF_WIDTH_G = 3.0  # once the bias is known this well, more weighing adds little


def leave_one_out(w: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Each plate corrected by a factor fitted on the other plates: an honest estimate of the error after
    correction on plates the factor hasn't seen (the in-sample figure flatters it)."""
    return np.array([p[i] * fit_factor(np.delete(w, i), np.delete(p, i)) for i in range(len(w))])


def site_report(weighed, predicted, max_g: float = SMALL_G, min_plates: int = MIN_PLATES) -> dict:
    """A site's cumulative scale check from every plate weighed so far (scripts/check_scale.py and the
    app's Setup page): the error, the factor, its 95% interval, whether the bias is clear enough to
    correct, the error after correction measured leave-one-out, and how many more plates would pin the
    bias to TARGET_HALF_WIDTH_G. Fitted on plates the model *read* as leftover-sized (under max_g) when
    there are enough: the bias depends on size, leftovers are what the app measures, and the reading is
    what the factor is applied to (selecting on the weighed grams would bias the factor, since readings
    regress towards the mean)."""
    w_all, p_all = np.asarray(weighed, float), np.asarray(predicted, float)
    out: dict = {"plates": int(len(w_all)), "min_plates": min_plates, "ready": len(w_all) >= min_plates}
    if not out["ready"]:
        return out
    keep = p_all < max_g
    w, p = (w_all[keep], p_all[keep]) if keep.sum() >= min_plates else (w_all, p_all)
    f = fit_factor(w, p)
    lo, hi = factor_interval(w, p)
    q = leave_one_out(w, p)
    r = p - w
    sd = float(r.std(ddof=1))
    half = 1.96 * sd / np.sqrt(len(r))
    clear = lo > 1.0 or hi < 1.0
    out.update({
        "fitted_on": "leftover_sized" if len(w) < len(w_all) or keep.all() else "all",
        "max_g": max_g, "plates_fitted": int(len(w)),
        "mae_g": round(float(np.abs(r).mean()), 1), "bias_g": round(float(r.mean()), 1),
        "factor": round(f, 3), "interval": [round(lo, 3), round(hi, 3)], "clear_bias": bool(clear),
        "suggested_factor": round(f, 3) if clear else 1.0,
        "mae_g_after": round(float(np.abs(q - w).mean()), 1), "bias_g_after": round(float((q - w).mean()), 1),
        "mae_g_after_in_sample": round(float(np.abs(p * f - w).mean()), 1),
        "bias_known_to_g": round(float(half), 1), "target_g": TARGET_HALF_WIDTH_G,
        "more_plates_for_target": int(max(0, np.ceil((1.96 * sd / TARGET_HALF_WIDTH_G) ** 2) - len(r)))
                                  if half > TARGET_HALF_WIDTH_G else 0,
    })
    return out


def simulate(y, p, plates: int = 20, draws: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("factor", "mae_before", "mae_after", "small_bias_before", "small_bias_after",
                           "small_group_before", "small_group_after")}
    for _ in range(draws):
        pick = rng.choice(len(y), size=plates, replace=False)
        rest = np.setdiff1d(np.arange(len(y)), pick)
        f = site_factor(y[pick], p[pick])
        yr, pr = y[rest], p[rest]
        small = yr < SMALL_G
        out["factor"].append(f)
        out["mae_before"].append(np.abs(pr - yr).mean())
        out["mae_after"].append(np.abs(pr * f - yr).mean())
        out["small_bias_before"].append((pr - yr)[small].mean())
        out["small_bias_after"].append((pr * f - yr)[small].mean())
        groups = rng.integers(0, small.sum(), size=(50, GROUP))  # same trays before and after
        out["small_group_before"].append(group_average_error(yr[small], pr[small], groups))
        out["small_group_after"].append(group_average_error(yr[small], pr[small] * f, groups))
    a = {k: np.array(v) for k, v in out.items()}
    return {
        "what": f"fit the factor on {plates} random test plates (used only if its 95% interval excludes 1.0), "
                f"score the other plates; repeated {draws} times",
        "share_of_draws_factor_used": float((a["factor"] != 1.0).mean()),
        "plates_weighed": plates, "draws": draws,
        "factor_median": float(np.median(a["factor"])),
        "factor_middle_90pct": [float(x) for x in np.percentile(a["factor"], [5, 95])],
        "mae_g": {"before": float(a["mae_before"].mean()), "after": float(a["mae_after"].mean())},
        f"under_{SMALL_G}g_bias_g": {"before": float(a["small_bias_before"].mean()),
                                    "after": float(a["small_bias_after"].mean())},
        f"under_{SMALL_G}g_{GROUP}_tray_average_error_g": {
            "before": float(a["small_group_before"].mean()), "after": float(a["small_group_after"].mean()),
            "after_worst_5pct_of_draws": float(np.percentile(a["small_group_after"], 95))},
        "share_of_draws_better_on_averages": float((a["small_group_after"] < a["small_group_before"]).mean()),
        "share_of_draws_worse_on_averages": float((a["small_group_after"] > a["small_group_before"]).mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default="ml/results/test_predictions_both.csv")
    ap.add_argument("--column", default="finetuned_g", help="finetuned_g or frozen_g")
    ap.add_argument("--plates", type=int, default=20)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--metrics", default="ml/results/metrics.json")
    args = ap.parse_args()

    with open(args.predictions, newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([float(r["true_g"]) for r in rows])
    p = np.array([float(r[args.column]) for r in rows])
    r = {"model": args.column, **simulate(y, p, args.plates, args.draws)}

    path = Path(args.metrics)
    report = json.loads(path.read_text()) if path.exists() else {}
    report.setdefault("site_scale_check", {})[f"{args.column}_{args.plates}_plates"] = r
    path.write_text(json.dumps(report, indent=2))

    g = r[f"under_{SMALL_G}g_{GROUP}_tray_average_error_g"]
    b = r[f"under_{SMALL_G}g_bias_g"]
    print(f"{args.column}: factor {r['factor_median']:.3f} (90% of draws {r['factor_middle_90pct'][0]:.3f}-"
          f"{r['factor_middle_90pct'][1]:.3f}); used in {r['share_of_draws_factor_used']:.0%} of draws")
    print(f"  per-plate MAE {r['mae_g']['before']:.1f} -> {r['mae_g']['after']:.1f} g")
    print(f"  plates under {SMALL_G} g: bias {b['before']:+.1f} -> {b['after']:+.1f} g; "
          f"{GROUP}-tray average error {g['before']:.1f} -> {g['after']:.1f} g "
          f"(worst 5% of draws {g['after_worst_5pct_of_draws']:.1f} g)")


if __name__ == "__main__":
    main()
