"""Apply the second-round selection rule (docs/MODEL.md) to the experiments' predictions.

Usage:  python -m ml.experiments [--dir ml/results/experiments]

Expects <dir>/<experiment>/predictions_seed<N>.csv (from each Kaggle experiment's
experiment_results.zip). Candidates: every run, every experiment's seed ensemble (mean of the log
predictions), the shipped model (its calibration undone, so it is recalibrated like the others) and
the frozen-feature head. Each is calibrated on validation as ml/calibrate.py does. The choice uses
validation only; test numbers are computed afterwards and reported for every candidate. Writes
"experiments_round2" into ml/results/metrics.json.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ml.calibrate import apply, cross_validated, fit
from ml.train import metrics, small_plate_summary

METRICS = Path("ml/results/metrics.json")
SHIPPED_COST = 1.0  # DINOv2-small at 224 px
SHIPPED_DEC8_CALIBRATION = (1.0333416698399507, -0.20013856110869566)  # loglin a, b of the Dec 8 model
MAX_COST = 4.0
PER_PLATE_SLACK_G = 1.0
MIN_GAIN_G = 0.3
# The experiments the rule was written for. Anything run later (e.g. b224e30, Dec 9) is scored and
# reported, but can't be chosen: the submission ships the round-2 pick.
ROUND2 = {"s224e15", "s224e30", "b224e15", "s448e15"}


def cost_of(experiment: str) -> float:
    return 4.0 if ("b224" in experiment or "448" in experiment) else 1.0


def truth(manifest: str) -> dict[str, tuple[str, float]]:
    with open(manifest, newline="") as f:
        return {r["dish_id"]: (r["split"], float(r["mass_g"])) for r in csv.DictReader(f) if r["split"] in ("val", "test")}


def read_preds(path: Path, column: str = "pred_g") -> dict[str, float]:
    with open(path, newline="") as f:
        return {r["dish_id"]: float(r[column]) for r in csv.DictReader(f)}


def candidates(exp_dir: Path) -> dict[str, dict]:
    out = {}
    for d in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
        runs = sorted(d.glob("predictions_seed*.csv"))
        preds = [read_preds(r) for r in runs]
        for r, p in zip(runs, preds):
            out[f"{d.name} seed {r.stem[-1]}"] = {"preds": p, "cost": cost_of(d.name)}
        if len(preds) > 1:
            ids = set.intersection(*(set(p) for p in preds))
            ens = {i: float(np.expm1(np.mean([np.log1p(p[i]) for p in preds]))) for i in ids}
            out[f"{d.name} ensemble of {len(preds)}"] = {"preds": ens, "cost": cost_of(d.name) * len(preds)}
    # the model shipped on Dec 8 (its predictions frozen in shipped_dec8/, since the app now runs the
    # round-2 winner): undo its calibration so it is calibrated the same way as every other candidate
    a, b = SHIPPED_DEC8_CALIBRATION
    shipped, frozen = {}, {}
    for name in ("val_predictions_both.csv", "test_predictions_both.csv"):
        path = exp_dir / "shipped_dec8" / name
        for i, g in read_preds(path, "finetuned_g").items():
            shipped[i] = float(np.expm1((np.log1p(g) - b) / a))
        frozen.update(read_preds(path, "frozen_g"))
    out["shipped (s224e15 seed 2, Dec 8)"] = {"preds": shipped, "cost": SHIPPED_COST, "shipped": True}
    out["frozen-feature head"] = {"preds": frozen, "cost": 0.5}
    # amendment (before any experiment result): blend of the shipped model and the frozen head
    out["blend: shipped + frozen head"] = {
        "preds": {i: float(np.expm1((np.log1p(shipped[i]) + np.log1p(frozen[i])) / 2)) for i in shipped if i in frozen},
        "cost": SHIPPED_COST + 0.5}
    return out


def evaluate(cand: dict, gt: dict) -> dict:
    ids = {s: [i for i, (sp, _) in gt.items() if sp == s and i in cand["preds"]] for s in ("val", "test")}
    y = {s: np.array([gt[i][1] for i in ids[s]]) for s in ids}
    p = {s: np.array([cand["preds"][i] for i in ids[s]]) for s in ids}
    cv = {k: cross_validated(k, y["val"], p["val"]) for k in ("none", "scale", "loglin")}
    kind = min(cv, key=lambda k: cv[k]["dish_average_error_g"])
    cal = fit(kind, y["val"], p["val"])
    t = apply(p["test"], cal)
    sp = small_plate_summary(y["test"], t)
    return {"cost": cand["cost"], "calibration": kind, "n_val": len(ids["val"]), "n_test": len(ids["test"]),
            "val_cv": cv[kind],
            "test": {"mae_g": metrics(y["test"], t)["mae_g"], "under_150g_mae_g": sp["mae_g"],
                     "under_150g_bias_g": sp["mean_bias_g"],
                     "dish_average_error_g": sp["mean_abs_error_of_30_tray_average_g"]}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="ml/results/experiments")
    ap.add_argument("--manifest", default="data/manifest.csv")
    args = ap.parse_args()

    gt = truth(args.manifest)
    results = {name: evaluate(c, gt) for name, c in candidates(Path(args.dir)).items()}
    shipped_name = next(n for n in results if n.startswith("shipped"))
    ship = results[shipped_name]["val_cv"]
    in_round2 = {n for n in results if n.split()[0] in ROUND2 or n.startswith(("shipped", "frozen", "blend"))}
    eligible = {n: r for n, r in results.items()
                if n in in_round2 and r["cost"] <= MAX_COST and r["val_cv"]["per_plate_mae_g"] <= ship["per_plate_mae_g"] + PER_PLATE_SLACK_G
                and r["n_val"] == results[shipped_name]["n_val"]}
    best = min(eligible, key=lambda n: eligible[n]["val_cv"]["dish_average_error_g"])
    replace = ship["dish_average_error_g"] - eligible[best]["val_cv"]["dish_average_error_g"] >= MIN_GAIN_G
    decision = best if replace else shipped_name

    print(f"{'candidate':38s} {'cost':>4s} {'cal':>6s} | val CV: dish-avg  per-plate | test: mae  <150g  dish-avg  bias")
    for n, r in sorted(results.items(), key=lambda kv: kv[1]["val_cv"]["dish_average_error_g"]):
        v, t = r["val_cv"], r["test"]
        flag = (" <- chosen" if n == decision else " (reported only: run after the rule)" if n not in in_round2
                else " (not eligible)" if n not in eligible else "")
        print(f"{n:38s} {r['cost']:4.1f} {r['calibration']:>6s} | {v['dish_average_error_g']:13.1f} {v['per_plate_mae_g']:10.1f}"
              f" | {t['mae_g']:9.1f} {t['under_150g_mae_g']:6.1f} {t['dish_average_error_g']:9.1f} {t['under_150g_bias_g']:+5.1f}{flag}")
    print(f"\nrule: best eligible on validation = {best}; replaces the shipped model: {replace}")

    # How well does validation rank candidates for test? (Round-2 candidates only.)
    from scipy.stats import spearmanr

    names = sorted(in_round2)
    rank = {}
    for label, vkey, tkey in (("dish_average", "dish_average_error_g", "dish_average_error_g"),
                              ("per_plate", "per_plate_mae_g", "mae_g")):
        rho, pval = spearmanr([results[n]["val_cv"][vkey] for n in names], [results[n]["test"][tkey] for n in names])
        rank[label] = {"spearman": float(rho), "p": float(pval), "n": len(names)}
        print(f"validation vs test rank correlation, {label}: {rho:.2f} (p = {pval:.2f}, n = {len(names)})")

    report = json.loads(METRICS.read_text())
    report["experiments_round2"] = {"rule": "docs/MODEL.md, 'Second round of experiments'", "chosen": decision,
                                    "best_eligible_on_validation": best, "replaces_shipped": replace,
                                    "validation_vs_test_rank_correlation": rank,
                                    "reported_only": sorted(set(results) - in_round2),
                                    "candidates": results}
    METRICS.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
