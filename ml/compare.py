"""Is the fine-tuned model really better than the frozen-feature one, or is the gap noise?

Usage:  python -m ml.compare [--model-dir data/models] [--manifest data/manifest.csv] [--draws 10000]
        python -m ml.compare --from-csv     # re-run the statistics on the saved predictions (seconds)
        python -m ml.compare --split val    # the same on validation ("comparison_val"): fair for choosing

Scores both models on the same test photos, the way the app runs them (four-turn average), and
resamples the test plates with replacement (paired bootstrap) to get a 95% interval for the drop in
mean absolute error. Writes ml/results/test_predictions_both.csv and "comparison" in metrics.json.
"""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from ml.predict import MassEstimator

METRICS = Path("ml/results/metrics.json")
OUT_CSV = Path("ml/results/test_predictions_both.csv")


def predict_all(model_dir: str, rows: list[dict]) -> tuple[str, np.ndarray]:
    est = MassEstimator(model_dir)
    preds = []
    for i, r in enumerate(rows):
        preds.append(est.grams(Image.open(r["image"])))
        if i % 100 == 0:
            print(f"  {est.name}: {i}/{len(rows)}", flush=True)
    return est.name, np.array(preds)


def paired_bootstrap(y: np.ndarray, a: np.ndarray, b: np.ndarray, draws: int, seed: int = 0) -> dict:
    """MAE(a) - MAE(b) on resampled plates; positive means b is better."""
    ea, eb = np.abs(a - y), np.abs(b - y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(draws, len(y)))
    diffs = ea[idx].mean(1) - eb[idx].mean(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mae_gain_g": float(ea.mean() - eb.mean()), "ci95_g": [float(lo), float(hi)],
            "share_of_resamples_with_gain": float((diffs > 0).mean()),
            "share_of_plates_closer": float((eb < ea).mean()), "n": int(len(y)), "draws": draws}


def paired_dish_average(y: np.ndarray, a: np.ndarray, b: np.ndarray, draws: int = 1000, below: float = 150,
                        group: int = 30, inner: int = 400, seed: int = 0) -> dict:
    """Error of a 30-plate average of plates under 150 g, model a minus model b, with a 95% interval from
    resampling the plates (paired: both models see the same resampled plates and the same groups).
    Positive means b is better."""
    from ml.train import small_plate_summary

    key = f"mean_abs_error_of_{group}_tray_average_g"
    point = small_plate_summary(y, a, below, group)[key] - small_plate_summary(y, b, below, group)[key]
    m = y < below
    ra, rb = (a - y)[m], (b - y)[m]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        s = rng.integers(0, len(ra), len(ra))
        idx = rng.integers(0, len(ra), (inner, group))
        diffs.append(np.abs(ra[s][idx].mean(1)).mean() - np.abs(rb[s][idx].mean(1)).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"dish_average_gain_g": float(point), "ci95_g": [float(lo), float(hi)], "n_plates": int(m.sum()),
            "draws": draws}


DEC8 = Path("ml/results/experiments/shipped_dec8/test_predictions_both.csv")


def paired_extras(test_csv: Path, draws: int):
    """The app's model against the Dec 8 model (per plate and on dish averages) and against the frozen
    head on dish averages, on the same test plates. Writes "comparison_paired" in metrics.json."""
    with open(test_csv, newline="") as f:
        now = {r["dish_id"]: r for r in csv.DictReader(f)}
    ids = sorted(now)
    y = np.array([float(now[i]["true_g"]) for i in ids])
    ft = np.array([float(now[i]["finetuned_g"]) for i in ids])
    frozen = np.array([float(now[i]["frozen_g"]) for i in ids])
    out = {"what": "paired comparisons on the 502 test plates; gains are positive when the app's model is better",
           "vs_frozen_head": {"dish_average": paired_dish_average(y, frozen, ft, draws=min(draws, 1000))}}
    if DEC8.exists():
        with open(DEC8, newline="") as f:
            old = {r["dish_id"]: float(r["finetuned_g"]) for r in csv.DictReader(f)}
        dec8 = np.array([old[i] for i in ids])
        out["vs_dec8_model"] = {"model": "facebook/dinov2-small fine-tuned (calibrated), shipped Dec 8",
                                "per_plate": paired_bootstrap(y, dec8, ft, draws),
                                "dish_average": paired_dish_average(y, dec8, ft, draws=min(draws, 1000))}
    report = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    report["comparison_paired"] = out
    METRICS.write_text(json.dumps(report, indent=2))
    d = out["vs_frozen_head"]["dish_average"]
    print(f"vs frozen head, 30-plate average: gain {d['dish_average_gain_g']:+.1f} g (95% CI {d['ci95_g'][0]:+.1f} to {d['ci95_g'][1]:+.1f})")
    if "vs_dec8_model" in out:
        pp, da = out["vs_dec8_model"]["per_plate"], out["vs_dec8_model"]["dish_average"]
        print(f"vs Dec 8 model: per plate gain {pp['mae_gain_g']:+.1f} g (95% CI {pp['ci95_g'][0]:+.1f} to {pp['ci95_g'][1]:+.1f}); "
              f"30-plate average gain {da['dish_average_gain_g']:+.1f} g (95% CI {da['ci95_g'][0]:+.1f} to {da['ci95_g'][1]:+.1f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="data/models")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--from-csv", action="store_true", help=f"reuse {OUT_CSV} instead of predicting again")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args()
    out_csv = OUT_CSV if args.split == "test" else OUT_CSV.with_name("val_predictions_both.csv")
    key = "comparison" if args.split == "test" else "comparison_val"
    if args.from_csv:
        with open(out_csv, newline="") as f:
            saved = list(csv.DictReader(f))
        y = np.array([float(r["true_g"]) for r in saved])
        frozen = np.array([float(r["frozen_g"]) for r in saved])
        ft = np.array([float(r["finetuned_g"]) for r in saved])
        names = json.loads(METRICS.read_text()).get(key, {}) if METRICS.exists() else {}
        report_and_save(y, frozen, ft, names.get("frozen", {}).get("model", "frozen"),
                        names.get("finetuned", {}).get("model", "fine-tuned"), args.draws, key, args.split)
        if args.split == "test":
            paired_extras(out_csv, args.draws)
        return

    model_dir = Path(args.model_dir)
    if not (model_dir / "mass_finetuned.pt").exists() or not (model_dir / "mass_head.npz").exists():
        raise SystemExit(f"{model_dir} needs both mass_finetuned.pt and mass_head.npz")
    with open(args.manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    y = np.array([float(r["mass_g"]) for r in rows])

    frozen_dir = Path(tempfile.mkdtemp(prefix="frozen_only_"))
    shutil.copy(model_dir / "mass_head.npz", frozen_dir)  # without the .pt the estimator uses the head
    try:
        frozen_name, frozen = predict_all(str(frozen_dir), rows)
    finally:
        shutil.rmtree(frozen_dir, ignore_errors=True)
    ft_name, ft = predict_all(str(model_dir), rows)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dish_id", "true_g", "frozen_g", "finetuned_g"])
        for r, a, b in zip(rows, frozen, ft):
            w.writerow([r["dish_id"], f"{float(r['mass_g']):.1f}", f"{a:.1f}", f"{b:.1f}"])

    report_and_save(y, frozen, ft, frozen_name, ft_name, args.draws, key, args.split)
    if args.split == "test":
        paired_extras(out_csv, args.draws)


def report_and_save(y, frozen, ft, frozen_name: str, ft_name: str, draws: int, key: str = "comparison",
                    split: str = "test"):
    from ml.train import small_plate_summary

    # small_plates includes the error of a 30-tray average of leftover-sized plates: what a dish
    # decision on the dashboard rests on, where bias matters more than scatter.
    result = {"what": f"frozen-feature head vs fine-tuned, both four-turn averaged, same {split} plates; "
                      "paired bootstrap over plates",
              "frozen": {"model": frozen_name, "mae_g": float(np.abs(frozen - y).mean()),
                         "small_plates": small_plate_summary(y, frozen)},
              "finetuned": {"model": ft_name, "mae_g": float(np.abs(ft - y).mean()),
                            "small_plates": small_plate_summary(y, ft)},
              **paired_bootstrap(y, frozen, ft, draws)}
    report = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    report[key] = result
    # Keep the shipped model's headline numbers in step with what the app runs (e.g. after ml.calibrate).
    from ml.train import by_predicted_size, by_size, metrics as score

    ft_block = report.setdefault("finetuned", {})
    field = "test_rotation_average" if split == "test" else "val_rotation_average"
    if "calibrated" in ft_name and "uncalibrated" not in ft_block.get(field, {}).get("model", "x")             and f"{field}_uncalibrated" not in ft_block and field in ft_block:
        ft_block[f"{field}_uncalibrated"] = ft_block[field]
    ft_block[field] = {"model": ft_name, "what": "four-turn average, as the app runs it", **score(y, ft),
                       "by_size": by_size(y, ft), "by_predicted_size": by_predicted_size(y, ft),
                       "small_plates": small_plate_summary(y, ft)}
    if split == "val":
        # The app's "± typical error" and the advice's bias allowance come from these validation residuals,
        # bucketed by what the model read; test plates stay out of the app's behaviour entirely.
        from ml.train import by_predicted_size

        report["error_tables"] = {
            "what": "validation residuals by the model's reading, four-turn average, as the app runs it",
            "finetuned": {"model": ft_name, "by_predicted_size": by_predicted_size(y, ft)},
            "frozen": {"model": frozen_name, "by_predicted_size": by_predicted_size(y, frozen)}}
    METRICS.write_text(json.dumps(report, indent=2))

    lo, hi = result["ci95_g"]
    for name in ("frozen", "finetuned"):
        sp = result[name]["small_plates"]
        print(f"{split} {name}: plates under {sp['below_g']} g: per plate {sp['mae_g']:.1f} g, bias {sp['mean_bias_g']:+.1f} g, "
              f"{sp['group']}-tray average {sp['mean_abs_error_of_30_tray_average_g']:.1f} g (n={sp['n']})")
    print(f"frozen {result['frozen']['mae_g']:.1f} g -> fine-tuned {result['finetuned']['mae_g']:.1f} g: "
          f"gain {result['mae_gain_g']:.1f} g (95% CI {lo:.1f} to {hi:.1f} g); "
          f"fine-tuned closer on {result['share_of_plates_closer']:.0%} of plates")


if __name__ == "__main__":
    main()
