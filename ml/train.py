"""Train a light regression head on cached backbone features to predict food mass (grams).

Usage:  python -m ml.train [--features data/features.npz] [--out data/models]

Compares, on the Nutrition5k test split:
  - median baseline (always predict the training median)
  - ridge regression on log-mass
  - small MLP on log-mass
Picks the best on validation MAE and saves it to <out>: a ridge head as mass_head.npz (plain weights,
no pickle, loads with any library version), an MLP as mass_head.joblib. Writes the metrics to
ml/results/metrics.json (small, committed, quoted in the writeup).
"""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = np.abs(y_pred - y_true)
    return {
        "mae_g": float(err.mean()),
        "median_ae_g": float(np.median(err)),
        "mape_pct": float((err / y_true).mean() * 100),
        "within_20pct": float((err / y_true <= 0.20).mean()),
        "mean_bias_g": float((y_pred - y_true).mean()),
        "median_ratio": float(np.median(y_pred / y_true)),  # 1.03 = reads 3% high on a typical plate
        "n": int(len(y_true)),
    }


SIZE_BUCKETS = [(0, 50), (50, 100), (100, 200), (200, 400), (400, 10_000)]


def by_size(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict]:
    """Error per plate-size bucket: leftovers are mostly small amounts, so the low buckets matter most."""
    out = []
    for lo, hi in SIZE_BUCKETS:
        m = (y_true >= lo) & (y_true < hi)
        if m.any():
            out.append({"grams": f"{lo}-{hi if hi < 10_000 else ''}", **metrics(y_true[m], y_pred[m])})
    return out


def by_predicted_size(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict]:
    """The same buckets, but by what the model *read*: the app only knows its reading, so its "typical
    error" and "tends to read high" hints are looked up here."""
    out = []
    for lo, hi in SIZE_BUCKETS:
        m = (y_pred >= lo) & (y_pred < hi)
        if m.any():
            out.append({"grams": f"{lo}-{hi if hi < 10_000 else ''}", **metrics(y_true[m], y_pred[m])})
    return out


def small_plate_summary(y_true: np.ndarray, y_pred: np.ndarray, below: float = 150, group: int = 30,
                        draws: int = 2000, seed: int = 0) -> dict:
    """Error on leftover-sized plates, per plate and averaged over a group of trays.

    The dashboard reports waste per dish over many trays, so the error that matters for a portion
    decision is the error of a group average, not of one plate.
    """
    m = y_true < below
    rng = np.random.default_rng(seed)
    yt, yp = y_true[m], y_pred[m]
    idx = rng.integers(0, len(yt), size=(draws, group))
    group_err = np.abs(yp[idx].mean(1) - yt[idx].mean(1))
    return {"below_g": below, **metrics(yt, yp), "mean_bias_g": float((yp - yt).mean()),
            f"mean_abs_error_of_{group}_tray_average_g": float(group_err.mean()), "group": group}


def candidates(seed: int) -> dict:
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(256,), alpha=1e-2, learning_rate_init=1e-3,
                         max_iter=500, early_stopping=True, random_state=seed),
        ),
    }


def load(path: str, manifest: str | None = None):
    d = np.load(path, allow_pickle=False)
    X, y, split = d["features"], d["mass_g"], d["split"]
    if manifest and Path(manifest).exists():
        # The manifest is the source of truth for splits, so a re-split needs no re-extraction.
        with open(manifest, newline="") as f:
            by_id = {r["dish_id"]: r["split"] for r in csv.DictReader(f)}
        missing = [i for i in d["dish_id"] if str(i) not in by_id]
        if missing:
            raise SystemExit(f"{len(missing)} cached dishes are not in {manifest}; re-run ml.features")
        split = np.array([by_id[str(i)] for i in d["dish_id"]])
    Xf = d["features_flipped"] if "features_flipped" in d else None
    crop = str(d["crop"]) if "crop" in d else "none"
    rots = [d[k] for k in ("features_rot90", "features_rot180", "features_rot270") if k in d]
    return X, Xf, y, split, str(d["backbone"]), crop, rots


def fit_and_evaluate(X, Xf, y, split, seed: int = 0, rots=()):
    """Fit each candidate head and pick the best on the validation split.

    rots: features of the same images turned 90/180/270 degrees (optional). When given, the app's
    way of predicting (average over the four turns) is the score that matters, so every candidate is
    scored that way on val and test, and each head is tried both with and without the turned copies
    as extra training data. The choice uses val only; test is reported, never used to choose.
    """
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    views = [X] + list(rots)

    def training_set(with_turns: bool):
        X_tr, y_tr = X[tr], y[tr]
        extra = ([Xf] if Xf is not None else []) + (list(rots) if with_turns else [])
        for A in extra:  # flipped / turned copies of training images as augmentation
            X_tr, y_tr = np.concatenate([X_tr, A[tr]]), np.concatenate([y_tr, y[tr]])
        return X_tr, y_tr

    def score(model, mask):
        single = np.expm1(model.predict(X[mask])).clip(min=0)
        avg = np.expm1(np.mean([model.predict(V[mask]) for V in views], axis=0)).clip(min=0)
        return single, avg

    results = {"median_baseline": {
        "val": metrics(y[va], np.full(va.sum(), np.median(y[tr]))),
        "test": metrics(y[te], np.full(te.sum(), np.median(y[tr]))),
    }}
    fitted = {}
    for with_turns in ([False, True] if rots else [False]):
        X_tr, y_tr = training_set(with_turns)
        for base, model in candidates(seed).items():
            name = base + ("" if with_turns or not rots else "_no_turn_augmentation")
            model.fit(X_tr, np.log1p(y_tr))
            (v1, v4), (t1, t4) = score(model, va), score(model, te)
            results[name] = {"val": metrics(y[va], v1), "test": metrics(y[te], t1)}
            if rots:
                results[name]["val_rotation_average"] = metrics(y[va], v4)
                results[name]["test_rotation_average_mae_g"] = metrics(y[te], t4)["mae_g"]
            fitted[name] = model

    key = "val_rotation_average" if rots else "val"
    best = min(fitted, key=lambda n: results[n][key]["mae_g"])
    single, avg = score(fitted[best], te)
    results[best]["test_by_size"] = by_size(y[te], single)
    results[best]["test_small_plates"] = small_plate_summary(y[te], single)
    if rots:
        results[best]["test_rotation_average"] = {
            "what": "average of the predictions over the four quarter turns, as the app runs it",
            **metrics(y[te], avg), "by_size": by_size(y[te], avg), "by_predicted_size": by_predicted_size(y[te], avg),
            "small_plates": small_plate_summary(y[te], avg)}
    return fitted[best], best, results


def save_linear(pipeline, path: Path, backbone: str, crop: str):
    """Fold StandardScaler + Ridge into one weight vector: log1p(grams) = X @ w + b."""
    scaler, ridge = pipeline[0], pipeline[-1]
    w = ridge.coef_ / scaler.scale_
    b = float(ridge.intercept_ - (scaler.mean_ * w).sum())
    np.savez(path, weights=w.astype(np.float64), bias=np.float64(b), backbone=np.array(backbone),
             crop=np.array(crop), name=np.array("ridge"), target=np.array("log1p_grams"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features.npz")
    ap.add_argument("--out", default="data/models")
    ap.add_argument("--metrics", default="ml/results/metrics.json")
    ap.add_argument("--manifest", default="data/manifest.csv", help="splits come from here if it exists")
    args = ap.parse_args()

    X, Xf, y, split, backbone, crop, rots = load(args.features, args.manifest)
    model, best, results = fit_and_evaluate(X, Xf, y, split, rots=rots)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in ("mass_head.npz", "mass_head.joblib"):
        (out / old).unlink(missing_ok=True)
    if best.startswith("ridge"):
        save_linear(model, out / "mass_head.npz", backbone=backbone, crop=crop)
    else:
        joblib.dump({"model": model, "backbone": backbone, "target": "log1p_grams", "name": best,
                     "crop": crop}, out / "mass_head.joblib")

    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    report = json.loads(Path(args.metrics).read_text()) if Path(args.metrics).exists() else {}
    # keep what other scripts wrote (splits, finetuned, robustness, ...) and the earlier crop experiment
    report["frozen_head"] = {**report.get("frozen_head", {}), "backbone": backbone, "preprocessing": f"crop={crop}",
                             "best_on_val": best, "selected_by": "val_rotation_average" if rots else "val",
                             "augmentation": ["horizontal flip"] * (Xf is not None)
                             + ["quarter turns"] * ("no_turn" not in best and bool(rots)),
                             "results": results}
    Path(args.metrics).write_text(json.dumps(report, indent=2))

    for name, r in results.items():
        t, v = r["test"], r.get("val_rotation_average", r["val"])
        print(f"{name:32s} val MAE {v['mae_g']:6.1f} g | test MAE {t['mae_g']:6.1f} g | within 20%: {t['within_20pct']:.0%}")
    print(f"best on validation: {best}; saved to {args.out}")
    if "test_rotation_average" in results[best]:
        r = results[best]["test_rotation_average"]
        print(f"as the app runs it (4-turn average): test MAE {r['mae_g']:.1f} g | within 20%: {r['within_20pct']:.0%} | "
              f"<150 g: {r['small_plates']['mae_g']:.1f} g, 30-tray avg error {r['small_plates']['mean_abs_error_of_30_tray_average_g']:.1f} g")
    for b in results[best]["test_by_size"]:
        print(f"  {b['grams']:>8s} g: n={b['n']:3d}  MAE {b['mae_g']:5.1f} g  bias {b['mean_bias_g']:+6.1f} g  MAPE {b['mape_pct']:5.1f}%")


if __name__ == "__main__":
    main()
