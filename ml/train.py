"""Train a light regression head on cached backbone features to predict food mass (grams).

Usage:  python -m ml.train [--features data/features.npz] [--out data/models]

Compares, on the Nutrition5k test split:
  - median baseline (always predict the training median)
  - ridge regression on log-mass
  - small MLP on log-mass
Picks the best on validation MAE, saves it as <out>/mass_head.joblib, and writes the metrics to
ml/results/metrics.json (small, committed, quoted in the writeup).
"""

import argparse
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
        "n": int(len(y_true)),
    }


SIZE_BUCKETS = [(0, 50), (50, 100), (100, 200), (200, 400), (400, 10_000)]


def by_size(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict]:
    """Error per plate-size bucket: leftovers are mostly small amounts, so the low buckets matter most."""
    out = []
    for lo, hi in SIZE_BUCKETS:
        m = (y_true >= lo) & (y_true < hi)
        if m.any():
            out.append({"grams": f"{lo}-{hi if hi < 10_000 else ''}", **metrics(y_true[m], y_pred[m]),
                        "mean_bias_g": float((y_pred[m] - y_true[m]).mean())})
    return out


def candidates(seed: int) -> dict:
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(256,), alpha=1e-2, learning_rate_init=1e-3,
                         max_iter=500, early_stopping=True, random_state=seed),
        ),
    }


def load(path: str):
    d = np.load(path, allow_pickle=False)
    X, y, split = d["features"], d["mass_g"], d["split"]
    Xf = d["features_flipped"] if "features_flipped" in d else None
    return X, Xf, y, split, str(d["backbone"])


def fit_and_evaluate(X, Xf, y, split, seed: int = 0):
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    X_tr, y_tr = X[tr], y[tr]
    if Xf is not None:  # flipped copies of training images as augmentation
        X_tr, y_tr = np.concatenate([X_tr, Xf[tr]]), np.concatenate([y_tr, y_tr])

    results = {"median_baseline": {
        "val": metrics(y[va], np.full(va.sum(), np.median(y[tr]))),
        "test": metrics(y[te], np.full(te.sum(), np.median(y[tr]))),
    }}
    fitted = {}
    for name, model in candidates(seed).items():
        model.fit(X_tr, np.log1p(y_tr))
        predict = lambda A, m=model: np.expm1(m.predict(A)).clip(min=0)
        results[name] = {"val": metrics(y[va], predict(X[va])), "test": metrics(y[te], predict(X[te]))}
        fitted[name] = model

    best = min(fitted, key=lambda n: results[n]["val"]["mae_g"])
    best_pred = np.expm1(fitted[best].predict(X[te])).clip(min=0)
    results[best]["test_by_size"] = by_size(y[te], best_pred)
    return fitted[best], best, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features.npz")
    ap.add_argument("--out", default="data/models")
    ap.add_argument("--metrics", default="ml/results/metrics.json")
    args = ap.parse_args()

    X, Xf, y, split, backbone = load(args.features)
    model, best, results = fit_and_evaluate(X, Xf, y, split)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "backbone": backbone, "target": "log1p_grams", "name": best},
                Path(args.out) / "mass_head.joblib")

    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    report = {"backbone": backbone, "best_on_val": best, "results": results}
    Path(args.metrics).write_text(json.dumps(report, indent=2))

    for name, r in results.items():
        t = r["test"]
        print(f"{name:16s} test MAE {t['mae_g']:6.1f} g | MAPE {t['mape_pct']:5.1f}% | within 20%: {t['within_20pct']:.0%}")
    print(f"best on validation: {best}; saved to {args.out}/mass_head.joblib")
    for b in results[best]["test_by_size"]:
        print(f"  {b['grams']:>8s} g: n={b['n']:3d}  MAE {b['mae_g']:5.1f} g  bias {b['mean_bias_g']:+6.1f} g  MAPE {b['mape_pct']:5.1f}%")


if __name__ == "__main__":
    main()
