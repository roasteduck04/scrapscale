"""Can the model tell more food from less on the *same* plate?

Usage:  python -m ml.pairs

That is the question a leftover tracker really asks (the served portion vs what came back).
Nutrition5k plates were built one ingredient at a time, photographed and weighed after each
addition, so consecutive dishes in a capture session are often the same plate with a bit more on it.
This takes consecutive test dishes less than PAIR_GAP_S apart (test plates only, never used for
training or model choice) and checks, for each model, whether the predicted change has the right
sign and how close it is in grams. Caveat: here food is added, not eaten, so it is the same question
run backwards, on a plate whose layout changes less than a half-eaten one.

Reads ml/results/test_predictions_both.csv (python -m ml.compare); writes "same_plate_pairs" in
ml/results/metrics.json.
"""

import csv
import json
from pathlib import Path

import numpy as np

from ml.prepare import timestamp

PAIR_GAP_S = 120     # consecutive photos this close are taken to be the same plate
MIN_CHANGE_G = 5     # smaller true changes are within weighing noise; left out of the sign check
PREDICTIONS = Path("ml/results/test_predictions_both.csv")
METRICS = Path("ml/results/metrics.json")


def pairs(rows: list[dict]) -> list[tuple[dict, dict]]:
    rows = sorted(rows, key=lambda r: timestamp(r["dish_id"]))
    return [(a, b) for a, b in zip(rows, rows[1:])
            if timestamp(b["dish_id"]) - timestamp(a["dish_id"]) < PAIR_GAP_S]


def score(pp: list[tuple[dict, dict]], column: str) -> dict:
    true = np.array([float(b["true_g"]) - float(a["true_g"]) for a, b in pp])
    pred = np.array([float(b[column]) - float(a[column]) for a, b in pp])
    clear = np.abs(true) >= MIN_CHANGE_G
    return {
        "pairs": int(len(pp)),
        "pairs_with_change_of_5g_or_more": int(clear.sum()),
        "right_direction": float((np.sign(pred[clear]) == np.sign(true[clear])).mean()),
        "correlation_of_changes": float(np.corrcoef(true, pred)[0, 1]),
        "mae_of_change_g": float(np.abs(pred - true).mean()),
        "median_true_change_g": float(np.median(np.abs(true))),
    }


def main():
    with open(PREDICTIONS, newline="") as f:
        rows = list(csv.DictReader(f))
    pp = pairs(rows)
    result = {"what": f"consecutive test photos < {PAIR_GAP_S} s apart (the same plate with an ingredient "
                      "added); does the predicted change in grams have the right sign, and how close is it",
              "finetuned": score(pp, "finetuned_g"), "frozen": score(pp, "frozen_g")}
    report = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    report["same_plate_pairs"] = result
    METRICS.write_text(json.dumps(report, indent=2))
    for name in ("finetuned", "frozen"):
        r = result[name]
        print(f"{name}: {r['pairs']} pairs | right direction {r['right_direction']:.0%} "
              f"(of {r['pairs_with_change_of_5g_or_more']} with >= {MIN_CHANGE_G} g change) | "
              f"correlation {r['correlation_of_changes']:.2f} | error on the change {r['mae_of_change_g']:.1f} g "
              f"(median true change {r['median_true_change_g']:.0f} g)")


if __name__ == "__main__":
    main()
