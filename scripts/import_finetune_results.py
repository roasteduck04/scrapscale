"""Bring the GPU notebook's results into the repo.

Usage:  python scripts/import_finetune_results.py path/to/finetune_results.zip

Re-scores the fine-tuned model locally on the test split the way the app runs it (four-turn average,
a few minutes on CPU), compares it with the frozen-feature model scored the same way, and installs it
as data/models/mass_finetuned.pt (which the backend then prefers) only if it is better. Merges the
"finetuned" metrics into ml/results/metrics.json either way.
"""

import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    metrics_path = REPO / "ml" / "results" / "metrics.json"
    report = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    with zipfile.ZipFile(sys.argv[1]) as z:
        names = set(z.namelist())
        for need in ("data/models/mass_finetuned.pt", "ml/results/metrics.json"):
            if need not in names:
                sys.exit(f"{need} missing from the zip; was the notebook run to the end?")
        finetuned = json.loads(z.read("ml/results/metrics.json"))["finetuned"]

        candidate_dir = Path(tempfile.mkdtemp(prefix="finetuned_"))
        with z.open("data/models/mass_finetuned.pt") as src, open(candidate_dir / "mass_finetuned.pt", "wb") as dst:
            shutil.copyfileobj(src, dst)
        if "finetune_log.txt" in names:
            (REPO / "ml" / "results" / "finetune_log.txt").write_bytes(z.read("finetune_log.txt"))

    from ml.evaluate import evaluate_dir

    print("Scoring the fine-tuned model on the test split as the app runs it (a few minutes)...")
    t = evaluate_dir(str(candidate_dir), str(REPO / "data" / "manifest.csv"))
    best = report.get("results", {}).get(report.get("best_on_val", ""), {})
    frozen = best.get("test_rotation_average") or best.get("test")
    # The backend always prefers mass_finetuned.pt, so only install it if it actually beats the
    # frozen-feature model on the same test split, scored the same way.
    better = frozen is None or t["mae_g"] < frozen["mae_g"]
    model_out = REPO / "data" / "models" / ("mass_finetuned.pt" if better else "mass_finetuned.rejected.pt")
    model_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(candidate_dir / "mass_finetuned.pt"), model_out)

    report["finetuned"] = {**finetuned, "test_rotation_average": t, "installed": better}
    if better:  # the app's "± typical error" uses these buckets
        report["finetuned"]["test_by_size"] = t["by_size"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2))

    print(f"fine-tuned (four-turn average) test MAE {t['mae_g']:.1f} g | within 20%: {t['within_20pct']:.0%}")
    print(f"  (notebook, single view: {finetuned['test']['mae_g']:.1f} g)")
    if frozen is not None:
        print(f"frozen-feature {report['best_on_val']} (same scoring): MAE {frozen['mae_g']:.1f} g")
    if better:
        print(f"Installed {model_out.relative_to(REPO)}. Restart the backend to use it.")
    else:
        print(f"Not better, so NOT installed: saved as {model_out.relative_to(REPO)}; the app keeps the current model.")


if __name__ == "__main__":
    main()
