"""Bring the GPU notebook's results into the repo.

Usage:  python scripts/import_finetune_results.py path/to/finetune_results.zip

Copies the fine-tuned model to data/models/mass_finetuned.pt (the backend then prefers it) and merges
the notebook's "finetuned" metrics into ml/results/metrics.json next to the CPU results.
"""

import json
import shutil
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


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

        # The backend always prefers mass_finetuned.pt, so only install it if it actually beats the
        # frozen-feature model on the same test split; otherwise keep it aside for reference.
        t = finetuned["test"]
        frozen = report["results"][report["best_on_val"]]["test"] if "results" in report else None
        better = frozen is None or t["mae_g"] < frozen["mae_g"]
        name = "mass_finetuned.pt" if better else "mass_finetuned.rejected.pt"
        model_out = REPO / "data" / "models" / name
        model_out.parent.mkdir(parents=True, exist_ok=True)
        with z.open("data/models/mass_finetuned.pt") as src, open(model_out, "wb") as dst:
            shutil.copyfileobj(src, dst)
        if "finetune_log.txt" in names:
            (REPO / "ml" / "results" / "finetune_log.txt").write_bytes(z.read("finetune_log.txt"))

    report["finetuned"] = {**finetuned, "installed": better}
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2))

    print(f"fine-tuned test MAE {t['mae_g']:.1f} g | MAPE {t['mape_pct']:.1f}% | within 20%: {t['within_20pct']:.0%}")
    if frozen is not None:
        print(f"frozen-feature {report['best_on_val']}: MAE {frozen['mae_g']:.1f} g")
    if better:
        print(f"Installed {model_out.relative_to(REPO)}. Restart the backend to use it.")
    else:
        print(f"Not better, so NOT installed: saved as {model_out.relative_to(REPO)}; the app keeps the current model.")


if __name__ == "__main__":
    main()
