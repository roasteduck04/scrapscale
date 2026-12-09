"""Bring the GPU notebook's results into the repo.

Usage:  python scripts/import_finetune_results.py path/to/finetune_results.zip

Re-scores the fine-tuned model locally the way the app runs it (four-turn average, a few minutes on
CPU). It is *chosen* on the validation split, against the frozen-feature model scored the same way,
and installed as data/models/mass_finetuned.pt (which the backend then prefers) only if it is better
there. Test numbers are reported but never used to choose. Merges the "finetuned" metrics into
ml/results/metrics.json either way.
"""

import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def ship_half_precision(src: Path, dst: Path):
    """Copy the model into models/ (committed, and copied into the Docker image) at float16: half
    the size (~44 MB for DINOv2-small, under GitHub's 100 MB file limit; a base model
    is 174 MB, so it goes to a release asset instead, see scripts/fetch_model.py) and no measurable change in grams."""
    import torch

    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    ckpt["state_dict"] = {k: v.half() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, dst)
    print(f"Shipped a float16 copy to {dst.relative_to(REPO)} ({dst.stat().st_size / 1e6:.0f} MB); commit it.")


def main():
    """Unpack the notebook's zip, score its model on val and test as the app runs it, install it only if
    it beats the frozen-feature model on validation, and merge the metrics."""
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

    print("Scoring the fine-tuned model on val and test as the app runs it (a few minutes)...")
    manifest = str(REPO / "data" / "manifest.csv")
    v = evaluate_dir(str(candidate_dir), manifest, "val")
    t = evaluate_dir(str(candidate_dir), manifest, "test")
    head = report.get("frozen_head", report)  # older metrics files kept these keys at the top level
    best = head.get("results", {}).get(head.get("best_on_val", ""), {})
    frozen_val = best.get("val_rotation_average") or best.get("val")
    frozen = best.get("test_rotation_average") or best.get("test")
    # The backend always prefers mass_finetuned.pt, so only install it if it beats the frozen-feature
    # model on the validation split, scored the same way.
    better = frozen_val is None or v["mae_g"] < frozen_val["mae_g"]
    model_out = REPO / "data" / "models" / ("mass_finetuned.pt" if better else "mass_finetuned.rejected.pt")
    model_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(candidate_dir / "mass_finetuned.pt"), model_out)

    if better:
        import torch

        small = "dinov2-small" in torch.load(model_out, map_location="cpu", weights_only=True)["backbone"]
        # A small model is committed in models/ (the fallback); a larger one is over GitHub's 100 MB file
        # limit, so it goes to models/base/ (gitignored) and must be published as a release asset with
        # its SHA-256 in scripts/fetch_model.py. Never overwrite the committed fallback with it.
        dest = REPO / "models" / ("mass_finetuned.pt" if small else "base/mass_finetuned.pt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        ship_half_precision(model_out, dest)
        if not small:
            print(f"Wrote {dest.relative_to(REPO)}: upload it as a release asset and update scripts/fetch_model.py.")
        # a calibration belongs to the model it was fitted on: drop the old one
        for d in (REPO / "data" / "models", REPO / "models"):
            (d / "mass_finetuned.calibration.json").unlink(missing_ok=True)
        print("Removed the old calibration; run `python -m ml.calibrate` for the new model.")

    report["finetuned"] = {**finetuned, "val_rotation_average": {k: v[k] for k in v if k not in ("by_size", "small_plates")},
                           "test_rotation_average": t, "installed": better, "selected_by": "val_rotation_average"}
    if finetuned.get("labels") != "raw grams" and "single_view" in finetuned:
        report["finetuned"]["single_view"]["note"] = (
            "From a notebook run whose scoring rounded labels through float32 log grams, so a few plates of "
            "exactly 100/200/400 g sit one bucket low in test_by_size (fixed in ml/finetune.py since). "
            "The four-turn numbers (test_rotation_average) use the raw labels.")
    if better:  # the app's "± typical error" uses these buckets
        report["finetuned"]["test_by_size"] = t["by_size"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2))

    print(f"fine-tuned (four-turn average): val MAE {v['mae_g']:.1f} g | test MAE {t['mae_g']:.1f} g | within 20%: {t['within_20pct']:.0%}")
    sv = finetuned.get("single_view", finetuned)  # older zips kept these at the top level
    print(f"  (notebook, single view: test MAE {sv['test']['mae_g']:.1f} g)")
    for r in finetuned.get("seeds", []):
        print(f"  seed {r['seed']}: val {r['val_best_mae_g']:.1f} g | test {r['test_mae_g']:.1f} g (single view)")
    if frozen is not None:
        print(f"frozen-feature {head['best_on_val']} (same scoring): val MAE {frozen_val['mae_g']:.1f} g | test MAE {frozen['mae_g']:.1f} g")
    if better:
        print(f"Installed {model_out.relative_to(REPO)}. Restart the backend to use it.")
    else:
        print(f"Not better, so NOT installed: saved as {model_out.relative_to(REPO)}; the app keeps the current model.")


if __name__ == "__main__":
    main()
