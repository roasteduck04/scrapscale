"""Build notebooks/finetune_gpu.ipynb: a self-contained Kaggle / Colab notebook for the GPU fine-tune.

The notebook embeds the repo's own ml/ code and download script (via %%writefile), so it needs no
GitHub access and always matches the code here. Re-run this script after changing anything in ml/.

Usage:  python scripts/make_gpu_notebook.py [--copy-to DIR]
"""

import argparse
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EMBED = ["ml/__init__.py", "ml/backbone.py", "ml/plate.py", "ml/prepare.py", "ml/train.py", "ml/finetune.py",
         "scripts/download_nutrition5k.py"]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


INTRO = """
# Platewise: GPU fine-tune

Fine-tunes the DINOv2-small food-mass model on Nutrition5k overhead photos (Google Research, CC BY 4.0).
Runs on **Kaggle** or **Google Colab** free GPUs; expect about an hour in total (three seeds).

**Before running**
- **Kaggle:** Settings (right panel) → Accelerator → *GPU T4 x2* or *GPU P100*; and Internet → *On*
  (Internet needs a phone-verified account).
- **Colab:** Runtime → Change runtime type → *T4 GPU*.

Then **Run all**. The last cell packages `finetune_results.zip` (model + metrics + log, about 90 MB):
on Colab it downloads automatically; on Kaggle find it in the Output panel on the right (or under
`/kaggle/working`). Put the zip in the repo folder and run
`python scripts/import_finetune_results.py finetune_results.zip`.
"""

SETUP = """
import os, sys, subprocess
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
ON_COLAB = "google.colab" in sys.modules
WORK = "/kaggle/working/plate-waste" if ON_KAGGLE else "/content/plate-waste" if ON_COLAB else os.path.abspath("plate-waste")
os.makedirs(f"{WORK}/ml", exist_ok=True); os.makedirs(f"{WORK}/scripts", exist_ok=True)
os.chdir(WORK)
print("platform:", "Kaggle" if ON_KAGGLE else "Colab" if ON_COLAB else "local", "| working dir:", WORK)

import torch
assert torch.cuda.is_available(), "No GPU. Kaggle: Settings -> Accelerator -> GPU. Colab: Runtime -> Change runtime type -> T4 GPU."
print("GPU:", torch.cuda.get_device_name(), "| torch", torch.__version__)
for module, package in [("transformers", "transformers"), ("cv2", "opencv-python-headless")]:
    try:
        __import__(module)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)
"""

DOWNLOAD = """
# ~1.45 GB of overhead photos + metadata straight from Google's public bucket (resumable).
!python scripts/download_nutrition5k.py --out data/nutrition5k --workers 32
"""

PREPARE = """
# Same cleaning and split as the repo: 2,467 train / 276 val (whole capture sessions) / 502 test.
!python -m ml.prepare
"""

TRAIN = """
# Fine-tune with three seeds (~13 min each on a T4). Each prints validation error per epoch and keeps
# its best epoch. The seed with the lowest validation error is kept; test error is only reported.
import json, shutil
SEEDS = [0, 1, 2]
open("finetune_log.txt", "w").close()
for seed in SEEDS:
    !echo "=== seed {seed} ===" | tee -a finetune_log.txt
    !python -m ml.finetune --epochs 15 --batch 32 --seed {seed} --out data/models/seed{seed} --metrics ml/results/metrics_seed{seed}.json 2>&1 | grep -v -i warning | tee -a finetune_log.txt
runs = {s: json.load(open(f"ml/results/metrics_seed{s}.json"))["finetuned"] for s in SEEDS}
best = min(SEEDS, key=lambda s: runs[s]["single_view"]["val_best_mae_g"])
shutil.copy(f"data/models/seed{best}/mass_finetuned.pt", "data/models/mass_finetuned.pt")
report = {"finetuned": {**runs[best], "chosen_from_seeds": "lowest single-view val MAE",
                        "seeds": [{"seed": s, "val_best_mae_g": runs[s]["single_view"]["val_best_mae_g"],
                                   "test_mae_g": runs[s]["single_view"]["test"]["mae_g"]} for s in SEEDS]}}
json.dump(report, open("ml/results/metrics.json", "w"), indent=2)
print(json.dumps(report["finetuned"]["seeds"], indent=1), "-> kept seed", best)
"""

PACKAGE = """
import json, zipfile
with zipfile.ZipFile("finetune_results.zip", "w") as z:
    for f in ["data/models/mass_finetuned.pt", "ml/results/metrics.json", "finetune_log.txt"]:
        z.write(f)
print(json.dumps(json.load(open("ml/results/metrics.json"))["finetuned"]["single_view"]["test"], indent=2))
print("zip:", os.path.abspath("finetune_results.zip"), round(os.path.getsize("finetune_results.zip") / 1e6), "MB")
if ON_KAGGLE:
    import shutil; shutil.copy("finetune_results.zip", "/kaggle/working/finetune_results.zip")
    print("Kaggle: download it from the Output panel (/kaggle/working/finetune_results.zip).")
if ON_COLAB:
    from google.colab import files; files.download("finetune_results.zip")
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10) * 2)[0])
    ap.add_argument("--copy-to", help="also copy the notebook into this folder (e.g. a Kaggle kernel folder)")
    args = ap.parse_args()
    cells = [md(INTRO), code(SETUP), md("## Project code (copied from the repo)")]
    for rel in EMBED:
        body = (REPO / rel).read_text(encoding="utf-8")
        # %%writefile refuses an empty cell body (e.g. an empty __init__.py), so give it a comment.
        cells.append(code(f"%%writefile {rel}\n" + (body if body.strip() else "# package marker\n")))
    cells += [md("## Data"), code(DOWNLOAD), code(PREPARE), md("## Fine-tune"), code(TRAIN),
              md("## Package results"), code(PACKAGE)]
    nb = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
        },
    }
    out = REPO / "notebooks" / "finetune_gpu.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out.relative_to(REPO)} ({len(cells)} cells)")
    if args.copy_to:
        shutil.copy(out, Path(args.copy_to) / out.name)
        print(f"copied to {args.copy_to}")


if __name__ == "__main__":
    main()
