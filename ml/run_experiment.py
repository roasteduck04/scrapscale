"""Run one training experiment (several seeds) on any GPU machine: Colab, Kaggle or your own.

Usage:  python -m ml.run_experiment --name b224e15 --backbone facebook/dinov2-base --seeds 0,1
            [--size 224] [--epochs 15] [--batch 32]

Expects data/nutrition5k and data/manifest.csv (python scripts/download_nutrition5k.py --out data/nutrition5k;
python -m ml.prepare). For each seed it runs ml.finetune into data/models/<name>/seed<N>/, then writes
<name>_results.zip with each seed's four-turn validation and test predictions and metrics, ready for
ml/results/experiments/<name>/ and python -m ml.experiments. The checkpoints stay on the machine.

On Colab, one cell is enough:
    !git clone -q https://github.com/roasteduck04/scrapscale && cd scrapscale && \\
     python scripts/download_nutrition5k.py --out data/nutrition5k --workers 32 && python -m ml.prepare && \\
     python -m ml.run_experiment --name b224e15 --backbone facebook/dinov2-base --seeds 0,1
    from google.colab import files; files.download("scrapscale/b224e15_results.zip")
"""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default="facebook/dinov2-small")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    root = Path("data/models") / args.name
    log = Path(f"{args.name}_log.txt")
    with open(log, "w") as f:
        for seed in seeds:
            out = root / f"seed{seed}"
            cmd = [sys.executable, "-m", "ml.finetune", "--backbone", args.backbone, "--size", str(args.size),
                   "--epochs", str(args.epochs), "--batch", str(args.batch), "--seed", str(seed),
                   "--out", str(out), "--metrics", str(out / "metrics.json")]
            print(f"=== {args.name} seed {seed} ===", flush=True)
            f.write(f"=== seed {seed} ===\n")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:  # stream progress so a notebook cell shows it live
                if "warning" in line.lower():
                    continue
                print(line, end="", flush=True)
                f.write(line)
            if proc.wait() != 0:
                raise SystemExit(f"seed {seed} failed; see {log}")

    zip_path = Path(f"{args.name}_results.zip")
    with zipfile.ZipFile(zip_path, "w") as z:
        z.write(log, "finetune_log.txt")
        for seed in seeds:
            z.write(root / f"seed{seed}" / "predictions.csv", f"predictions_seed{seed}.csv")
            z.write(root / f"seed{seed}" / "metrics.json", f"metrics_seed{seed}.json")
    print(f"wrote {zip_path.resolve()}")


if __name__ == "__main__":
    main()
