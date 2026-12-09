"""Fine-tune the backbone end to end for food-mass regression (needs a GPU for a full run).

Usage:  python -m ml.finetune [--manifest data/manifest.csv] [--out data/models] [--epochs 15]
                              [--batch 32] [--lr 2e-5] [--limit N] [--crop plate|none]
                              [--backbone facebook/dinov2-small] [--size 224] [--seed 0]

Stage 2 after ml.train: same task and splits, but the backbone's weights are updated too.
Saves <out>/mass_finetuned.pt and merges its test metrics into ml/results/metrics.json under
"finetuned". The backend prefers this checkpoint over the frozen-feature head when both exist.
Also writes <out>/predictions.csv: every validation and test photo predicted the way the app runs it
(average over four quarter turns), so experiments and seed ensembles can be compared offline.
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.backbone import DEFAULT_BACKBONE, pick_device
from ml.plate import prepare
from ml.train import by_size, metrics, small_plate_summary

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # DINOv2 / ImageNet normalisation


class Rot90:
    """Random quarter turn: a plate photographed from above has no 'up'."""

    def __call__(self, img):
        return img.rotate(90 * int(torch.randint(4, ())), expand=True)


def make_transform(train: bool, size: int = 224):
    # No random zoom or crop: apparent size is the cue for grams, so changing it would corrupt labels.
    if train:
        aug = [
            Rot90(),
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.2, 0.02),
        ]
    else:
        aug = [transforms.Resize(size), transforms.CenterCrop(size)]
    return transforms.Compose([*aug, transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class Plates(Dataset):
    def __init__(self, rows, train: bool, crop: str = "none", size: int = 224):
        self.rows, self.tf, self.crop = rows, make_transform(train, size), crop

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = self.tf(prepare(Image.open(r["image"]), self.crop))
        g = float(r["mass_g"])
        # Train on log grams; score against the raw grams (a float32 log round trip turns 100 g into
        # 99.99999 g, which lands in the wrong size bucket).
        return img, torch.tensor(np.log1p(g), dtype=torch.float32), torch.tensor(g, dtype=torch.float64)


class MassRegressor(nn.Module):
    def __init__(self, backbone_name: str, pretrained: bool = True):
        """pretrained=False builds the architecture from its config only (a few KB), for loading a
        fine-tuned checkpoint: skips downloading and loading the pretrained weights it would overwrite."""
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.backbone = (AutoModel.from_pretrained(backbone_name) if pretrained
                         else AutoModel.from_config(AutoConfig.from_pretrained(backbone_name)))
        d = self.backbone.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def features(self, pixel_values):
        """The embedding the head reads: CLS token and mean patch token (also used by ml.framing)."""
        h = self.backbone(pixel_values=pixel_values).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)

    def forward(self, pixel_values):
        return self.head(self.features(pixel_values)).squeeze(1)


@torch.inference_mode()
def predict_four_turn(model, rows, device, size: int, crop: str, batch: int = 16) -> np.ndarray:
    """Grams per photo as the app predicts them: mean of the log predictions over four quarter turns."""
    model.eval()
    tf = make_transform(train=False, size=size)
    out = []
    for i in range(0, len(rows), batch):
        views = []
        for r in rows[i:i + batch]:
            img = prepare(Image.open(r["image"]).convert("RGB"), crop)
            views += [img.rotate(a, expand=True) if a else img for a in (0, 90, 180, 270)]
        logs = model(torch.stack([tf(v) for v in views]).to(device)).float().cpu().numpy()
        out.append(logs.reshape(-1, 4).mean(1))
    return np.expm1(np.concatenate(out)).clip(min=0)


@torch.inference_mode()
def predict_grams(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, targets = [], []
    for x, _, grams in loader:
        preds.append(model(x.to(device)).float().cpu())
        targets.append(grams)
    return np.expm1(torch.cat(preds).numpy()).clip(min=0), torch.cat(targets).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--out", default="data/models")
    ap.add_argument("--metrics", default="ml/results/metrics.json")
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5, help="backbone LR; the head uses 50x this")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--limit", type=int, default=0, help="rows per split (smoke test)")
    ap.add_argument("--crop", choices=["plate", "none"], default="none")
    ap.add_argument("--seed", type=int, default=0, help="training noise differs per seed; the notebook runs several")
    ap.add_argument("--size", type=int, default=224, help="input resolution (DINOv2 patches are 14 px)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if args.limit:
        by_split = {s: v[: args.limit] for s, v in by_split.items()}

    device = pick_device()
    loaders = {
        s: DataLoader(Plates(v, train=(s == "train"), crop=args.crop, size=args.size), batch_size=args.batch,
                      shuffle=(s == "train"),
                      num_workers=args.workers, pin_memory=device.type == "cuda")
        for s, v in by_split.items()
    }
    model = MassRegressor(args.backbone).to(device)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": args.lr * 50},
    ], weight_decay=0.05)
    steps = args.epochs * len(loaders["train"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 50], total_steps=steps, pct_start=0.1)
    use_amp = device.type == "cuda"
    # bfloat16 where torch says the GPU supports it (it said so for Kaggle's T4, so that run used bfloat16);
    # otherwise float16 with loss scaling.
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    if use_amp:
        print(f"GPU: {torch.cuda.get_device_name()} | mixed precision: {amp_dtype}")
    loss_fn = nn.SmoothL1Loss(beta=0.1)  # on log-grams

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_mae, best_path = float("inf"), out_dir / "mass_finetuned.pt"
    print(f"train {len(by_split['train'])} / val {len(by_split['val'])} / test {len(by_split['test'])} on {device}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for x, y, _ in loaders["train"]:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(x)
        val = metrics(*reversed(predict_grams(model, loaders["val"], device)))
        print(f"epoch {epoch}: train loss {total / len(by_split['train']):.4f} | val MAE {val['mae_g']:.1f} g "
              f"| MAPE {val['mape_pct']:.1f}% | {time.time() - start:.0f}s", flush=True)
        if val["mae_g"] < best_mae:
            best_mae = val["mae_g"]
            torch.save({"backbone": args.backbone, "crop": args.crop, "size": args.size,
                        "state_dict": model.state_dict()}, best_path)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)["state_dict"])
    test_pred, test_true = predict_grams(model, loaders["test"], device)

    # Four-turn predictions for validation and test, as the app runs the model, for offline comparison.
    with open(out_dir / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dish_id", "split", "true_g", "pred_g"])
        for split in ("val", "test"):
            rows = by_split[split]
            for r, g in zip(rows, predict_four_turn(model, rows, device, args.size, args.crop)):
                w.writerow([r["dish_id"], split, r["mass_g"], f"{g:.2f}"])
    print(f"wrote {out_dir / 'predictions.csv'}")
    test = metrics(test_true, test_pred)
    print(f"test MAE {test['mae_g']:.1f} g | MAPE {test['mape_pct']:.1f}% | within 20%: {test['within_20pct']:.0%}")

    if not args.limit:  # never overwrite real metrics with a smoke test
        path = Path(args.metrics)
        report = json.loads(path.read_text()) if path.exists() else {}
        # Scored on one view per photo (no four-turn average); scripts/import_finetune_results.py adds
        # the numbers scored the way the app predicts.
        report["finetuned"] = {"backbone": args.backbone, "epochs": args.epochs, "crop": args.crop, "seed": args.seed,
                               "size": args.size, "batch": args.batch, "lr": args.lr,
                               "labels": "raw grams",
                               "single_view": {"val_best_mae_g": best_mae, "test": test,
                                               "test_by_size": by_size(test_true, test_pred),
                                               "test_small_plates": small_plate_summary(test_true, test_pred)}}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
