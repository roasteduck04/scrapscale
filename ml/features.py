"""Extract frozen backbone features for every image in the manifest and cache them.

Usage:  python -m ml.features [--manifest data/manifest.csv] [--out data/features.npz]
                              [--backbone facebook/dinov2-small] [--batch 32] [--limit N] [--tta]

This is the slow step (one forward pass per image). On a GPU it takes a few minutes; on a laptop CPU
expect roughly 30-60 minutes for ~3,200 images with dinov2-small. --limit runs a quick smoke test.
--tta also stores features of the horizontally flipped image (used as training augmentation).
"""

import argparse
import csv
import time

import numpy as np
from PIL import Image, ImageOps

from ml.backbone import DEFAULT_BACKBONE, Backbone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--out", default="data/features.npz")
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (smoke test)")
    ap.add_argument("--tta", action="store_true", help="also store features of flipped images")
    args = ap.parse_args()

    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    bb = Backbone(args.backbone)
    print(f"{len(rows)} images, backbone {bb.name} on {bb.device}", flush=True)

    feats, flipped = [], []
    start = time.time()
    for i in range(0, len(rows), args.batch):
        images = [Image.open(r["image"]) for r in rows[i : i + args.batch]]
        feats.append(bb.embed(images))
        if args.tta:
            flipped.append(bb.embed([ImageOps.mirror(im) for im in images]))
        done = min(i + args.batch, len(rows))
        rate = done / (time.time() - start)
        print(f"{done}/{len(rows)}  ({rate:.1f} img/s, ~{(len(rows) - done) / rate / 60:.1f} min left)", flush=True)

    out = {
        "dish_id": np.array([r["dish_id"] for r in rows]),
        "mass_g": np.array([float(r["mass_g"]) for r in rows], dtype=np.float32),
        "split": np.array([r["split"] for r in rows]),
        "features": np.concatenate(feats),
        "backbone": np.array(bb.name),
    }
    if args.tta:
        out["features_flipped"] = np.concatenate(flipped)
    np.savez_compressed(args.out, **out)
    print(f"saved {out['features'].shape} to {args.out}")


if __name__ == "__main__":
    main()
