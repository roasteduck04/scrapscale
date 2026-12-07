"""Extract frozen backbone features for every image in the manifest and cache them.

Usage:  python -m ml.features [--manifest data/manifest.csv] [--out data/features.npz]
                              [--backbone facebook/dinov2-small] [--batch 32] [--limit N] [--tta]
                              [--crop plate|none]

This is the slow step (one forward pass per image). On a GPU it takes a few minutes; on a laptop CPU
about 7 minutes for ~3,200 images with dinov2-small (twice that with --tta). --limit runs a quick
smoke test. --tta also stores features of the horizontally flipped image (training augmentation).
--crop plate crops each photo to the plate first (an experiment: it doubled the test error, because
plate and bowl sizes vary, so the default is no crop and the camera is mounted at a fixed height).
"""

import argparse
import csv
import time

import numpy as np
from PIL import Image, ImageOps

from ml.backbone import DEFAULT_BACKBONE, Backbone
from ml.plate import prepare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--out", default="data/features.npz")
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (smoke test)")
    ap.add_argument("--tta", action="store_true", help="also store features of flipped images")
    ap.add_argument("--crop", choices=["plate", "none"], default="none")
    ap.add_argument("--rotations", action="store_true",
                    help="also store features of the 90/180/270-degree turns (augmentation + rotation-averaged eval)")
    args = ap.parse_args()

    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    bb = Backbone(args.backbone)
    print(f"{len(rows)} images, backbone {bb.name} on {bb.device}", flush=True)

    feats, flipped = [], []
    rotated = {90: [], 180: [], 270: []}
    start = time.time()
    for i in range(0, len(rows), args.batch):
        images = [prepare(Image.open(r["image"]), args.crop) for r in rows[i : i + args.batch]]
        feats.append(bb.embed(images))
        if args.tta:
            flipped.append(bb.embed([ImageOps.mirror(im) for im in images]))
        if args.rotations:
            for angle, out_list in rotated.items():
                out_list.append(bb.embed([im.rotate(angle, expand=True) for im in images]))
        done = min(i + args.batch, len(rows))
        rate = done / (time.time() - start)
        print(f"{done}/{len(rows)}  ({rate:.1f} img/s, ~{(len(rows) - done) / rate / 60:.1f} min left)", flush=True)

    out = {
        "dish_id": np.array([r["dish_id"] for r in rows]),
        "mass_g": np.array([float(r["mass_g"]) for r in rows], dtype=np.float32),
        "split": np.array([r["split"] for r in rows]),
        "features": np.concatenate(feats),
        "backbone": np.array(bb.name),
        "crop": np.array(args.crop),
    }
    if args.tta:
        out["features_flipped"] = np.concatenate(flipped)
    if args.rotations:
        for angle, out_list in rotated.items():
            out[f"features_rot{angle}"] = np.concatenate(out_list)
    np.savez_compressed(args.out, **out)
    print(f"saved {out['features'].shape} to {args.out}")


if __name__ == "__main__":
    main()
