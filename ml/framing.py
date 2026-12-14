"""Framing check: does this photo show the plate the way the training photos did?

Usage:  python -m ml.framing [--model-dir models/base] [--train 800] [--augs 3]

The model reads grams from how big the food looks, so a camera that is too close, too far or tilted
changes the reading (ml.robustness: 1.5x closer moves it by ~85%). The one-time site calibration fixes
a camera that is mounted at the wrong height, but not a single badly taken photo. This check catches
those at scan time, so staff can retake the photo before a wrong reading is saved.

How it is trained (self-supervised: no new labels):
  1. Take training-split photos and re-frame each one synthetically with known settings: zoom
     (0.45x to 2.2x), camera tilt (10-50 degrees), and an off-centre shift, with three kinds of
     background where the camera now sees past the original photo (flat, blurred, mirrored).
  2. Embed every photo with the shipped model's own backbone (the 0-degree view the app already
     computes, so the check costs no extra forward pass).
  3. Fit a ridge regression from the embedding to the three settings (log zoom, tilt, shift).
At scan time the check predicts the three settings and warns when one is outside the ranges where
the reading still holds. The limits are picked on the validation split so that at most ~5% of
untouched validation photos get a warning; the test split is used once, for the reported numbers.

The head (framing_head.npz next to the model) also stores the model's embedding of a fixed
synthetic test pattern. On load the running model embeds the same pattern; if the two differ, the
head belongs to another model and the app runs without the check. (A file hash would also reject
the same model saved at another precision.)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HEAD_FILE = "framing_head.npz"
TARGETS = ("log_zoom", "tilt_deg", "shift")

# Re-framings used to choose the limits (validation) and report the result (test): the same kinds as
# ml.robustness, plus tilt and off-centre.
PROBES = {
    "untouched": dict(),
    "closer_1.5x": dict(z=1.5),
    "further_0.6x": dict(z=0.6, bg="blur"),
    "tilted_35deg": dict(tilt=35, bg="blur"),
    "off_centre_25pct": dict(z=1.2, shift=(0.25, 0.0), bg="blur"),
}
# Limits are chosen inside these grids (see choose_limits).
ZOOM_GRID = np.linspace(0.10, 0.45, 36)   # |log zoom|
TILT_GRID = np.linspace(10, 40, 31)       # degrees
SHIFT_GRID = np.linspace(0.08, 0.35, 28)  # share of the frame
FALSE_WARNINGS = 0.05                     # at most this share of untouched validation photos warned


# ---------------------------------------------------------------- synthetic re-framing

def _coeffs(pa, pb):
    m = []
    for (x, y), (X, Y) in zip(pa, pb):
        m.append([x, y, 1, 0, 0, 0, -X * x, -X * y])
        m.append([0, 0, 0, x, y, 1, -Y * x, -Y * y])
    return np.linalg.solve(np.array(m, float), np.array(pb, float).reshape(8)).tolist()


def _edge_colour(img: Image.Image) -> tuple:
    a = np.asarray(img)
    e = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return tuple(int(v) for v in np.median(e, axis=0))


def _background(img: Image.Image, w: int, h: int, kind: str) -> Image.Image:
    """What the camera sees beyond the original photo: a flat table, a blur of it, or a mirror of it."""
    if kind == "flat":
        return Image.new("RGB", (w, h), _edge_colour(img))
    if kind == "blur":
        return img.resize((w, h)).filter(ImageFilter.GaussianBlur(radius=max(w, h) / 20))
    a = np.asarray(img)
    a = np.concatenate([a[:, ::-1], a, a[:, ::-1]], 1)
    a = np.concatenate([a[::-1], a, a[::-1]], 0)
    return Image.fromarray(a).resize((w * 3, h * 3)).crop((w, h, 2 * w, 2 * h))


def reframe(img: Image.Image, z: float = 1.0, tilt: float = 0.0, shift=(0.0, 0.0), bg: str = "flat",
            tilt_dir: float = 0.0) -> Image.Image:
    """The same plate re-photographed: z > 1 closer, z < 1 further; tilt in degrees (the far edge
    shrinks, as with a camera tilted towards it); shift moves the plate off centre (share of frame)."""
    img = img.convert("RGB")
    w, h = img.size
    out = img
    if tilt > 0:
        out = out.rotate(tilt_dir)
        c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
        shrink, nh = 0.4 * s, h * c
        top = (h - nh) / 2
        dst = [(w * shrink, top), (w * (1 - shrink), top), (w, top + nh), (0, top + nh)]
        coeffs = _coeffs(dst, [(0, 0), (w, 0), (w, h), (0, h)])
        warped = out.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=_edge_colour(img))
        mask = Image.new("L", (w, h), 255).transform((w, h), Image.PERSPECTIVE, coeffs, fillcolor=0)
        out = Image.composite(warped, _background(img, w, h, bg), mask).rotate(-tilt_dir, fillcolor=_edge_colour(img))
    cx, cy = w / 2 + shift[0] * w, h / 2 + shift[1] * h
    if z >= 1:
        cw, ch = w / z, h / z
        box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
        if min(box[0], box[1]) < 0 or box[2] > w or box[3] > h:
            canvas = _background(out, w * 3, h * 3, bg)
            canvas.paste(out, (w, h))
            box = (box[0] + w, box[1] + h, box[2] + w, box[3] + h)
            out = canvas
        return out.crop(tuple(round(v) for v in box)).resize((w, h), Image.BICUBIC)
    canvas = _background(out, w, h, bg)
    small = out.resize((max(1, round(w * z)), max(1, round(h * z))), Image.BICUBIC)
    canvas.paste(small, (round((w - small.width) / 2 - shift[0] * w * z), round((h - small.height) / 2 - shift[1] * h * z)))
    return canvas


def random_reframe(img: Image.Image, rng: random.Random) -> tuple[Image.Image, tuple[float, float, float]]:
    """One random re-framing and its settings (log zoom, tilt degrees, shift). A third stay untouched."""
    if rng.random() < 0.35:
        return img, (0.0, 0.0, 0.0)
    z = math.exp(rng.uniform(math.log(0.45), math.log(2.2)))
    tilt = rng.uniform(10, 50) if rng.random() < 0.45 else 0.0
    sh = (0.0, 0.0)
    if rng.random() < 0.3:
        r, a = rng.uniform(0.1, 0.35), rng.uniform(0, 2 * math.pi)
        sh = (r * math.cos(a), r * math.sin(a))
    out = reframe(img, z, tilt, sh, rng.choice(["flat", "blur", "mirror"]),
                  tilt_dir=rng.choice([0, 90, 180, 270]) + rng.uniform(-20, 20))
    return out, (math.log(z), tilt, math.hypot(*sh))


def probe_settings(name: str) -> tuple[float, float, float]:
    p = PROBES[name]
    return math.log(p.get("z", 1.0)), float(p.get("tilt", 0.0)), math.hypot(*p.get("shift", (0.0, 0.0)))


# ---------------------------------------------------------------- the check used by the app

@dataclass
class Framing:
    ok: bool
    problem: str | None       # too_close | too_far | tilted | off_centre
    zoom: float               # predicted, 1.0 = framed like the training photos
    tilt_deg: float
    shift: float
    advice: str | None

    def as_dict(self) -> dict:
        return {"ok": self.ok, "problem": self.problem, "zoom": round(self.zoom, 2),
                "tilt_deg": round(self.tilt_deg, 1), "shift": round(self.shift, 2), "advice": self.advice}


ADVICE = {
    "too_close": "The camera looks too close: part of the plate may be cut off. Move it back so the whole plate fits.",
    "too_far": "The camera looks too far away: the plate looks small. Move it closer, as when it was set up.",
    "tilted": "The photo looks taken at an angle. Hold the camera straight above the plate.",
    "off_centre": "The plate looks off centre. Put the plate in the middle of the frame.",
}


def test_pattern(size: int = 224) -> Image.Image:
    """A fixed synthetic image: a model's embedding of it identifies the model."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (size // 8, size // 8, 3), dtype=np.uint8)
    return Image.fromarray(a).resize((size, size), Image.BILINEAR)


MATCH = 0.99  # cosine similarity of the test-pattern embeddings needed to use a head


class FramingHead:
    def __init__(self, path: Path):
        d = np.load(path, allow_pickle=False)
        self.mean, self.scale, self.w, self.b = d["mean"], d["scale"], d["weights"], d["bias"]
        self.limits = {k: float(d[k]) for k in ("max_log_zoom", "max_tilt", "max_shift")}
        self.pattern_embedding = d["pattern_embedding"]

    @classmethod
    def load(cls, path: Path, embed) -> "FramingHead | None":
        """The head at `path` if it was trained on the model behind `embed` (image -> embedding)."""
        if not path.exists():
            return None
        head = cls(path)
        e, ref = embed(test_pattern()), head.pattern_embedding
        cos = float(e @ ref / (np.linalg.norm(e) * np.linalg.norm(ref) + 1e-9))
        return head if cos >= MATCH else None

    def predict(self, feats: np.ndarray) -> np.ndarray:
        """(n, dim) embeddings -> (n, 3): log zoom, tilt degrees, shift."""
        return ((feats - self.mean) / self.scale) @ self.w + self.b

    def check(self, feat: np.ndarray) -> Framing:
        lz, tilt, shift = (float(v) for v in self.predict(feat[None])[0])
        lim = self.limits
        # The most serious problem first: zoom changes the reading most (ml.robustness).
        problem = ("too_close" if lz > lim["max_log_zoom"] else "too_far" if lz < -lim["max_log_zoom"]
                   else "tilted" if tilt > lim["max_tilt"] else "off_centre" if shift > lim["max_shift"] else None)
        return Framing(problem is None, problem, math.exp(lz), max(0.0, tilt), max(0.0, shift),
                       ADVICE.get(problem))


def warns(pred: np.ndarray, max_log_zoom: float, max_tilt: float, max_shift: float) -> np.ndarray:
    return (np.abs(pred[:, 0]) > max_log_zoom) | (pred[:, 1] > max_tilt) | (pred[:, 2] > max_shift)


def choose_limits(pred: np.ndarray, names: np.ndarray, budget: float = FALSE_WARNINGS) -> dict:
    """Limits that catch the most re-framed validation photos while warning on at most `budget` of the
    untouched ones. Coarse grid search; ties go to the loosest limits. If no limits in the grid meet the
    budget (a few very varied photos), the loosest ones: the check then warns only on gross re-framings."""
    clean, bad = names == "untouched", names != "untouched"
    best, best_key = None, None
    for zl in ZOOM_GRID:
        for tl in TILT_GRID:
            for sl in SHIFT_GRID:
                w = warns(pred, zl, tl, sl)
                fa = w[clean].mean()
                if fa > budget:
                    continue
                key = (w[bad].mean(), zl + tl / 100 + sl)
                if best_key is None or key > best_key:
                    best, best_key = dict(max_log_zoom=float(zl), max_tilt=float(tl), max_shift=float(sl)), key
    if best is None:
        return dict(max_log_zoom=float(ZOOM_GRID[-1]), max_tilt=float(TILT_GRID[-1]), max_shift=float(SHIFT_GRID[-1]))
    return best


def summarise(pred: np.ndarray, names: np.ndarray, limits: dict, abs_err: np.ndarray | None = None) -> dict:
    w = warns(pred, **limits)
    out = {name: {"n": int((names == name).sum()), "warned": round(float(w[names == name].mean()), 3)}
           for name in PROBES}
    if abs_err is not None:  # untouched photos: is the reading worse when the check warns?
        u = names == "untouched"
        out["untouched"]["mae_g_warned"] = round(float(abs_err[u & w].mean()), 1) if (u & w).any() else None
        out["untouched"]["mae_g_not_warned"] = round(float(abs_err[u & ~w].mean()), 1)
    return out


# ---------------------------------------------------------------- training

def _embedder(model_path: Path):
    import torch

    from ml.finetune import MassRegressor, make_transform

    ck = torch.load(model_path, map_location="cpu", weights_only=True)
    model = MassRegressor(ck["backbone"], pretrained=False)
    model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    model.eval()
    tf = make_transform(False, int(ck.get("size", 224)))

    @torch.inference_mode()
    def embed(ims: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        x = torch.stack([tf(im.convert("RGB")) for im in ims])
        f = model.features(x)
        return f.numpy(), model.head(f).squeeze(1).numpy()

    return embed


def _embed_all(embed, items, batch=16):
    feats, logs = [], []
    for i in range(0, len(items), batch):
        f, lg = embed(items[i:i + batch])
        feats.append(f)
        logs.append(lg)
    return np.concatenate(feats), np.concatenate(logs)


def save_head(path: Path, mean, scale, ridge, limits: dict, embed):
    np.savez(path, mean=mean.astype(np.float32), scale=scale.astype(np.float32),
             weights=ridge.coef_.T.astype(np.float32), bias=ridge.intercept_.astype(np.float32),
             pattern_embedding=embed([test_pattern()])[0][0].astype(np.float32),
             **{k: np.array(v) for k, v in limits.items()})


SITE_MARGIN = 1.0  # site checks: chosen limits are widened by this factor (see ml.external_eval)


def site_embeddings(embed, images, groups: list[str], augs: int = 3, seed: int = 11, batch_photos: int = 4) -> dict:
    """Embed one site's photos of normal plates: `augs` random re-framings of each (the training set, with
    their known settings as labels) and the fixed PROBES (to choose the warning limits). `images` may be a
    lazy iterable; re-framings are embedded a few photos at a time, so memory doesn't grow with the count."""
    rng = random.Random(seed)
    x, xp, tr_y, tr_g, tr_i, pr_names, pr_g, pr_i = [], [], [], [], [], [], [], []
    tr_ims, pr_ims = [], []

    def flush():
        if tr_ims:
            x.append(_embed_all(embed, tr_ims)[0])
            xp.append(_embed_all(embed, pr_ims)[0])
            tr_ims.clear()
            pr_ims.clear()

    for i, (im, g) in enumerate(zip(images, groups)):
        im = im.convert("RGB")
        for _ in range(augs):
            a, t = random_reframe(im, rng)
            tr_ims.append(a)
            tr_y.append(t)
            tr_g.append(g)
            tr_i.append(i)
        for name, p in PROBES.items():
            pr_ims.append(reframe(im, **p))
            pr_names.append(name)
            pr_g.append(g)
            pr_i.append(i)
        if (i + 1) % batch_photos == 0:
            flush()
    flush()
    return {"x": np.concatenate(x), "y": np.array(tr_y), "groups": np.array(tr_g), "image": np.array(tr_i),
            "xp": np.concatenate(xp), "names": np.array(pr_names), "probe_groups": np.array(pr_g),
            "probe_image": np.array(pr_i)}


def fit_site_from(e: dict, folds: int = 3, margin: float = SITE_MARGIN):
    """Fit the check on site_embeddings output. Warning limits are chosen on out-of-fold predictions
    (folds by plate) with the usual false-warning budget, then widened by `margin`. Returns
    (mean, scale, ridge, limits, out-of-fold summary at those limits)."""
    from sklearn.linear_model import Ridge

    x, y, tg, xp, names, pg = e["x"], e["y"], e["groups"], e["xp"], e["names"], e["probe_groups"]
    fold = {g: i % folds for i, g in enumerate(sorted(set(tg.tolist())))}
    oof = np.zeros((len(xp), 3))
    for f in range(folds):
        fit_m = np.array([fold[g] != f for g in tg])
        out_m = np.array([fold[g] == f for g in pg])
        m_, s_ = x[fit_m].mean(0), x[fit_m].std(0) + 1e-6
        r = Ridge(alpha=10.0).fit((x[fit_m] - m_) / s_, y[fit_m])
        oof[out_m] = ((xp[out_m] - m_) / s_) @ r.coef_.T + r.intercept_
    limits = {k: float(v * margin) for k, v in choose_limits(oof, names).items()}
    mean, scale = x.mean(0), x.std(0) + 1e-6
    ridge = Ridge(alpha=10.0).fit((x - mean) / scale, y)
    return mean, scale, ridge, limits, summarise(oof, names, limits)


def subset(e: dict, images) -> dict:
    """site_embeddings output restricted to some of its photos (by index), for experiments that refit on
    many random subsets without embedding again."""
    m, mp = np.isin(e["image"], list(images)), np.isin(e["probe_image"], list(images))
    return {k: v[mp] if k in ("xp", "names", "probe_groups", "probe_image") else v[m] for k, v in e.items()}


def fit_site(embed, images: list[Image.Image], groups: list[str], augs: int = 3, seed: int = 11, folds: int = 3,
             margin: float = SITE_MARGIN):
    """Retrain the check on one site's own photos of normally framed plates (no labels needed: the
    re-framings are the labels). See site_embeddings and fit_site_from."""
    return fit_site_from(site_embeddings(embed, images, groups, augs, seed), folds, margin)


def site_main(args):
    """python -m ml.framing --site DIR: retrain the check on a canteen's own photos (see fit_site)."""
    root = Path(args.site)
    photos = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(photos) < 20:
        raise SystemExit(f"only {len(photos)} photos in {args.site}; take about 50, "
                         "each a normal returned plate photographed from the stand")
    if len(photos) < 50:
        print(f"Warning: {len(photos)} photos. On a fixed camera, 50 different plates gave about 6% false warnings "
              "(3-13% depending on the plates) and 20 gave 10% (6-26%); take about 50 for real use.")
    embed = _embedder(Path(args.model_dir) / "mass_finetuned.pt")
    from PIL import ImageOps

    images = [ImageOps.exif_transpose(Image.open(p)) for p in photos]
    # Folds are by plate: one sub-folder per plate if you took several photos of it, else one photo = one plate.
    groups = [p.parent.name if p.parent != root else p.name for p in photos]
    if len(set(groups)) == len(photos):
        print("Note: each photo is treated as a different plate. If some photos show the same plate, put each "
              "plate's photos in its own sub-folder, or the out-of-fold rates below will look better than they are.")
    mean, scale, ridge, limits, oof = fit_site(embed, images, groups)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_head(out, mean, scale, ridge, limits, embed)
    print(f"{len(photos)} photos. Out-of-fold: {oof['untouched']['warned']:.0%} of your normal photos would get a "
          f"warning; caught: closer {oof['closer_1.5x']['warned']:.0%}, further {oof['further_0.6x']['warned']:.0%}, "
          f"tilted {oof['tilted_35deg']['warned']:.0%}, off centre {oof['off_centre_25pct']['warned']:.0%} "
          f"({len(set(groups))} plates).")
    print(f"Wrote {out}. Set:  PLATE_FRAMING_HEAD={out}")


def main():
    from sklearn.linear_model import Ridge

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/base")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--metrics", default="ml/results/metrics.json")
    ap.add_argument("--train", type=int, default=800, help="training photos to re-frame")
    ap.add_argument("--augs", type=int, default=3, help="random re-framings per training photo")
    ap.add_argument("--eval-limit", type=int, default=0, help="validation/test plates to use (0 = all; for a smoke test)")
    ap.add_argument("--site", help="a folder of this canteen's own photos of normal plates: retrain the check on them")
    ap.add_argument("--out", default="data/framing_head.site.npz", help="with --site: where to write the site's check")
    args = ap.parse_args()
    if args.site:
        return site_main(args)

    model_path = Path(args.model_dir) / "mass_finetuned.pt"
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]
    embed = _embedder(model_path)
    with open(args.manifest) as f:
        rows = list(csv.DictReader(f))
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if args.eval_limit:
        split["val"], split["test"] = split["val"][:args.eval_limit], split["test"][:args.eval_limit]

    rng = random.Random(11)
    train_rows = random.Random(7).sample(split["train"], min(args.train, len(split["train"])))
    ims, y = [], []
    for r in train_rows:
        im = Image.open(r["image"]).convert("RGB")
        for _ in range(args.augs):
            a, t = random_reframe(im, rng)
            ims.append(a)
            y.append(t)
    x_train, _ = _embed_all(embed, ims)
    y = np.array(y)
    print(f"train: {len(y)} re-framed photos from {len(train_rows)} plates")

    mean, scale = x_train.mean(0), x_train.std(0) + 1e-6
    ridge = Ridge(alpha=10.0).fit((x_train - mean) / scale, y)

    def probe(rows_):
        ims_, names_, mass_ = [], [], []
        for r in rows_:
            im = Image.open(r["image"]).convert("RGB")
            for name, p in PROBES.items():
                ims_.append(reframe(im, **p))
                names_.append(name)
                mass_.append(float(r["mass_g"]))
        x_, logs_ = _embed_all(embed, ims_)
        return x_, np.array(names_), np.expm1(logs_), np.array(mass_)

    def head_pred(x_):
        return ((x_ - mean) / scale) @ ridge.coef_.T + ridge.intercept_

    x_val, n_val, _, _ = probe(split["val"])
    limits = choose_limits(head_pred(x_val), n_val)
    val = summarise(head_pred(x_val), n_val, limits)
    print("limits", limits, "\nvalidation", val)

    x_test, n_test, g_test, m_test = probe(split["test"])
    p_test = head_pred(x_test)
    test = summarise(p_test, n_test, limits, np.abs(g_test - m_test))
    print("test", test)

    save_head(Path(args.model_dir) / HEAD_FILE, mean, scale, ridge, limits, embed)
    metrics = Path(args.metrics)
    report = json.loads(metrics.read_text()) if metrics.exists() else {}
    report["framing_check"] = {
        "model_sha256_prefix": sha,
        "train": {"plates": len(train_rows), "reframed_photos": len(y), "augs_per_plate": args.augs},
        "limits": {"max_zoom_factor": round(math.exp(limits["max_log_zoom"]), 3), "max_tilt_deg": limits["max_tilt"],
                   "max_shift": limits["max_shift"]},
        "false_warning_budget_on_validation": FALSE_WARNINGS,
        "validation": val,
        "test": test,
    }
    metrics.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
