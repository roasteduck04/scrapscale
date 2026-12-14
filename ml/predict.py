"""Inference wrapper: photo -> estimated grams of food on the plate.

The backend uses this when a trained model exists in <model_dir>:
  - mass_finetuned.pt  (from ml.finetune, preferred), or
  - mass_head.npz      (from ml.train: frozen features + ridge, stored as plain weights), or
  - mass_head.joblib   (from ml.train when an MLP head won).
Every model records its preprocessing ("crop"), and the same is applied here.

At inference the photo is first zoomed by the site's camera calibration (camera_zoom, 1.0 = a camera
at the training rig's height), then predicted at all four quarter turns and averaged (in log space):
a plate photographed from above has no "up", so the estimate shouldn't depend on which way the
phone was held. Last, the result is multiplied by the site's grams_factor (1.0 = none): a
correction measured on site from photos of weighed plates (scripts/check_scale.py).
A fine-tuned model may come with a calibration fitted on the validation split (ml/calibrate.py), applied
to the averaged log grams before that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ml.plate import prepare, zoom

ROTATIONS = (0, 90, 180, 270)

FINETUNED = "mass_finetuned.pt"
LINEAR = "mass_head.npz"
HEAD = "mass_head.joblib"
CALIBRATION = "mass_finetuned.calibration.json"  # from ml.calibrate; belongs to the .pt next to it


class MassEstimator:
    framing = None  # ml.framing.FramingHead when the fine-tuned model has one
    framing_source = None  # "site" (retrained on this stand's photos) or "default" (Nutrition5k's)
    framing_stale = False  # a site check was given but doesn't match this model (retrain it)
    embed = None  # fine-tuned model only: images -> (embeddings, log grams), for ml.framing.fit_site

    def __init__(self, model_dir: str | Path, camera_zoom: float = 1.0, rotations=ROTATIONS,
                 grams_factor: float = 1.0, calibrated: bool = True, framing_head: str | Path | None = None):
        model_dir = Path(model_dir)
        self.crop = "none"
        self.path: Path | None = None  # the weights file in use, reported by the app's /api/health
        self.camera_zoom, self.rotations, self.grams_factor = camera_zoom, tuple(rotations), grams_factor
        self.calibration = (1.0, 0.0)  # log1p(grams) -> a * log1p(grams) + b
        self._sha: str | None = None
        if (model_dir / FINETUNED).exists():
            self.path = model_dir / FINETUNED
            self._load_finetuned(self.path)
            from ml.framing import HEAD_FILE, FramingHead

            # a site's own check (python -m ml.framing --site) replaces the one trained on Nutrition5k
            def pattern(im):
                return self._predict([im])[1]

            # a site's own check (python -m ml.framing --site, or the app's Setup page) replaces the one
            # trained on Nutrition5k; one made for another model is ignored and the default is used instead
            self.framing, self.framing_source = None, None
            if framing_head:
                self.framing = FramingHead.load(Path(framing_head), pattern)
                self.framing_source = "site" if self.framing is not None else None
                self.framing_stale = self.framing is None
            if self.framing is None:
                self.framing = FramingHead.load(model_dir / HEAD_FILE, pattern)
                self.framing_source = "default" if self.framing is not None else None
            if calibrated and (model_dir / CALIBRATION).exists():
                import json

                c = json.loads((model_dir / CALIBRATION).read_text())
                self.calibration = (float(c["a"]), float(c["b"]))
                if c.get("kind", "loglin") != "none":  # "none" = validation found no correction worth making
                    self.name += " (calibrated)"
        elif (model_dir / LINEAR).exists():
            self.path = model_dir / LINEAR
            self._load_linear(self.path)
        else:
            self.path = model_dir / HEAD
            self._load_head(self.path)

    def fingerprint(self) -> str | None:
        """First 12 hex digits of the weights file's SHA-256 (matches scripts/fetch_model.py's check)."""
        if self._sha is not None:
            return self._sha
        if self.path is None or not self.path.exists():
            return None
        import hashlib

        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        self._sha = h.hexdigest()[:12]
        return self._sha

    @staticmethod
    def available(model_dir: str | Path) -> bool:
        return any((Path(model_dir) / f).exists() for f in (FINETUNED, LINEAR, HEAD))

    def _load_linear(self, path: Path):
        from ml.backbone import Backbone

        d = np.load(path, allow_pickle=False)
        w, b = d["weights"], float(d["bias"])
        backbone = Backbone(str(d["backbone"]))
        self.crop = str(d["crop"])
        self.name = f"{backbone.name} + ridge"
        self._predict = lambda ims: (backbone.embed(ims) @ w + b, None)

    def _load_head(self, path: Path):
        import joblib

        from ml.backbone import Backbone

        bundle = joblib.load(path)
        head, backbone = bundle["model"], Backbone(bundle["backbone"])
        self.crop = bundle.get("crop", "none")
        self.name = f"{bundle['backbone']} + {bundle.get('name', 'head')}"
        self._predict = lambda ims: (head.predict(backbone.embed(ims)), None)

    def _load_finetuned(self, path: Path):
        import torch

        from ml.backbone import pick_device
        from ml.finetune import MassRegressor, make_transform

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        device = pick_device()
        model = MassRegressor(ckpt["backbone"], pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()
        tf = make_transform(train=False, size=int(ckpt.get("size", 224)))
        self.crop = ckpt.get("crop", "none")
        self.name = f"{ckpt['backbone']} fine-tuned"

        def predict_log(ims: list[Image.Image]) -> np.ndarray:
            with torch.inference_mode():
                x = torch.stack([tf(im.convert("RGB")) for im in ims]).to(device)
                feats = model.features(x)
                # also the embedding of the first (unturned) view, for the framing check
                return model.head(feats).squeeze(1).float().cpu().numpy(), feats[0].float().cpu().numpy()

        def embed(ims: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
            with torch.inference_mode():
                x = torch.stack([tf(im.convert("RGB")) for im in ims]).to(device)
                feats = model.features(x)
                return feats.float().cpu().numpy(), model.head(feats).squeeze(1).float().cpu().numpy()

        self._predict = predict_log
        self.embed = embed

    def prepared(self, image: Image.Image) -> Image.Image:
        """The photo as the model sees it (camera calibration, crop), before the quarter turns."""
        return prepare(zoom(image.convert("RGB"), self.camera_zoom), self.crop)

    def grams(self, image: Image.Image) -> float:
        return self.read(image)[0]

    def read(self, image: Image.Image) -> tuple[float, dict | None]:
        """Grams (with the site's grams_factor), and the framing check (ml.framing) when this model has
        one: None otherwise."""
        raw, framing = self.read_raw(image)
        return raw * self.grams_factor, framing

    def read_raw(self, image: Image.Image) -> tuple[float, dict | None]:
        """As read, before the site's grams_factor (the app applies one snapshot of the factor itself)."""
        image = self.prepared(image)
        views = [image.rotate(r, expand=True) if r else image for r in self.rotations]
        a, b = self.calibration
        logs, feat = self._predict(views)
        grams = max(0.0, float(np.expm1(a * np.mean(logs) + b)))
        framing = None
        if self.framing is not None and feat is not None:
            framing = self.framing.check(feat).as_dict()
        return grams, framing
