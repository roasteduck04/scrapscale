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
    def __init__(self, model_dir: str | Path, camera_zoom: float = 1.0, rotations=ROTATIONS,
                 grams_factor: float = 1.0, calibrated: bool = True):
        model_dir = Path(model_dir)
        self.crop = "none"
        self.path: Path | None = None  # the weights file in use, reported by the app's /api/health
        self.camera_zoom, self.rotations, self.grams_factor = camera_zoom, tuple(rotations), grams_factor
        self.calibration = (1.0, 0.0)  # log1p(grams) -> a * log1p(grams) + b
        if (model_dir / FINETUNED).exists():
            self.path = model_dir / FINETUNED
            self._load_finetuned(self.path)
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
        if self.path is None or not self.path.exists():
            return None
        import hashlib

        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()[:12]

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
        self._predict_log = lambda ims: backbone.embed(ims) @ w + b

    def _load_head(self, path: Path):
        import joblib

        from ml.backbone import Backbone

        bundle = joblib.load(path)
        head, backbone = bundle["model"], Backbone(bundle["backbone"])
        self.crop = bundle.get("crop", "none")
        self.name = f"{bundle['backbone']} + {bundle.get('name', 'head')}"
        self._predict_log = lambda ims: head.predict(backbone.embed(ims))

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
                return model(x).float().cpu().numpy()

        self._predict_log = predict_log

    def grams(self, image: Image.Image) -> float:
        image = prepare(zoom(image.convert("RGB"), self.camera_zoom), self.crop)
        views = [image.rotate(r, expand=True) if r else image for r in self.rotations]
        a, b = self.calibration
        return max(0.0, float(np.expm1(a * np.mean(self._predict_log(views)) + b))) * self.grams_factor
