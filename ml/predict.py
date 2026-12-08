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


class MassEstimator:
    def __init__(self, model_dir: str | Path, camera_zoom: float = 1.0, rotations=ROTATIONS,
                 grams_factor: float = 1.0):
        model_dir = Path(model_dir)
        self.crop = "none"
        self.camera_zoom, self.rotations, self.grams_factor = camera_zoom, tuple(rotations), grams_factor
        if (model_dir / FINETUNED).exists():
            self._load_finetuned(model_dir / FINETUNED)
        elif (model_dir / LINEAR).exists():
            self._load_linear(model_dir / LINEAR)
        else:
            self._load_head(model_dir / HEAD)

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
        model = MassRegressor(ckpt["backbone"])
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()
        tf = make_transform(train=False)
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
        return max(0.0, float(np.expm1(np.mean(self._predict_log(views))))) * self.grams_factor
