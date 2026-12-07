"""Inference wrapper: photo -> estimated grams of food on the plate.

The backend uses this when a trained model exists in <model_dir>:
  - mass_finetuned.pt  (from ml.finetune, preferred), or
  - mass_head.joblib   (from ml.train, frozen features + light head).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

FINETUNED = "mass_finetuned.pt"
HEAD = "mass_head.joblib"


class MassEstimator:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        if (model_dir / FINETUNED).exists():
            self._load_finetuned(model_dir / FINETUNED)
        else:
            self._load_head(model_dir / HEAD)

    @staticmethod
    def available(model_dir: str | Path) -> bool:
        return any((Path(model_dir) / f).exists() for f in (FINETUNED, HEAD))

    def _load_head(self, path: Path):
        import joblib

        from ml.backbone import Backbone

        bundle = joblib.load(path)
        head, backbone = bundle["model"], Backbone(bundle["backbone"])
        self.name = f"{bundle['backbone']} + {bundle.get('name', 'head')}"
        self._predict = lambda im: float(np.expm1(head.predict(backbone.embed([im])))[0])

    def _load_finetuned(self, path: Path):
        import torch

        from ml.backbone import pick_device
        from ml.finetune import MassRegressor, make_transform

        ckpt = torch.load(path, map_location="cpu")
        device = pick_device()
        model = MassRegressor(ckpt["backbone"])
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()
        tf = make_transform(train=False)
        self.name = f"{ckpt['backbone']} fine-tuned"

        def predict(im: Image.Image) -> float:
            with torch.inference_mode():
                x = tf(im.convert("RGB")).unsqueeze(0).to(device)
                return float(np.expm1(model(x).float().cpu().numpy())[0])

        self._predict = predict

    def grams(self, image: Image.Image) -> float:
        return max(0.0, self._predict(image))
