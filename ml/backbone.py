"""Frozen image backbone shared by feature extraction, training and inference.

We use DINOv2 (self-supervised ViT, Apache-2.0) as a frozen feature extractor. The embedding is the
CLS token concatenated with the mean of the patch tokens, which keeps both global and "how much
stuff is on the plate" information.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

DEFAULT_BACKBONE = "facebook/dinov2-small"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Backbone:
    def __init__(self, name: str = DEFAULT_BACKBONE, device: torch.device | None = None):
        from transformers import AutoImageProcessor, AutoModel

        self.name = name
        self.device = device or pick_device()
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()

    @property
    def dim(self) -> int:
        return self.model.config.hidden_size * 2

    @torch.inference_mode()
    def embed(self, images: list[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=[im.convert("RGB") for im in images], return_tensors="pt").to(self.device)
        hidden = self.model(**inputs).last_hidden_state  # (B, 1 + patches, D)
        feats = torch.cat([hidden[:, 0], hidden[:, 1:].mean(dim=1)], dim=1)
        return feats.float().cpu().numpy()
