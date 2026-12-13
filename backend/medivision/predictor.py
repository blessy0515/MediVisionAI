"""Inference wrapper used by the API and the error-analysis script."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import CLASSES
from .data import build_transforms
from .gradcam import GradCAM, lung_focus_score, overlay_heatmap
from .models import build_model


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str | torch.device = "cpu"):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.arch: str = ckpt["arch"]
        self.classes: list[str] = ckpt.get("classes", CLASSES)
        self.img_size: int = ckpt.get("img_size", 224)
        self.test_metrics: dict = ckpt.get("test_metrics", {})
        self.device = torch.device(device)
        self.model = build_model(self.arch, num_classes=len(self.classes), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.transform = build_transforms(self.img_size, train=False)
        self.cam = GradCAM(self.model)

    def _tensor(self, img: Image.Image) -> torch.Tensor:
        return self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict_proba(self, img: Image.Image) -> np.ndarray:
        return torch.softmax(self.model(self._tensor(img)), 1)[0].cpu().numpy()

    def predict(self, img: Image.Image, gradcam: bool = True, explain_class: int | None = None) -> dict:
        img = img.convert("RGB")
        x = self._tensor(img)
        if gradcam:
            heat, probs = self.cam(x, explain_class)
            heat, probs = heat[0], probs[0]
        else:
            probs, heat = self.predict_proba(img), None

        pred = int(probs.argmax())
        out = {
            "diagnosis": self.classes[pred],
            "class_index": pred,
            "confidence": round(float(probs[pred]) * 100, 1),
            "probabilities": {c: round(float(p), 4) for c, p in zip(self.classes, probs)},
            "model": self.arch,
        }
        if heat is not None:
            # Overlay on the original image at a display-friendly size.
            disp = img.copy()
            disp.thumbnail((512, 512))
            overlay = overlay_heatmap(np.asarray(disp), heat)
            out["gradcam"] = to_data_url(overlay)
            out["gradcam_class"] = self.classes[pred if explain_class is None else explain_class]
            out["lung_focus"] = round(lung_focus_score(heat), 3)
        return out


def to_data_url(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
