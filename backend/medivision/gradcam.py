"""Grad-CAM (Selvaraju et al., 2017) for any model in ``medivision.models``.

    cam = GradCAM(model)                 # hooks the right layer automatically
    heatmap, probs = cam(x, class_idx)   # heatmap: HxW float in [0, 1]
    overlay = overlay_heatmap(rgb_uint8, heatmap)

The class score's gradient w.r.t. the last convolutional feature maps is
global-average-pooled into one weight per channel; the weighted sum of the
feature maps, passed through ReLU, shows where the evidence *for* that class
lies in the image.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import gradcam_layer


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model
        self.layer = target_layer if target_layer is not None else gradcam_layer(model)
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        self._handle = self.layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inp, out):
        self._acts = out
        if out.requires_grad:
            out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self._grads = grad

    def remove(self) -> None:
        self._handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | list[int] | None = None):
        """Compute Grad-CAM for a batch.

        Args:
            x: [B,3,H,W] normalised input.
            class_idx: class to explain (int for all, list per image, or None = predicted class).
        Returns:
            heatmaps: np.ndarray [B,H,W] in [0,1] (input resolution)
            probs:    np.ndarray [B,K] softmax probabilities
        """
        was_training = self.model.training
        self.model.eval()
        x = x.detach().requires_grad_(True)  # ensure graph even if all params are frozen
        with torch.enable_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, 1)
            if class_idx is None:
                idx = logits.argmax(1)
            elif isinstance(class_idx, int):
                idx = torch.full((x.size(0),), class_idx, device=x.device, dtype=torch.long)
            else:
                idx = torch.as_tensor(class_idx, device=x.device, dtype=torch.long)
            self.model.zero_grad(set_to_none=True)
            score = logits.gather(1, idx[:, None]).sum()
            score.backward()

        acts, grads = self._acts.detach(), self._grads.detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)          # [B,C,1,1]
        cam = F.relu((weights * acts).sum(1, keepdim=True))     # [B,1,h,w]
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        flat = cam.flatten(1)
        lo, hi = flat.min(1, keepdim=True)[0], flat.max(1, keepdim=True)[0]
        cam = ((flat - lo) / (hi - lo + 1e-8)).view_as(cam)
        if was_training:
            self.model.train()
        return cam.cpu().numpy(), probs.detach().cpu().numpy()


def overlay_heatmap(rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45,
                    colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """Blend a [0,1] heatmap onto an RGB uint8 image (resized to match the image)."""
    h, w = rgb.shape[:2]
    hm = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    hm_u8 = np.uint8(np.clip(hm, 0, 1) * 255)
    color = cv2.cvtColor(cv2.applyColorMap(hm_u8, colormap), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 1 - alpha, color, alpha, 0)


def lung_focus_score(heatmap: np.ndarray, border: float = 0.12) -> float:
    """Share of Grad-CAM mass that falls *inside* the central region of the image.

    A crude but useful shortcut-learning check: chest X-ray classifiers are
    known to latch onto text markers, borders and devices near the image edges.
    Values well below ~0.7 suggest the model is looking outside the lung fields.
    """
    h, w = heatmap.shape
    by, bx = int(h * border), int(w * border)
    total = heatmap.sum() + 1e-8
    return float(heatmap[by:h - by, bx:w - bx].sum() / total)
