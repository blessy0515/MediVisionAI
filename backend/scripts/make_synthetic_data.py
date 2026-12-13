"""Generate a tiny fake chest X-ray dataset in the Kermany folder/file-name layout.

For smoke tests and CI only: the images are cartoons (two dark lung fields;
bacterial = one dense focal opacity, viral = diffuse bilateral haze), so a
model can learn them, but results mean nothing clinically.

    python scripts/make_synthetic_data.py --out data/synthetic --per-class 60
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _xray(rng: np.random.Generator, kind: int, size: int) -> np.ndarray:
    img = np.full((size, size), 170, np.float32) + rng.normal(0, 6, (size, size))
    s = size / 128
    cy = int(size * 0.52)
    lungs = [(int(size * 0.32), cy), (int(size * 0.68), cy)]
    mask = np.zeros((size, size), np.float32)
    for cx, cy_ in lungs:
        cv2.ellipse(mask, (cx + int(rng.integers(-3, 4) * s), cy_), (int(18 * s), int(34 * s)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 2 * s)
    img -= mask * 110

    if kind == 1:  # bacterial: one dense lobar consolidation
        cx, cy_ = lungs[int(rng.integers(0, 2))]
        blob = np.zeros_like(img)
        cv2.circle(blob, (cx + int(rng.integers(-6, 7) * s), cy_ + int(rng.integers(0, 20) * s)), int(rng.integers(9, 14) * s), 1.0, -1)
        img += cv2.GaussianBlur(blob, (0, 0), 3 * s) * 95 * mask
    elif kind == 2:  # viral: diffuse bilateral interstitial haze
        haze = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 1.5 * s)
        img += (haze > 0.5) * 55 * mask + 25 * mask

    img = img * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15)  # exposure variation
    return np.clip(img, 0, 255).astype(np.uint8)


def make(out: Path, per_class: int = 60, test_per_class: int = 20, size: int = 128, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    patient = 1
    for split, n in (("train", per_class), ("val", 3), ("test", test_per_class)):
        for kind in range(3):
            folder = out / split / ("NORMAL" if kind == 0 else "PNEUMONIA")
            folder.mkdir(parents=True, exist_ok=True)
            i = 0
            while i < n:
                n_imgs = int(rng.integers(1, 4))  # 1-3 images per patient
                for j in range(min(n_imgs, n - i)):
                    if kind == 0:
                        name = f"IM-{patient:04d}-{j + 1:04d}.jpeg"
                    else:
                        name = f"person{patient}_{'bacteria' if kind == 1 else 'virus'}_{i + j}.jpeg"
                    cv2.imwrite(str(folder / name), _xray(rng, kind, size))
                i += n_imgs
                patient += 1
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--test-per-class", type=int, default=20)
    ap.add_argument("--size", type=int, default=128)
    a = ap.parse_args()
    print(make(Path(a.out), a.per_class, a.test_per_class, a.size))
