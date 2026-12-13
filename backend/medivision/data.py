"""Dataset loading, patient-grouped splitting and augmentation.

Expected layout (Kermany et al. "Chest X-Ray Images (Pneumonia)", Kaggle):

    chest_xray/
        train/NORMAL/IM-0115-0001.jpeg
        train/PNEUMONIA/person1_bacteria_1.jpeg
        train/PNEUMONIA/person1_virus_6.jpeg
        val/...
        test/...

PNEUMONIA images are split into Bacterial / Viral from the file name, giving
the three classes the frontend shows.

Alternatively use ``layout="imagefolder"`` with one sub-folder per class
(folder names must match ``CLASSES`` case-insensitively, spaces or underscores).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from .config import CLASSES, DEFAULT_IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Sample:
    path: str
    label: int
    group: str  # patient id, used to keep a patient's images in one split


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def kermany_label(path: Path) -> int | None:
    parent = path.parent.name.upper()
    name = path.name.lower()
    if parent == "NORMAL":
        return 0
    if parent == "PNEUMONIA":
        if "bacteria" in name:
            return 1
        if "virus" in name:
            return 2
    return None


def patient_id(path: Path) -> str:
    """Patient identifier from Kermany file names.

    person123_bacteria_456.jpeg -> person123
    IM-0115-0001.jpeg / NORMAL2-IM-0115-0001.jpeg -> IM-0115 (prefix kept)
    Anything else falls back to the file stem (one image == one group).
    """
    name = path.name
    m = re.match(r"(person\d+)_", name, re.IGNORECASE)
    if m:
        return m.group(1).lower()
    m = re.match(r"((?:NORMAL2-)?IM-\d+)", name, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return path.stem


def _iter_images(folder: Path) -> Iterable[Path]:
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in IMG_EXTS and "__MACOSX" not in p.parts and not p.name.startswith("."):
            yield p


def _find_split_dir(root: Path, split: str) -> Path | None:
    """Find e.g. root/train, tolerating the Kaggle zip's nested chest_xray/chest_xray."""
    direct = root / split
    if direct.is_dir():
        return direct
    for p in sorted(root.rglob(split)):
        if p.is_dir() and "__MACOSX" not in p.parts:
            return p
    return None


def _norm(s: str) -> str:
    return re.sub(r"[\s_\-]+", " ", s).strip().lower()


def parse_split(split_dir: Path, layout: str = "kermany") -> list[Sample]:
    samples: list[Sample] = []
    if layout == "kermany":
        for p in _iter_images(split_dir):
            y = kermany_label(p)
            if y is not None:
                samples.append(Sample(str(p), y, patient_id(p)))
    elif layout == "imagefolder":
        lookup = {_norm(c): i for i, c in enumerate(CLASSES)}
        for d in sorted(split_dir.iterdir()):
            if d.is_dir() and _norm(d.name) in lookup:
                for p in _iter_images(d):
                    samples.append(Sample(str(p), lookup[_norm(d.name)], patient_id(p)))
    else:
        raise ValueError(f"Unknown layout {layout!r}")
    return samples


def build_splits(
    data_dir: str | Path,
    layout: str = "kermany",
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, list[Sample]]:
    """Return {'train', 'val', 'test'} sample lists.

    The official Kermany val split has only 16 images, which is far too small to
    pick checkpoints on. We merge official train+val and carve a new
    validation set with StratifiedGroupKFold so no patient appears in both
    train and val (patient-level leakage inflates scores badly on this data).
    The official test split is kept untouched.
    """
    root = Path(data_dir)
    train_dir = _find_split_dir(root, "train")
    test_dir = _find_split_dir(root, "test")
    if train_dir is None or test_dir is None:
        raise FileNotFoundError(f"Could not find train/ and test/ folders under {root}")
    val_dir = _find_split_dir(root, "val")

    pool = parse_split(train_dir, layout)
    if val_dir is not None:
        pool += parse_split(val_dir, layout)
    test = parse_split(test_dir, layout)
    if not pool or not test:
        raise RuntimeError(f"No images found under {root} (layout={layout})")

    n_splits = max(2, round(1 / val_fraction))
    labels = np.array([s.label for s in pool])
    groups = np.array([s.group for s in pool])
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(np.zeros(len(pool)), labels, groups))

    return {
        "train": [pool[i] for i in train_idx],
        "val": [pool[i] for i in val_idx],
        "test": test,
    }


def class_counts(samples: list[Sample], num_classes: int = len(CLASSES)) -> np.ndarray:
    return np.bincount([s.label for s in samples], minlength=num_classes)


# --------------------------------------------------------------------------- #
# Transforms / Dataset
# --------------------------------------------------------------------------- #
def build_transforms(img_size: int = DEFAULT_IMG_SIZE, train: bool = False):
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        # No horizontal flip: chest X-rays have consistent left/right anatomy
        # (heart on patient's left), and flipping creates unrealistic images.
        return transforms.Compose([
            transforms.Resize((int(img_size * 1.12), int(img_size * 1.12))),
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm,
    ])


def load_rgb(path_or_file) -> Image.Image:
    """X-rays are mostly single-channel; pretrained backbones expect 3 channels."""
    img = Image.open(path_or_file)
    return img.convert("RGB")


class XRayDataset(Dataset):
    def __init__(self, samples: list[Sample], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        x = self.transform(load_rgb(s.path))
        return x, s.label, idx


def make_loaders(
    splits: dict[str, list[Sample]],
    img_size: int = DEFAULT_IMG_SIZE,
    batch_size: int = 32,
    num_workers: int = 2,
    balanced_sampling: bool = False,
    seed: int = 42,
) -> dict[str, DataLoader]:
    g = torch.Generator().manual_seed(seed)
    train_ds = XRayDataset(splits["train"], build_transforms(img_size, train=True))
    sampler = None
    if balanced_sampling:
        counts = class_counts(splits["train"])
        w = 1.0 / np.maximum(counts, 1)
        weights = [w[s.label] for s in splits["train"]]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=g)

    pin = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=sampler is None, sampler=sampler,
                            num_workers=num_workers, pin_memory=pin, generator=g, drop_last=len(train_ds) > batch_size),
    }
    for split in ("val", "test"):
        ds = XRayDataset(splits[split], build_transforms(img_size, train=False))
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, pin_memory=pin)
    return loaders
