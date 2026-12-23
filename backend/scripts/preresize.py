"""Shrink a chest X-ray dataset once so training isn't limited by JPEG decoding.

Kermany images are ~1000-2900 px; decoding them every epoch dominates training
time on Colab's 2 CPU cores. Training resizes to 224 px anyway, so a copy with
the short side at 288 px gives the same results several times faster.

File names and folder layout are kept, so labels and patient IDs still parse.
Only the top-level train/val/test folders are copied (the Kaggle zip also
contains a duplicate chest_xray/chest_xray tree and __MACOSX junk).

    python scripts/preresize.py data/chest_xray data/xray_288 --size 288
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

EXTS = {".jpg", ".jpeg", ".png"}


def _one(job):
    src, dst, size = job
    if dst.exists():
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(src)
    img.draft("L", (size, size))  # fast JPEG decode at reduced scale
    img = img.convert("L")
    w, h = img.size
    s = size / min(w, h)
    if s < 1:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    img.save(dst.with_suffix(".jpeg"), quality=95)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--size", type=int, default=288)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    jobs = []
    for split in ("train", "val", "test"):
        for p in sorted((src / split).rglob("*")):
            if p.suffix.lower() in EXTS and not p.name.startswith("."):
                jobs.append((p, (dst / p.relative_to(src)).with_suffix(".jpeg"), a.size))
    with Pool(a.workers) as pool:
        done = sum(pool.imap_unordered(_one, jobs, chunksize=32))
    print(f"{len(jobs)} images ({done} new) -> {dst}")


if __name__ == "__main__":
    main()
