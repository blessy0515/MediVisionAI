"""Grad-CAM for arbitrary images from the command line.

    python -m medivision.explain --checkpoint runs/resnet50/best.pt img1.jpeg img2.jpeg
    python -m medivision.explain --compare runs/*/best.pt --images img.jpeg   # same image, all models

Saves one PNG per image (or one comparison grid) into ``--out-dir``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from .gradcam import overlay_heatmap  # noqa: E402
from .predictor import Predictor  # noqa: E402


def explain_image(pred: Predictor, path: str):
    img = Image.open(path).convert("RGB")
    img.thumbnail((448, 448))
    rgb = np.asarray(img)
    heats, probs = [], None
    for k in range(len(pred.classes)):
        h, probs = pred.cam(pred._tensor(img), k)
        heats.append(h[0])
    return rgb, heats, probs[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", help="one model: per-class Grad-CAM for each image")
    ap.add_argument("--compare", nargs="+", help="several checkpoints: compare their Grad-CAMs on the same images")
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("positional_images", nargs="*")
    ap.add_argument("--out-dir", default="gradcam_out")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    images = args.images + args.positional_images
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.compare:
        preds = [Predictor(c, args.device) for c in args.compare]
        for path in images:
            fig, axes = plt.subplots(1, len(preds) + 1, figsize=(3.2 * (len(preds) + 1), 3.6))
            rgb = None
            for ax, p in zip(axes[1:], preds):
                img = Image.open(path).convert("RGB")
                img.thumbnail((448, 448))
                rgb = np.asarray(img)
                r = p.predict(img, gradcam=False)
                h, _ = p.cam(p._tensor(img), r["class_index"])
                ax.imshow(overlay_heatmap(rgb, h[0]))
                ax.set_title(f"{p.arch}\n{r['diagnosis']} {r['confidence']:.0f}%", fontsize=8)
                ax.axis("off")
            axes[0].imshow(rgb)
            axes[0].set_title(Path(path).name, fontsize=8)
            axes[0].axis("off")
            fig.tight_layout()
            dst = out / f"{Path(path).stem}_models.png"
            fig.savefig(dst, dpi=120)
            plt.close(fig)
            print(dst)
        return

    if not args.checkpoint:
        ap.error("give --checkpoint or --compare")
    pred = Predictor(args.checkpoint, args.device)
    for path in images:
        rgb, heats, probs = explain_image(pred, path)
        fig, axes = plt.subplots(1, len(heats) + 1, figsize=(3.2 * (len(heats) + 1), 3.6))
        axes[0].imshow(rgb)
        axes[0].set_title(f"{Path(path).name}\npred: {pred.classes[int(probs.argmax())]}", fontsize=8)
        for ax, h, c, p in zip(axes[1:], heats, pred.classes, probs):
            ax.imshow(overlay_heatmap(rgb, h))
            ax.set_title(f"evidence for {c}\np={p:.2f}", fontsize=8)
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        dst = out / f"{Path(path).stem}_gradcam.png"
        fig.savefig(dst, dpi=120)
        plt.close(fig)
        print(dst)


if __name__ == "__main__":
    main()
