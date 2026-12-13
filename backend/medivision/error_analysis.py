"""Investigate a trained model's misclassified images.

    python -m medivision.error_analysis --run-dir runs/resnet50

Reads ``<run-dir>/test_predictions.csv`` and ``best.pt`` and writes
``<run-dir>/error_analysis/``:

    error_analysis.md          - written report with all findings below
    misclassified.csv          - every error with confidence, margin, image stats, CAM focus
    gallery_<true>_as_<pred>.png - original | Grad-CAM(predicted) | Grad-CAM(true) per error
    confidence_hist.png        - confidence of correct vs wrong predictions
    reliability.png            - calibration curve
    image_stats.png            - brightness / contrast / size of errors vs correct

Questions it answers:
  * Which class pairs get confused, and how often?
  * Are errors confident (dangerous) or borderline (could be flagged for review)?
  * Is the model calibrated?
  * Do errors correlate with image properties (exposure, contrast, resolution)?
  * Are errors concentrated in a few patients?
  * Does Grad-CAM attention on errors drift outside the lungs (shortcut learning)?
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from .config import CLASSES  # noqa: E402
from .gradcam import lung_focus_score, overlay_heatmap  # noqa: E402
from .predictor import Predictor  # noqa: E402

SHORT = {"Normal": "normal", "Bacterial Pneumonia": "bacterial", "Viral Pneumonia": "viral"}


def load_rows(path: Path) -> list[dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["true"], r["pred"] = int(r["true"]), int(r["pred"])
        r["probs"] = np.array([float(r[f"p_{c}"]) for c in CLASSES])
        srt = np.sort(r["probs"])[::-1]
        r["confidence"], r["margin"] = float(srt[0]), float(srt[0] - srt[1])
        r["correct"] = r["true"] == r["pred"]
    return rows


def image_stats(path: str) -> dict:
    img = Image.open(path)
    w, h = img.size
    g = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    return {"width": w, "height": h, "aspect": w / h, "brightness": float(g.mean()), "contrast": float(g.std()),
            "dark_frac": float((g < 0.1).mean())}


def reliability_plot(conf, correct, path, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    xs, accs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean())
            accs.append(correct[m].mean())
            counts.append(m.sum())
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect calibration")
    ax.plot(xs, accs, "o-", lw=2, label="model")
    for x, a, c in zip(xs, accs, counts):
        ax.annotate(str(c), (x, a), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title("Reliability diagram (n per bin)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def gallery(predictor: Predictor, errs: list[dict], path: Path, title: str) -> None:
    n = len(errs)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for i, r in enumerate(errs):
        img = Image.open(r["path"]).convert("RGB")
        img.thumbnail((384, 384))
        rgb = np.asarray(img)
        x = predictor._tensor(img)
        heat_pred, _ = predictor.cam(x, r["pred"])
        heat_true, _ = predictor.cam(x, r["true"])
        panels = [(rgb, Path(r["path"]).name),
                  (overlay_heatmap(rgb, heat_pred[0]), f"CAM: {CLASSES[r['pred']]} (pred, {r['confidence']:.0%})"),
                  (overlay_heatmap(rgb, heat_true[0]), f"CAM: {CLASSES[r['true']]} (true, {r['probs'][r['true']]:.0%})")]
        for ax, (im, t) in zip(axes[i], panels):
            ax.imshow(im)
            ax.set_title(t, fontsize=8)
            ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (3 * n)))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def analyse(run_dir: Path, split: str = "test", per_pair: int = 6, cam_sample: int = 150, device: str = "cpu",
            seed: int = 0) -> Path:
    out = run_dir / "error_analysis"
    out.mkdir(exist_ok=True)
    rows = load_rows(run_dir / f"{split}_predictions.csv")
    errors = [r for r in rows if not r["correct"]]
    correct = [r for r in rows if r["correct"]]
    predictor = Predictor(run_dir / "best.pt", device=device)
    rng = np.random.default_rng(seed)
    md = [f"# Error analysis: {predictor.arch} ({split} set)", "",
          f"{len(errors)} of {len(rows)} images misclassified ({len(errors) / len(rows):.1%} error rate).", ""]

    # 1. Confusion pairs ---------------------------------------------------
    pairs = Counter((r["true"], r["pred"]) for r in errors)
    totals = Counter(r["true"] for r in rows)
    md += ["## 1. Which classes get confused", "", "| True | Predicted as | Count | % of true class | % of all errors |",
           "|---|---|---:|---:|---:|"]
    for (t, p), c in pairs.most_common():
        md.append(f"| {CLASSES[t]} | {CLASSES[p]} | {c} | {c / totals[t]:.1%} | {c / max(len(errors), 1):.1%} |")
    bv = pairs.get((1, 2), 0) + pairs.get((2, 1), 0)
    pn = sum(c for (t, p), c in pairs.items() if (t == 0) != (p == 0))
    bv_note = ("Most errors are subtype confusions, which is expected: the two look similar on X-ray and radiologists "
               "also rely on clinical context." if bv > len(errors) / 2 else
               "Subtype confusion is not the main failure mode here; look at the pneumonia/normal errors first.")
    md += ["", f"- Bacterial <-> viral confusions: **{bv}** ({bv / max(len(errors), 1):.0%} of errors). {bv_note}",
           f"- Errors that change the pneumonia/normal decision: **{pn}** "
           f"(missed pneumonia: {sum(c for (t, p), c in pairs.items() if t != 0 and p == 0)}, "
           f"false alarms: {sum(c for (t, p), c in pairs.items() if t == 0 and p != 0)}). "
           "Missed pneumonia is the clinically costly kind.", ""]

    # 2. Confidence ------------------------------------------------------------
    conf_c = np.array([r["confidence"] for r in correct])
    conf_e = np.array([r["confidence"] for r in errors]) if errors else np.array([])
    hi_conf = [r for r in errors if r["confidence"] >= 0.9]
    border = [r for r in errors if r["margin"] < 0.15]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bins = np.linspace(1 / len(CLASSES), 1, 21)
    ax.hist(conf_c, bins=bins, alpha=0.6, label=f"correct (n={len(conf_c)})", density=True)
    if len(conf_e):
        ax.hist(conf_e, bins=bins, alpha=0.6, label=f"wrong (n={len(conf_e)})", density=True)
    ax.set_xlabel("max softmax probability")
    ax.set_ylabel("density")
    ax.set_title("Prediction confidence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "confidence_hist.png", dpi=130)
    plt.close(fig)
    all_conf = np.array([r["confidence"] for r in rows])
    all_ok = np.array([r["correct"] for r in rows], dtype=float)
    reliability_plot(all_conf, all_ok, out / "reliability.png")

    md += ["## 2. How confident are the mistakes", "",
           f"- Median confidence: correct **{np.median(conf_c):.2f}**, wrong **{np.median(conf_e) if len(conf_e) else float('nan'):.2f}**.",
           f"- High-confidence errors (>= 90%): **{len(hi_conf)}**. These are the dangerous ones: a user would trust them.",
           f"- Borderline errors (top-2 margin < 0.15): **{len(border)}**. These could be caught by flagging low-margin predictions for review.",
           ]
    for thr in (0.6, 0.7, 0.8):
        keep = all_conf >= thr
        if keep.any():
            md.append(f"- If predictions below {thr:.0%} confidence were referred to a human: coverage "
                      f"{keep.mean():.0%}, accuracy on the rest {all_ok[keep].mean():.1%} (vs {all_ok.mean():.1%} overall).")
    md += ["", "![confidence](confidence_hist.png) ![reliability](reliability.png)", ""]

    # 3. Image properties ----------------------------------------------------
    for r in rows:
        r.update(image_stats(r["path"]))
    feats = ["brightness", "contrast", "dark_frac", "width", "height", "aspect"]
    md += ["## 3. Do errors correlate with image properties", "",
           "| Property | Correct (median) | Wrong (median) | Mann-Whitney p |", "|---|---:|---:|---:|"]
    sig = []
    if errors:
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
        for ax, f in zip(axes, ["brightness", "contrast", "width", "aspect"]):
            ax.boxplot([[r[f] for r in correct], [r[f] for r in errors]], tick_labels=["correct", "wrong"])
            ax.set_title(f)
        fig.tight_layout()
        fig.savefig(out / "image_stats.png", dpi=120)
        plt.close(fig)
    for f in feats:
        a, b = [r[f] for r in correct], [r[f] for r in errors]
        p = mannwhitneyu(a, b).pvalue if len(a) > 1 and len(b) > 1 else float("nan")
        if p == p and p < 0.05:
            sig.append(f)
        md.append(f"| {f} | {np.median(a):.3f} | {np.median(b) if b else float('nan'):.3f} | {_fmt_p(p) if p == p else 'n/a'} |")
    md += ["", ("- Significant differences (p < 0.05): **" + ", ".join(sig) + "**. Check the galleries for over/under-exposed "
                "or low-resolution films; consider histogram equalisation (CLAHE) or more brightness/contrast augmentation.")
           if sig else "- No image property differs significantly between errors and correct predictions.",
           "", "![image stats](image_stats.png)" if errors else "", ""]

    # 4. Patients --------------------------------------------------------------
    by_patient = Counter(r["patient"] for r in errors)
    multi = {p: c for p, c in by_patient.items() if c > 1}
    md += ["## 4. Are errors concentrated in a few patients", "",
           f"- Errors span **{len(by_patient)}** patients; **{len(multi)}** patients account for "
           f"{sum(multi.values())} errors (more than one wrong image each).", ""]
    if multi:
        md.append("- Most affected: " + ", ".join(f"{p} ({c})" for p, c in Counter(multi).most_common(5)))
        md.append("")

    # 5. Grad-CAM focus --------------------------------------------------------
    sample_c = [correct[i] for i in rng.choice(len(correct), min(cam_sample, len(correct)), replace=False)] if correct else []
    for r in errors + sample_c:
        img = Image.open(r["path"]).convert("RGB")
        heat, _ = predictor.cam(predictor._tensor(img), r["pred"])
        r["cam_focus"] = lung_focus_score(heat[0])
    fe = [r["cam_focus"] for r in errors]
    fc = [r["cam_focus"] for r in sample_c]
    p = mannwhitneyu(fc, fe).pvalue if len(fe) > 1 and len(fc) > 1 else float("nan")
    off = [r for r in errors if r["cam_focus"] < 0.7]
    md += ["## 5. Where does the model look (Grad-CAM)", "",
           "`cam_focus` = share of Grad-CAM mass inside the central 76% of the image. Low values mean attention on borders, "
           "text markers or devices, a known shortcut in chest X-ray models.", "",
           f"- Mean focus: correct **{np.mean(fc) if fc else float('nan'):.3f}** (sample of {len(fc)}), "
           f"wrong **{np.mean(fe) if fe else float('nan'):.3f}** (p = {_fmt_p(p) if p == p else 'n/a'}).",
           f"- Errors with focus < 0.7 (likely looking outside the lungs): **{len(off)}**.", ""]

    # 6. Galleries -------------------------------------------------------------
    md += ["## 6. Galleries", "", "Each row: original | Grad-CAM for the predicted class | Grad-CAM for the true class. "
           "Highest-confidence errors first.", ""]
    for (t, pcls), _ in pairs.most_common():
        errs = sorted([r for r in errors if r["true"] == t and r["pred"] == pcls], key=lambda r: -r["confidence"])[:per_pair]
        name = f"gallery_{SHORT[CLASSES[t]]}_as_{SHORT[CLASSES[pcls]]}.png"
        gallery(predictor, errs, out / name, f"True {CLASSES[t]} predicted as {CLASSES[pcls]}")
        md += [f"### {CLASSES[t]} -> {CLASSES[pcls]}", "", f"![{name}]({name})", ""]

    # Recommendations ---------------------------------------------------------
    md += ["## Suggested next steps", ""]
    if bv > len(errors) / 2:
        md.append("- Most errors are bacterial vs viral. Report the binary pneumonia/normal result with more weight in the UI, "
                  "and treat the subtype as a secondary, lower-confidence output.")
    if hi_conf:
        md.append(f"- {len(hi_conf)} high-confidence errors: review them with a clinician for label noise "
                  "(Kermany labels are known to contain some), and consider temperature scaling for calibration.")
    if off:
        md.append("- Some errors attend outside the lungs: try lung-field cropping/segmentation or masking text markers.")
    if sig:
        md.append(f"- Errors differ in {', '.join(sig)}: add CLAHE preprocessing or stronger exposure augmentation.")
    md.append("- Use a confidence threshold (section 2) to route uncertain cases to human review.")

    # CSV ------------------------------------------------------------------
    with open(out / "misclassified.csv", "w", newline="") as f:
        cols = ["path", "patient", "true_name", "pred_name", "confidence", "margin", *[f"p_{c}" for c in CLASSES],
                "cam_focus", *feats]
        w = csv.writer(f)
        w.writerow(cols)
        for r in sorted(errors, key=lambda r: -r["confidence"]):
            w.writerow([r["path"], r["patient"], r["true_name"], r["pred_name"], f"{r['confidence']:.4f}", f"{r['margin']:.4f}",
                        *[f"{v:.4f}" for v in r["probs"]], f"{r['cam_focus']:.3f}", *[f"{r[k]:.4f}" for k in feats]])

    (out / "error_analysis.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:40]))
    print(f"\nFull report: {out / 'error_analysis.md'}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--per-pair", type=int, default=6, help="images per confusion pair in galleries")
    ap.add_argument("--cam-sample", type=int, default=150, help="correct images sampled for the Grad-CAM focus baseline")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    analyse(Path(args.run_dir), args.split, args.per_pair, args.cam_sample, args.device)


if __name__ == "__main__":
    main()
