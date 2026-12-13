"""Train and compare several architectures on the same splits.

    python -m medivision.compare --data-dir data/chest_xray \
        --models simple_cnn resnet50 efficientnet_b0 densenet121

Any extra flags are forwarded to ``medivision.train`` (e.g. ``--epochs-finetune 8``).
Use ``--skip-training`` to rebuild the comparison from existing run folders.

Outputs in ``<out-dir>/comparison/``:
    comparison.csv / comparison.md   - metric table with 95% bootstrap CIs
    metrics_bar.png                  - precision / recall / F1 / AUC per model
    roc_overlay.png                  - pneumonia-vs-normal ROC for all models
    mcnemar.csv                      - paired significance tests vs. the best model
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest, chi2  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score, roc_curve  # noqa: E402

from .config import CLASSES  # noqa: E402

DISPLAY = {"simple_cnn": "Custom CNN (scratch)", "resnet50": "ResNet-50", "resnet18": "ResNet-18",
           "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121"}


def load_predictions(path: Path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["true"]) for r in rows])
    probs = np.array([[float(r[f"p_{c}"]) for c in CLASSES] for r in rows])
    paths = [r["path"] for r in rows]
    return y, probs, paths


def bootstrap_ci(y, probs, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% percentile CIs for macro-F1 and macro one-vs-rest AUC."""
    rng = np.random.default_rng(seed)
    n = len(y)
    f1s, aucs = [], []
    pred = probs.argmax(1)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < len(CLASSES):
            continue
        f1s.append(f1_score(y[i], pred[i], average="macro", zero_division=0))
        aucs.append(roc_auc_score(y[i], probs[i], multi_class="ovr", average="macro"))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if a else (float("nan"),) * 2  # noqa: E731
    return {"f1_ci": q(f1s), "auc_ci": q(aucs)}


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Paired test: do two models make errors on different images more than chance?"""
    b = int((correct_a & ~correct_b).sum())  # A right, B wrong
    c = int((~correct_a & correct_b).sum())  # A wrong, B right
    if b + c == 0:
        p = 1.0
    elif b + c < 25:
        p = binomtest(b, b + c, 0.5).pvalue  # exact test for small counts
    else:
        stat = (abs(b - c) - 1) ** 2 / (b + c)
        p = float(chi2.sf(stat, 1))
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(p)}


def build_comparison(run_root: Path, models: list[str]) -> list[dict]:
    out = run_root / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    rows, preds = [], {}
    for name in models:
        mpath = run_root / name / "metrics.json"
        ppath = run_root / name / "test_predictions.csv"
        if not mpath.exists() or not ppath.exists():
            print(f"[skip] {name}: no results in {run_root / name}")
            continue
        s = json.loads(mpath.read_text())
        y, probs, paths = load_predictions(ppath)
        preds[name] = (y, probs, paths)
        t = s["test"]
        ci = bootstrap_ci(y, probs)
        rows.append({
            "model": name, "display": DISPLAY.get(name, name), "pretrained": s["pretrained"],
            "params_M": s["params"] / 1e6, "latency_ms": s["latency_ms"], "train_min": s["train_minutes"],
            "accuracy": t["accuracy"], "precision": t["precision_macro"], "recall": t["recall_macro"],
            "f1": t["f1_macro"], "f1_lo": ci["f1_ci"][0], "f1_hi": ci["f1_ci"][1],
            "auc": t["auc_macro"], "auc_lo": ci["auc_ci"][0], "auc_hi": ci["auc_ci"][1],
            "sensitivity": t["pneumonia_vs_normal"]["sensitivity"],
            "specificity": t["pneumonia_vs_normal"]["specificity"],
            "binary_auc": t["pneumonia_vs_normal"]["auc"], "ece": t["ece"],
            **{f"f1_{c}": t["per_class"][c]["f1"] for c in CLASSES},
        })
    if not rows:
        raise SystemExit("No finished runs to compare.")

    rows.sort(key=lambda r: r["f1"], reverse=True)
    best = rows[0]["model"]

    # ---- table ----------------------------------------------------------------
    with open(out / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = ["| Model | Params (M) | Acc | Precision | Recall | F1 (95% CI) | AUC (95% CI) | Sens. | Spec. | ECE | ms/img |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['display']} | {r['params_M']:.1f} | {r['accuracy']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | "
                  f"{r['f1']:.3f} ({r['f1_lo']:.3f}-{r['f1_hi']:.3f}) | {r['auc']:.3f} ({r['auc_lo']:.3f}-{r['auc_hi']:.3f}) | "
                  f"{r['sensitivity']:.3f} | {r['specificity']:.3f} | {r['ece']:.3f} | {r['latency_ms']:.1f} |")
    md += ["", "Precision / recall / F1 / AUC are macro-averaged over the 3 classes. Sens./Spec. are for "
           "pneumonia (any) vs normal. CIs from 1000 bootstrap resamples of the test set.", "",
           "Per-class F1:", "", "| Model | " + " | ".join(CLASSES) + " |", "|---|" + "---:|" * len(CLASSES)]
    for r in rows:
        md.append(f"| {r['display']} | " + " | ".join(f"{r[f'f1_{c}']:.3f}" for c in CLASSES) + " |")

    # ---- McNemar vs best ---------------------------------------------------
    yb, pb, paths_b = preds[best]
    order_b = {p: i for i, p in enumerate(paths_b)}
    correct_best = pb.argmax(1) == yb
    tests = []
    for name, (y, probs, paths) in preds.items():
        if name == best:
            continue
        idx = np.array([order_b[p] for p in paths])
        correct = np.zeros_like(correct_best)
        correct[idx] = probs.argmax(1) == y
        tests.append({"best": best, "other": name, **mcnemar(correct_best, correct)})
    if tests:
        with open(out / "mcnemar.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(tests[0].keys()))
            w.writeheader()
            w.writerows(tests)
        md += ["", f"McNemar test vs. best model ({DISPLAY.get(best, best)}):", "",
               "| Other model | best right / other wrong | best wrong / other right | p-value |", "|---|---:|---:|---:|"]
        for t in tests:
            md.append(f"| {DISPLAY.get(t['other'], t['other'])} | {t['a_right_b_wrong']} | {t['a_wrong_b_right']} | {t['p_value']:.4f} |")
    (out / "comparison.md").write_text("\n".join(md) + "\n")

    # ---- plots -------------------------------------------------------------
    metrics = ["precision", "recall", "f1", "auc"]
    x = np.arange(len(metrics))
    width = 0.8 / len(rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, r in enumerate(rows):
        vals = [r[m] for m in metrics]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=r["display"])
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
    ax.set_xticks(x, ["Precision", "Recall", "F1", "ROC-AUC"])
    lo = min(min(r[m] for m in metrics) for r in rows)
    ax.set_ylim(max(0, lo - 0.1), 1.06)
    ax.set_ylabel("macro average (test)")
    ax.set_title("Model comparison")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(rows), frameon=False)
    fig.tight_layout()
    fig.savefig(out / "metrics_bar.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for r in rows:
        y, probs, _ = preds[r["model"]]
        yb_ = (y != 0).astype(int)
        if yb_.min() == yb_.max():
            continue
        fpr, tpr, _ = roc_curve(yb_, 1 - probs[:, 0])
        ax.plot(fpr, tpr, lw=2, label=f"{r['display']} (AUC={r['binary_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("Sensitivity")
    ax.set_title("Pneumonia vs normal ROC (test)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "roc_overlay.png", dpi=130)
    plt.close(fig)

    print("\n" + "\n".join(md))
    print(f"\nBest model by macro-F1: {best}. Comparison saved to {out}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir")
    ap.add_argument("--models", nargs="+", default=["simple_cnn", "resnet50", "efficientnet_b0", "densenet121"])
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--skip-training", action="store_true")
    args, passthrough = ap.parse_known_args(argv)

    if not args.skip_training:
        if not args.data_dir:
            ap.error("--data-dir is required unless --skip-training")
        from .train import main as train_main
        for m in args.models:
            print(f"\n######## training {m} ########")
            train_main(["--data-dir", args.data_dir, "--model", m, "--out-dir", args.out_dir, *passthrough])
    return build_comparison(Path(args.out_dir), args.models)


if __name__ == "__main__":
    main()
