"""Classification metrics and plots: precision, recall, F1, ROC-AUC, confusion matrix."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from .config import CLASSES  # noqa: E402


def _safe_auc(y_bin: np.ndarray, score: np.ndarray) -> float:
    if y_bin.min() == y_bin.max():  # only one class present -> AUC undefined
        return float("nan")
    return float(roc_auc_score(y_bin, score))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(1)
    correct = (probs.argmax(1) == y_true).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def compute_metrics(y_true, probs, classes: list[str] = CLASSES) -> dict:
    """Full metric report for a multi-class problem.

    Includes:
      * accuracy, macro/weighted precision, recall, F1
      * per-class precision/recall/F1/support and one-vs-rest ROC-AUC
      * macro ROC-AUC (OvR) and average precision
      * a clinically oriented binary view: pneumonia (any) vs normal,
        with sensitivity, specificity and AUC using p(pneumonia) = 1 - p(normal)
    """
    y_true = np.asarray(y_true)
    probs = np.asarray(probs, dtype=float)
    k = len(classes)
    y_pred = probs.argmax(1)

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(k), zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    per_class = {}
    aucs, aps = [], []
    for i, c in enumerate(classes):
        yb = (y_true == i).astype(int)
        auc = _safe_auc(yb, probs[:, i])
        ap = float(average_precision_score(yb, probs[:, i])) if yb.any() else float("nan")
        aucs.append(auc)
        aps.append(ap)
        per_class[c] = {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                        "support": int(s[i]), "auc": auc, "average_precision": ap}

    # Binary pneumonia-vs-normal (index 0 is Normal).
    yb = (y_true != 0).astype(int)
    pb = (y_pred != 0).astype(int)
    tp = int(((yb == 1) & (pb == 1)).sum())
    tn = int(((yb == 0) & (pb == 0)).sum())
    fp = int(((yb == 0) & (pb == 1)).sum())
    fn = int(((yb == 1) & (pb == 0)).sum())
    binary = {
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "auc": _safe_auc(yb, 1 - probs[:, 0]),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
    if not math.isnan(binary["sensitivity"]) and not math.isnan(binary["precision"]) and (binary["sensitivity"] + binary["precision"]):
        binary["f1"] = 2 * binary["sensitivity"] * binary["precision"] / (binary["sensitivity"] + binary["precision"])
    else:
        binary["f1"] = float("nan")

    valid_aucs = [a for a in aucs if not math.isnan(a)]
    valid_aps = [a for a in aps if not math.isnan(a)]
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(pm), "recall_macro": float(rm), "f1_macro": float(fm),
        "precision_weighted": float(pw), "recall_weighted": float(rw), "f1_weighted": float(fw),
        "auc_macro": float(np.mean(valid_aucs)) if valid_aucs else float("nan"),
        "average_precision_macro": float(np.mean(valid_aps)) if valid_aps else float("nan"),
        "ece": expected_calibration_error(y_true, probs),
        "per_class": per_class,
        "pneumonia_vs_normal": binary,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(k)).tolist(),
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(cm, classes: list[str], path: str | Path, title: str = "Confusion matrix") -> None:
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=25, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc_curves(y_true, probs, classes: list[str], path: str | Path, title: str = "ROC (one-vs-rest)") -> None:
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, c in enumerate(classes):
        yb = (y_true == i).astype(int)
        if yb.min() == yb.max():
            continue
        fpr, tpr, _ = roc_curve(yb, probs[:, i])
        ax.plot(fpr, tpr, lw=2, label=f"{c} (AUC={roc_auc_score(yb, probs[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_history(history: list[dict], path: str | Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], label="val")
    axes[0].set_title("Loss")
    axes[1].plot(ep, [h["val_f1_macro"] for h in history], label="val macro-F1")
    axes[1].plot(ep, [h["val_auc_macro"] for h in history], label="val macro-AUC")
    axes[1].set_title("Validation metrics")
    phase_change = [h["epoch"] for h in history if h.get("phase_start")]
    for a in axes:
        for x in phase_change:
            a.axvline(x - 0.5, color="grey", ls=":", lw=1)
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def format_report(m: dict, classes: list[str] = CLASSES) -> str:
    lines = [
        f"Accuracy           {m['accuracy']:.4f}",
        f"Macro  P/R/F1      {m['precision_macro']:.4f} / {m['recall_macro']:.4f} / {m['f1_macro']:.4f}",
        f"Macro  ROC-AUC     {m['auc_macro']:.4f}",
        f"ECE                {m['ece']:.4f}",
        "",
        f"{'class':<22}{'prec':>8}{'recall':>8}{'f1':>8}{'auc':>8}{'n':>7}",
    ]
    for c in classes:
        pc = m["per_class"][c]
        lines.append(f"{c:<22}{pc['precision']:>8.3f}{pc['recall']:>8.3f}{pc['f1']:>8.3f}{pc['auc']:>8.3f}{pc['support']:>7d}")
    b = m["pneumonia_vs_normal"]
    lines += ["", f"Pneumonia vs Normal: sensitivity {b['sensitivity']:.3f}, specificity {b['specificity']:.3f}, AUC {b['auc']:.3f}"]
    return "\n".join(lines)
