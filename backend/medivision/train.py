"""Train one model with transfer learning + fine-tuning, then evaluate on test.

Pretrained backbones are trained in two phases:

  1. **Head only** (transfer learning): the ImageNet backbone is frozen
     (including BatchNorm statistics) and only the new classifier head learns.
  2. **Fine-tuning**: all layers are unfrozen and trained with a small learning
     rate, using discriminative LRs (head LR = 10x backbone LR).

``simple_cnn`` (or any model with ``--no-pretrained``) is trained from scratch
in a single phase.

Usage:
    python -m medivision.train --data-dir data/chest_xray --model resnet50
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import CLASSES, DEFAULT_IMG_SIZE, SUPPORTED_MODELS
from .data import build_splits, class_counts, make_loaders
from .metrics import compute_metrics, format_report, plot_confusion_matrix, plot_history, plot_roc_curves
from .models import (
    backbone_parameters,
    build_model,
    count_parameters,
    freeze_backbone,
    head_parameters,
    set_frozen_bn_eval,
    unfreeze_all,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader: DataLoader, criterion, device, optimizer=None, scaler=None, scheduler=None):
    """One pass over ``loader``. Trains if ``optimizer`` is given, else evaluates.

    Returns (mean loss, probs [N,K], labels [N], dataset indices [N]).
    """
    train = optimizer is not None
    if train:
        model.train()
        set_frozen_bn_eval(model)
    else:
        model.eval()

    use_amp = device.type == "cuda"
    total, n = 0.0, 0
    all_probs, all_y, all_idx = [], [], []
    ctx = torch.enable_grad() if train else torch.inference_mode()
    with ctx:
        for x, y, idx in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total += loss.item() * x.size(0)
            n += x.size(0)
            all_probs.append(torch.softmax(logits.float(), 1).detach().cpu())
            all_y.append(y.cpu())
            all_idx.append(idx)
    return total / max(n, 1), torch.cat(all_probs).numpy(), torch.cat(all_y).numpy(), torch.cat(all_idx).numpy()


def _phases(args, pretrained: bool):
    if args.model == "simple_cnn" or not pretrained:
        return [dict(name="scratch", epochs=args.epochs_scratch, freeze=False, lr=args.lr_scratch)]
    phases = []
    if args.epochs_head > 0:
        phases.append(dict(name="head", epochs=args.epochs_head, freeze=True, lr=args.lr_head))
    if args.epochs_finetune > 0:
        phases.append(dict(name="finetune", epochs=args.epochs_finetune, freeze=False, lr=args.lr_finetune))
    return phases


def _optimizer(model, phase, weight_decay):
    if phase["freeze"]:
        freeze_backbone(model)
        return torch.optim.AdamW(head_parameters(model), lr=phase["lr"], weight_decay=weight_decay)
    unfreeze_all(model)
    if phase["name"] == "finetune":
        return torch.optim.AdamW([
            {"params": backbone_parameters(model), "lr": phase["lr"]},
            {"params": head_parameters(model), "lr": phase["lr"] * 10},
        ], weight_decay=weight_decay)
    return torch.optim.AdamW(model.parameters(), lr=phase["lr"], weight_decay=weight_decay)


def fit(model, loaders, criterion, device, args, pretrained: bool):
    history = []
    best = {"score": -1.0, "state": None, "epoch": 0}
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    epoch = 0
    for phase in _phases(args, pretrained):
        opt = _optimizer(model, phase, args.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[g["lr"] for g in opt.param_groups],
            total_steps=max(1, phase["epochs"] * len(loaders["train"])), pct_start=0.15,
        )
        print(f"\n=== phase: {phase['name']} | {phase['epochs']} epochs | lr {phase['lr']:g} | "
              f"trainable params {count_parameters(model, trainable_only=True):,}")
        bad_epochs = 0
        for e in range(phase["epochs"]):
            epoch += 1
            t0 = time.time()
            tr_loss, *_ = run_epoch(model, loaders["train"], criterion, device, opt, scaler, sched)
            va_loss, va_probs, va_y, _ = run_epoch(model, loaders["val"], criterion, device)
            m = compute_metrics(va_y, va_probs)
            score = m["f1_macro"] + 1e-3 * (m["auc_macro"] if m["auc_macro"] == m["auc_macro"] else 0)
            row = dict(epoch=epoch, phase=phase["name"], phase_start=(e == 0), train_loss=tr_loss, val_loss=va_loss,
                       val_acc=m["accuracy"], val_f1_macro=m["f1_macro"], val_auc_macro=m["auc_macro"],
                       seconds=round(time.time() - t0, 1))
            history.append(row)
            flag = ""
            if score > best["score"]:
                best = {"score": score, "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
                bad_epochs = 0
                flag = " *"
            elif e >= phase["epochs"] * 0.3:
                # Only count once LR is decaying: validation is noisy around the one-cycle peak.
                bad_epochs += 1
            print(f"ep {epoch:3d} [{phase['name']}] train {tr_loss:.4f} | val {va_loss:.4f} "
                  f"acc {m['accuracy']:.3f} F1 {m['f1_macro']:.3f} AUC {m['auc_macro']:.3f} ({row['seconds']}s){flag}")
            if args.patience and bad_epochs >= args.patience:
                print(f"early stopping ({args.patience} epochs without improvement)")
                break
        # Continue fine-tuning from the best weights so far, not the last epoch.
        if best["state"] is not None:
            model.load_state_dict(best["state"])
    return history, best


@torch.inference_mode()
def measure_latency(model, device, img_size: int, n: int = 20) -> float:
    """Mean single-image forward time in ms."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(3):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def save_predictions(path: Path, samples, idx, y, probs) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "patient", "true", "pred", "true_name", "pred_name", "confidence", "correct",
                    *[f"p_{c}" for c in CLASSES]])
        for i, t, p in zip(idx, y, probs):
            s = samples[int(i)]
            pred = int(p.argmax())
            w.writerow([s.path, s.group, int(t), pred, CLASSES[int(t)], CLASSES[pred], f"{p.max():.6f}",
                        int(pred == t), *[f"{v:.6f}" for v in p]])


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--layout", default="kermany", choices=["kermany", "imagefolder"])
    ap.add_argument("--model", default="resnet50", choices=SUPPORTED_MODELS)
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs-head", type=int, default=3)
    ap.add_argument("--epochs-finetune", type=int, default=12)
    ap.add_argument("--epochs-scratch", type=int, default=25)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-finetune", type=float, default=1e-4)
    ap.add_argument("--lr-scratch", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=5, help="early stopping patience per phase, counted after the first 30%% of the phase (0 = off)")
    ap.add_argument("--balanced-sampling", action="store_true",
                    help="oversample minority classes instead of class-weighted loss")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (train from scratch)")
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    device = pick_device(args.device)
    out = Path(args.out_dir) / args.model
    out.mkdir(parents=True, exist_ok=True)

    splits = build_splits(args.data_dir, args.layout, args.val_fraction, args.seed)
    for k, v in splits.items():
        print(f"{k:5s}: {len(v):5d} images  " + "  ".join(f"{c}={n}" for c, n in zip(CLASSES, class_counts(v))))
    leak = {s.group for s in splits["train"]} & {s.group for s in splits["val"]}
    assert not leak, f"patient leakage between train and val: {sorted(leak)[:5]}"

    loaders = make_loaders(splits, args.img_size, args.batch_size, args.num_workers, args.balanced_sampling, args.seed)

    pretrained = not args.no_pretrained and args.model != "simple_cnn"
    model = build_model(args.model, pretrained=pretrained).to(device)

    # Class imbalance: Kermany train is ~ 27% normal / 48% bacterial / 25% viral.
    if args.balanced_sampling:
        weight = None
    else:
        counts = class_counts(splits["train"]).astype(float)
        weight = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)

    print(f"model {args.model} | pretrained={pretrained} | params {count_parameters(model):,} | device {device}")
    t0 = time.time()
    history, best = fit(model, loaders, criterion, device, args, pretrained)
    train_minutes = (time.time() - t0) / 60
    model.load_state_dict(best["state"])

    # ---- evaluation ---------------------------------------------------------
    eval_crit = nn.CrossEntropyLoss()
    results = {}
    for split in ("val", "test"):
        loss, probs, y, idx = run_epoch(model, loaders[split], eval_crit, device)
        m = compute_metrics(y, probs)
        m["loss"] = loss
        results[split] = m
        save_predictions(out / f"{split}_predictions.csv", splits[split], idx, y, probs)
        if split == "test":
            plot_confusion_matrix(m["confusion_matrix"], CLASSES, out / "confusion_matrix.png", f"{args.model} - test")
            plot_roc_curves(y, probs, CLASSES, out / "roc_curves.png", f"{args.model} - test ROC")

    latency = measure_latency(model, device, args.img_size)
    summary = {
        "model": args.model, "pretrained": pretrained, "params": count_parameters(model),
        "best_epoch": best["epoch"], "epochs_run": len(history), "train_minutes": round(train_minutes, 2),
        "latency_ms": round(latency, 2), "device": str(device), "img_size": args.img_size,
        "val": results["val"], "test": results["test"],
    }

    torch.save({
        "arch": args.model, "state_dict": model.state_dict(), "classes": CLASSES, "img_size": args.img_size,
        "test_metrics": {k: results["test"][k] for k in ("accuracy", "f1_macro", "auc_macro")},
    }, out / "best.pt")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    plot_history(history, out / "history.png")
    report = format_report(results["test"])
    (out / "report.txt").write_text(report + "\n")
    print(f"\n=== {args.model} test results (best epoch {best['epoch']}) ===\n{report}\nsaved to {out}")
    return summary


if __name__ == "__main__":
    main()
