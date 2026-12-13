import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from medivision.config import CLASSES
from medivision.data import build_splits, kermany_label, patient_id
from medivision.gradcam import GradCAM, lung_focus_score
from medivision.metrics import compute_metrics
from medivision.models import build_model, count_parameters, freeze_backbone, head_parameters, unfreeze_all


# ----------------------------------------------------------------------------- data
@pytest.mark.parametrize("name,parent,label,pid", [
    ("person1_bacteria_1.jpeg", "PNEUMONIA", 1, "person1"),
    ("person1_virus_6.jpeg", "PNEUMONIA", 2, "person1"),
    ("IM-0115-0001.jpeg", "NORMAL", 0, "IM-0115"),
    ("NORMAL2-IM-1427-0001.jpeg", "NORMAL", 0, "NORMAL2-IM-1427"),
])
def test_kermany_parsing(name, parent, label, pid):
    p = Path("/x/train") / parent / name
    assert kermany_label(p) == label
    assert patient_id(p) == pid


def test_splits_have_no_patient_leakage(synth_data):
    s = build_splits(synth_data)
    assert all(len(v) for v in s.values())
    assert not ({x.group for x in s["train"]} & {x.group for x in s["val"]})
    assert {x.label for x in s["train"]} == {0, 1, 2}


def test_imagefolder_layout(tmp_path):
    from PIL import Image
    for split in ("train", "test"):
        for c in ("normal", "bacterial_pneumonia", "Viral Pneumonia"):
            d = tmp_path / split / c
            d.mkdir(parents=True)
            for i in range(6):
                Image.new("L", (32, 32), i * 20).save(d / f"img{c[:3]}{i}.png")
    s = build_splits(tmp_path, layout="imagefolder", val_fraction=0.34)
    assert sorted({x.label for x in s["test"]}) == [0, 1, 2]


# ----------------------------------------------------------------------------- models
@pytest.mark.parametrize("arch", ["simple_cnn", "resnet50", "efficientnet_b0", "densenet121"])
def test_models_and_gradcam(arch):
    m = build_model(arch, pretrained=False)
    assert m(torch.randn(2, 3, 64, 64)).shape == (2, len(CLASSES))
    if arch != "simple_cnn":
        freeze_backbone(m)
        assert count_parameters(m, trainable_only=True) == sum(p.numel() for p in head_parameters(m))
        unfreeze_all(m)
        assert count_parameters(m, trainable_only=True) == count_parameters(m)
    with GradCAM(m) as cam:
        heat, probs = cam(torch.randn(2, 3, 64, 64), 1)
    assert heat.shape == (2, 64, 64)
    assert np.all((heat >= 0) & (heat <= 1))
    assert np.allclose(probs.sum(1), 1, atol=1e-5)


def test_lung_focus_score():
    h = np.zeros((100, 100))
    h[40:60, 40:60] = 1
    assert lung_focus_score(h) == pytest.approx(1.0)
    h = np.zeros((100, 100))
    h[:5] = 1
    assert lung_focus_score(h) == pytest.approx(0.0)


# ----------------------------------------------------------------------------- metrics
def test_metrics_perfect_and_imperfect():
    y = np.array([0, 0, 1, 1, 2, 2])
    m = compute_metrics(y, np.eye(3)[y])
    assert m["accuracy"] == 1 and m["f1_macro"] == 1 and m["auc_macro"] == 1
    assert m["pneumonia_vs_normal"]["sensitivity"] == 1

    probs = np.array([[.9, .05, .05], [.2, .7, .1], [.1, .8, .1], [.1, .3, .6], [.1, .2, .7], [.6, .2, .2]])
    m = compute_metrics(y, probs)
    b = m["pneumonia_vs_normal"]
    assert (b["tp"], b["tn"], b["fp"], b["fn"]) == (3, 1, 1, 1)
    assert m["confusion_matrix"][0] == [1, 1, 0]
    assert 0 < m["f1_macro"] < 1


def test_metrics_missing_class_does_not_crash():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, np.array([[.8, .1, .1], [.6, .3, .1], [.2, .7, .1], [.3, .6, .1]]))
    assert math.isnan(m["per_class"]["Viral Pneumonia"]["auc"])
    assert not math.isnan(m["auc_macro"])


def test_mcnemar():
    from medivision.compare import mcnemar
    a = np.array([True] * 30 + [False] * 5)
    b = np.array([False] * 20 + [True] * 15)
    r = mcnemar(a, b)
    assert r["a_right_b_wrong"] == 20 and r["a_wrong_b_right"] == 5
    assert r["p_value"] < 0.05


# ----------------------------------------------------------------------------- pipeline
def test_training_outputs(trained_run):
    run = trained_run / "simple_cnn"
    for f in ("best.pt", "metrics.json", "history.json", "test_predictions.csv", "confusion_matrix.png",
              "roc_curves.png", "history.png", "report.txt"):
        assert (run / f).exists(), f
    s = json.loads((run / "metrics.json").read_text())
    for k in ("precision_macro", "recall_macro", "f1_macro", "auc_macro"):
        assert 0 <= s["test"][k] <= 1


def test_two_phase_transfer_learning(synth_data, tmp_path, monkeypatch):
    """Head-only phase then full fine-tune (random weights: no download in tests)."""
    import medivision.train as T
    real = T.build_model
    monkeypatch.setattr(T, "build_model", lambda name, pretrained=True: real(name, pretrained=False))
    s = T.main(["--data-dir", str(synth_data), "--model", "resnet18", "--img-size", "64", "--epochs-head", "1",
                "--epochs-finetune", "1", "--batch-size", "16", "--num-workers", "0", "--out-dir", str(tmp_path)])
    hist = json.loads((tmp_path / "resnet18" / "history.json").read_text())
    assert [h["phase"] for h in hist] == ["head", "finetune"]
    assert s["pretrained"] is True


def test_compare_and_error_analysis(trained_run, tmp_path):
    from medivision.compare import build_comparison
    from medivision.error_analysis import analyse
    rows = build_comparison(trained_run, ["simple_cnn", "resnet50"])  # resnet50 missing -> skipped
    assert [r["model"] for r in rows] == ["simple_cnn"]
    assert (trained_run / "comparison" / "comparison.md").exists()
    out = analyse(trained_run / "simple_cnn", cam_sample=5, per_pair=2)
    assert (out / "error_analysis.md").exists()
    assert (out / "misclassified.csv").exists()


def test_predictor(trained_run, synth_data):
    from PIL import Image

    from medivision.predictor import Predictor
    p = Predictor(trained_run / "simple_cnn" / "best.pt")
    img = Image.open(next((synth_data / "test" / "NORMAL").iterdir()))
    r = p.predict(img)
    assert r["diagnosis"] in CLASSES
    assert r["gradcam"].startswith("data:image/png;base64,")
    assert sum(r["probabilities"].values()) == pytest.approx(1, abs=1e-3)
