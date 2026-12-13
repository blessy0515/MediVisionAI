# MediVision AI

Chest X-ray pneumonia detection with deep learning and explainable AI.
A React frontend talks to a FastAPI service running a PyTorch CNN that classifies X-rays as
**Normal**, **Bacterial Pneumonia** or **Viral Pneumonia**. Each prediction comes with a Grad-CAM heatmap
showing which parts of the image drove the decision.

> ⚠️ Research and education project. Not a medical device, not clinically validated.

```
MediVisionAI/
├── src/                      React + Vite frontend
│   └── services/api.js       calls the FastAPI backend
└── backend/
    ├── medivision/           ML package
    │   ├── data.py           Kermany dataset loader, patient-grouped split, augmentation
    │   ├── models.py         custom CNN, ResNet-50, EfficientNet-B0, DenseNet-121
    │   ├── train.py          transfer learning + fine-tuning, early stopping, evaluation
    │   ├── metrics.py        precision / recall / F1 / ROC-AUC / calibration + plots
    │   ├── compare.py        multi-model comparison, bootstrap CIs, McNemar tests
    │   ├── gradcam.py        Grad-CAM for every architecture
    │   ├── error_analysis.py misclassification report with Grad-CAM galleries
    │   ├── explain.py        Grad-CAM CLI for any image(s)
    │   └── predictor.py      inference wrapper used by the API
    ├── api/main.py           FastAPI service
    ├── notebooks/train_on_colab.ipynb   full pipeline on a free GPU
    ├── scripts/make_synthetic_data.py   fake dataset for tests
    ├── tests/                pytest suite (24 tests)
    └── Dockerfile
```

## What is implemented

| Feature | Where | Notes |
|---|---|---|
| CNN trained from scratch in PyTorch | `models.SimpleCNN` | 5 VGG-style conv blocks, BatchNorm, GAP, dropout (3.4M params). The baseline. |
| ResNet vs EfficientNet vs DenseNet | `compare.py` | Same splits, augmentation, loss and schedule for every model, so the comparison is fair. |
| Transfer learning + fine-tuning | `train.py` | Phase 1: ImageNet backbone frozen (BatchNorm stats too), only the new head trains. Phase 2: everything unfrozen, small LR, head LR 10x backbone LR. One-cycle LR per phase, early stopping on val macro-F1. |
| Grad-CAM | `gradcam.py` | Hooks the last conv stage of each architecture automatically. Also a `lung_focus` score that flags heatmaps sitting on image borders (a common shortcut in X-ray models). |
| Precision, recall, F1, AUC | `metrics.py` | Per class and macro/weighted, one-vs-rest ROC-AUC, plus a clinical pneumonia-vs-normal view (sensitivity / specificity) and calibration error (ECE). |
| Error analysis | `error_analysis.py` | Confusion pairs, overconfident vs borderline errors, calibration, whether errors correlate with exposure/contrast/resolution, per-patient clustering, Grad-CAM galleries of each mistake (predicted vs true class), concrete next steps. |
| FastAPI deployment | `api/main.py` | `/predict`, `/predict/batch`, `/model`, `/health`, upload validation, CORS, Docker. The React app now uses it instead of the old random `setTimeout`. |

### Design decisions worth knowing

- **Patient-level split.** Kermany's official val set has 16 images, so train+val are re-split 85/15 with
  `StratifiedGroupKFold` grouped by patient ID (parsed from file names). Images of one patient never appear
  in both train and val; leakage like that inflates scores a lot on this dataset. The official test set is untouched.
- **Class imbalance** (~27% normal / 48% bacterial / 25% viral) is handled with a class-weighted loss
  (`--balanced-sampling` switches to oversampling instead), plus light label smoothing.
- **No horizontal flips** in augmentation: chest anatomy isn't left-right symmetric.
- **Statistical comparison.** Differences of 1-2 F1 points on a 624-image test set are often noise, so `compare.py`
  reports 95% bootstrap confidence intervals and McNemar's test against the best model.

## Quick start

### 1. Get the data
Download [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
and unzip into `backend/data/` so you have `backend/data/chest_xray/{train,val,test}`.

### 2. Train and compare (GPU recommended)
Easiest: open `backend/notebooks/train_on_colab.ipynb` in Google Colab with a T4 GPU. Or locally:

```bash
cd backend
pip install -r requirements.txt

# all four models + comparison table/plots in runs/comparison/
python -m medivision.compare --data-dir data/chest_xray \
    --models simple_cnn resnet50 efficientnet_b0 densenet121

# or a single model
python -m medivision.train --data-dir data/chest_xray --model densenet121 --epochs-finetune 15
```

Each run writes `runs/<model>/`: `best.pt`, `metrics.json`, `report.txt`, `confusion_matrix.png`, `roc_curves.png`,
`history.png`, and per-image `test_predictions.csv`.

### 3. Error analysis and Grad-CAM
```bash
python -m medivision.error_analysis --run-dir runs/resnet50          # -> runs/resnet50/error_analysis/
python -m medivision.explain --checkpoint runs/resnet50/best.pt some_xray.jpeg
python -m medivision.explain --compare runs/*/best.pt --images some_xray.jpeg   # all models side by side
```

### 4. Run the API
```bash
cd backend
cp runs/<best-model>/best.pt models/best.pt          # or set MEDIVISION_CHECKPOINT
uvicorn api.main:app --reload --port 8000             # docs at http://localhost:8000/docs

curl -F "file=@xray.jpeg" http://localhost:8000/predict
```

Docker:
```bash
docker build -t medivision-api backend
docker run -p 8000:8000 -v "$(pwd)/backend/models/best.pt:/app/models/best.pt" medivision-api
```

| Env var | Default | |
|---|---|---|
| `MEDIVISION_CHECKPOINT` | `models/best.pt`, else first `runs/*/best.pt` | model to serve |
| `MEDIVISION_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | comma-separated |
| `MEDIVISION_DEVICE` | `cuda` if available else `cpu` | |
| `MEDIVISION_MAX_UPLOAD_MB` | `15` | |

`POST /predict` response:
```json
{
  "diagnosis": "Bacterial Pneumonia",
  "confidence": 93.4,
  "probabilities": {"Normal": 0.021, "Bacterial Pneumonia": 0.934, "Viral Pneumonia": 0.045},
  "gradcam": "data:image/png;base64,...",
  "lung_focus": 0.82,
  "model": "resnet50",
  "inference_ms": 61.2
}
```

### 5. Run the frontend
```bash
npm install
cp .env.example .env.local   # only if the API is not on localhost:8000
npm run dev                  # http://localhost:5173 → Analyze Images
```

## Results

Fill this in after training (`runs/comparison/comparison.md` is generated in this format):

| Model | Params (M) | Acc | Precision | Recall | F1 (95% CI) | AUC (95% CI) | Sens. | Spec. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN (scratch) | 3.4 | | | | | | | |
| ResNet-50 | 23.5 | | | | | | | |
| EfficientNet-B0 | 4.0 | | | | | | | |
| DenseNet-121 | 7.0 | | | | | | | |

## Tests
```bash
cd backend && pytest -q
```
Tests run on a generated synthetic dataset (no download needed) and cover parsing, leakage-free splits,
all four models + Grad-CAM, metrics, two-phase transfer learning, comparison, error analysis and every API route.

## Known limitations
- Kermany's test set comes from the same hospital as training data; expect lower performance on other hospitals' X-rays.
- Bacterial vs viral is hard to tell from an X-ray alone; most errors are expected there. The pneumonia-vs-normal
  numbers are the more meaningful ones.
- Kermany labels contain some noise; high-confidence errors in the error-analysis report are worth checking for label mistakes.
