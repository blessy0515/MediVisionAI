"""MediVision AI inference API.

Run:
    MEDIVISION_CHECKPOINT=runs/resnet50/best.pt uvicorn api.main:app --reload --port 8000

Endpoints:
    GET  /health          liveness + whether a model is loaded
    GET  /model           architecture, classes, test metrics of the loaded model
    POST /predict         one image  -> diagnosis, confidence, probabilities, Grad-CAM overlay
    POST /predict/batch   up to 16 images
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from medivision import __version__
from medivision.predictor import Predictor

log = logging.getLogger("medivision.api")
logging.basicConfig(level=logging.INFO)

MAX_BYTES = int(os.getenv("MEDIVISION_MAX_UPLOAD_MB", "15")) * 1024 * 1024
MAX_BATCH = 16
DISCLAIMER = ("Research prototype. Not a medical device and not validated for clinical use; "
              "results must be reviewed by a qualified clinician.")

state: dict = {"predictor": None, "error": None}
# Grad-CAM stores activations on the predictor, so one inference at a time per process.
_infer_lock = threading.Lock()


def _default_checkpoint() -> Path | None:
    env = os.getenv("MEDIVISION_CHECKPOINT")
    if env:
        return Path(env)
    for cand in ("models/best.pt", "runs/resnet50/best.pt", "runs/densenet121/best.pt",
                 "runs/efficientnet_b0/best.pt", "runs/simple_cnn/best.pt"):
        if Path(cand).exists():
            return Path(cand)
    return None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    torch.set_num_threads(int(os.getenv("MEDIVISION_THREADS", str(max(1, (os.cpu_count() or 2) // 2)))))
    ckpt = _default_checkpoint()
    device = os.getenv("MEDIVISION_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if ckpt is None or not ckpt.exists():
        state["error"] = f"No checkpoint found (MEDIVISION_CHECKPOINT={os.getenv('MEDIVISION_CHECKPOINT')!r}). Train a model first."
        log.warning(state["error"])
    else:
        try:
            state["predictor"] = Predictor(ckpt, device=device)
            log.info("Loaded %s from %s on %s", state["predictor"].arch, ckpt, device)
        except Exception as e:  # noqa: BLE001
            state["error"] = f"Failed to load {ckpt}: {e}"
            log.exception(state["error"])
    yield
    state["predictor"] = None


app = FastAPI(title="MediVision AI", version=__version__, description=__doc__, lifespan=lifespan)

origins = os.getenv("MEDIVISION_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in origins if o.strip()],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class Prediction(BaseModel):
    filename: str | None = None
    diagnosis: str = Field(examples=["Bacterial Pneumonia"])
    class_index: int
    confidence: float = Field(description="Probability of the predicted class, in percent", examples=[93.4])
    probabilities: dict[str, float]
    model: str
    gradcam: str | None = Field(None, description="PNG data URL of the Grad-CAM overlay")
    gradcam_class: str | None = None
    lung_focus: float | None = Field(None, description="Share of Grad-CAM attention in the central image region")
    inference_ms: float
    disclaimer: str = DISCLAIMER


class Health(BaseModel):
    status: str
    model_loaded: bool
    detail: str | None = None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _predictor() -> Predictor:
    p = state["predictor"]
    if p is None:
        raise HTTPException(503, detail=state["error"] or "Model not loaded")
    return p


async def _read_image(file: UploadFile) -> Image.Image:
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, detail=f"{file.filename}: file larger than {MAX_BYTES // (1024 * 1024)} MB")
    if not data:
        raise HTTPException(400, detail=f"{file.filename}: empty file")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, detail=f"{file.filename}: not a readable image (use JPEG or PNG)") from None
    return img


def _run(p: Predictor, img: Image.Image, filename: str | None, gradcam: bool, explain: str | None) -> Prediction:
    explain_idx = None
    if explain is not None:
        if explain not in p.classes:
            raise HTTPException(422, detail=f"explain must be one of {p.classes}")
        explain_idx = p.classes.index(explain)
    t0 = time.perf_counter()
    with _infer_lock:
        out = p.predict(img, gradcam=gradcam, explain_class=explain_idx)
    return Prediction(filename=filename, inference_ms=round((time.perf_counter() - t0) * 1000, 1), **out)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/health", response_model=Health)
def health():
    loaded = state["predictor"] is not None
    return Health(status="ok" if loaded else "degraded", model_loaded=loaded, detail=state["error"])


@app.get("/model")
def model_info():
    p = _predictor()
    return {"arch": p.arch, "classes": p.classes, "img_size": p.img_size, "device": str(p.device),
            "test_metrics": p.test_metrics, "disclaimer": DISCLAIMER}


@app.post("/predict", response_model=Prediction)
async def predict(
    file: UploadFile = File(..., description="Chest X-ray image (JPEG/PNG)"),
    gradcam: bool = Query(True, description="Return a Grad-CAM overlay"),
    explain: str | None = Query(None, description="Class to explain (default: predicted class)"),
):
    p = _predictor()
    img = await _read_image(file)
    return await run_in_threadpool(_run, p, img, file.filename, gradcam, explain)


@app.post("/predict/batch", response_model=list[Prediction])
async def predict_batch(files: list[UploadFile] = File(...), gradcam: bool = Query(False)):
    p = _predictor()
    if len(files) > MAX_BATCH:
        raise HTTPException(413, detail=f"At most {MAX_BATCH} images per request")
    images = [(await _read_image(f), f.filename) for f in files]
    return [await run_in_threadpool(_run, p, img, name, gradcam, None) for img, name in images]
