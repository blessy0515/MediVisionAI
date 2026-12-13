# CPU inference image for the MediVision API.
#   docker build -t medivision-api backend/
#   docker run -p 8000:8000 -v $(pwd)/backend/runs/resnet50/best.pt:/app/models/best.pt medivision-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# CPU-only torch wheels keep the image ~1 GB instead of ~6 GB.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY medivision ./medivision
COPY api ./api
RUN mkdir -p models && useradd --create-home appuser
USER appuser

ENV MEDIVISION_CHECKPOINT=/app/models/best.pt \
    MEDIVISION_CORS_ORIGINS=http://localhost:5173
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
