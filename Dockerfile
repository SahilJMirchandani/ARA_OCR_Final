FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_THREAD_LIMIT=1

WORKDIR /opt/render/project/src

# Tesseract with English and Marathi trained data, plus OpenCV runtime libraries.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-mar \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements-render.txt ./backend/requirements-render.txt
RUN python -m pip install --no-cache-dir -r backend/requirements-render.txt

COPY backend ./backend
COPY data ./data
COPY models ./models
COPY training_report.json ./training_report.json
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

WORKDIR /opt/render/project/src/backend
EXPOSE 10000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
