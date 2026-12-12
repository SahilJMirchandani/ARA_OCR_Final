# Fetch only the Phase 2 application source from the already-versioned project archive.
# The archive is publicly available in the legacy phase2 branch; only source paths are extracted.
FROM python:3.11-slim AS source
WORKDIR /src
COPY . /src
RUN python - <<'PY'
import io
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

url = "https://raw.githubusercontent.com/SahilJMirchandani/ARA_OCR_Final/phase2-render-deploy/ARA_OCR_Phase2_Final.zip"
request = urllib.request.Request(url, headers={"User-Agent": "ARA-OCR-Render-Build"})
with urllib.request.urlopen(request, timeout=180) as response:
    archive_bytes = response.read()

with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
    root = "ARA_OCR_Final/"
    for item in archive.infolist():
        if item.is_dir() or not item.filename.startswith(root):
            continue
        relative = item.filename[len(root):]
        path = PurePosixPath(relative)
        allowed = (
            (len(path.parts) >= 3 and path.parts[0] == "backend" and path.parts[1] == "app" and path.suffix == ".py")
            or (len(path.parts) >= 3 and path.parts[0] == "frontend" and path.parts[1] == "src")
            or relative == "backend/requirements-render.txt"
        )
        if not allowed:
            continue
        target = Path("/src").joinpath(*path.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(item))
PY

FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY --from=source /src/frontend/package*.json ./
RUN npm ci
COPY --from=source /src/frontend/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 libgomp1 tesseract-ocr tesseract-ocr-eng tesseract-ocr-mar \
    && rm -rf /var/lib/apt/lists/*
COPY --from=source /src/backend ./backend
COPY --from=source /src/data ./data
COPY --from=source /src/models ./models
COPY --from=source /src/training_report.json ./training_report.json
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist
RUN python -m compileall -q /app/backend/app
WORKDIR /app/backend
ENV USE_GPU=false
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
