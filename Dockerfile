# Build from the exact Phase 2 archive committed on this clean branch.
# Extract only application source files; never copy evaluation PDFs or internal notes.
FROM python:3.11-slim AS source
WORKDIR /src
COPY . /src
RUN python - <<'PY'
import zipfile
from pathlib import Path, PurePosixPath

archive_path = Path("/src/ARA_OCR_Phase2_Final.zip")
if not archive_path.is_file():
    raise SystemExit("ARA_OCR_Phase2_Final.zip is missing from the build context")

with zipfile.ZipFile(archive_path) as archive:
    root = "ARA_OCR_Final/"
    extracted = 0
    for item in archive.infolist():
        if item.is_dir() or not item.filename.startswith(root):
            continue

        relative = item.filename[len(root):]
        path = PurePosixPath(relative)
        if not path.parts or ".." in path.parts or path.is_absolute():
            continue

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
        extracted += 1

    if extracted == 0:
        raise SystemExit("No Phase 2 application files were extracted from the archive")
    print(f"Extracted {extracted} Phase 2 source files from the committed archive")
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
RUN python -m pip install --no-cache-dir -r ./backend/requirements-render.txt
COPY --from=source /src/data ./data
COPY --from=source /src/models ./models
COPY --from=source /src/training_report.json ./training_report.json
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist
RUN python -m compileall -q /app/backend/app
WORKDIR /app/backend
ENV USE_GPU=false
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
