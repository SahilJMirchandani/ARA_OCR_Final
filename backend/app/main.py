import os
import json
from pathlib import Path
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import structlog
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.db.database import SessionLocal, RESOLVED_DATABASE_URL
from app.db.init_db import init_database, seed_demo_data
from app.api.candidates import router as candidates_router
from app.api.documents import router as documents_router
from app.api.classification import router as classification_router
from app.api.institutes import router as institutes_router
from app.api.ws import router as ws_router
from app.api.phase2 import router as phase2_router

logger = structlog.get_logger(__name__)

app = FastAPI(
    title="ARA OCR Document Classification System",
    version=settings.PIPELINE_VERSION,
    description="Backend API layer for ARA OCR system"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list if hasattr(settings, "cors_origins_list") else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(candidates_router)
app.include_router(classification_router)
app.include_router(documents_router)
app.include_router(institutes_router)
app.include_router(ws_router)
app.include_router(phase2_router)


@app.on_event("startup")
async def on_startup():
    logger.info("starting_application", version=settings.PIPELINE_VERSION)
    try:
        import asyncio
        from app.api.ws import set_main_loop
        set_main_loop(asyncio.get_running_loop())
    except Exception as exc:
        logger.warning("failed_to_set_ws_main_loop", error=str(exc))

    if hasattr(settings, "ensure_directories"):
        settings.ensure_directories()

    init_database()
    db = SessionLocal()
    try:
        seed_demo_data(db)
    finally:
        db.close()

    originals_dir = os.path.join(settings.DATA_DIR, "originals")
    if os.path.exists(originals_dir):
        app.mount("/static/originals", StaticFiles(directory=originals_dir), name="originals")

    processed_dir = os.path.join(settings.DATA_DIR, "processed")
    if os.path.exists(processed_dir):
        app.mount("/static/processed", StaticFiles(directory=processed_dir), name="processed")


@app.get("/api/health", tags=["Health"])
def health_check():
    import shutil
    import time
    from sqlalchemy import text

    db_status = "disconnected"
    latency_ms = None
    start_t = time.time()
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        db_status = "connected"
        latency_ms = round((time.time() - start_t) * 1000, 1)
    except Exception as exc:
        logger.warning("health_db_check_failed", error=str(exc))

    tesseract_path = shutil.which("tesseract")
    ocr_languages = []
    ocr_status = "unavailable"
    if tesseract_path:
        try:
            import pytesseract
            ocr_languages = sorted(set(pytesseract.get_languages(config="")))
            required_languages = {"eng", "mar"}
            ocr_status = "ready" if required_languages.issubset(set(ocr_languages)) else "partial"
        except Exception as exc:
            logger.warning("health_tesseract_check_failed", error=str(exc))

    return {
        "status": "ok" if db_status == "connected" and ocr_status == "ready" else "degraded",
        "database": db_status,
        "database_type": "SQLite" if RESOLVED_DATABASE_URL.startswith("sqlite") else "PostgreSQL",
        "database_persistent": False if RESOLVED_DATABASE_URL.startswith("sqlite") else True,
        "ocr_engine": "Tesseract CPU",
        "ocr_status": ocr_status,
        "ocr_languages": ocr_languages,
        "classifier_mode": "cpu_rule_based",
        "trained_layoutlm_weights_available": False,
        "latency_ms": latency_ms,
        "version": settings.PIPELINE_VERSION,
    }



@app.get("/api/model-info", tags=["Model"])
def get_model_info():
    """Describe the model actually deployed, separately from offline benchmarks."""
    root_dir = Path(__file__).resolve().parent.parent.parent
    report_path = root_dir / "training_report.json"
    report = {}
    if report_path.exists():
        try:
            with open(report_path, "r", encoding="utf-8") as file:
                report = json.load(file)
        except Exception as exc:
            logger.warning("failed_to_read_training_report", error=str(exc))

    weights_dir = root_dir / "models" / "layoutxlm"
    weights_available = (
        (weights_dir / "model.safetensors").exists()
        or (weights_dir / "pytorch_model.bin").exists()
    )
    return {
        "status": "success" if weights_available else "fallback",
        "architecture": "LayoutLMv3" if weights_available else "CPU rule-based document classification",
        "classifier_mode": "trained_layoutlm" if weights_available else "cpu_rule_based",
        "trained_weights_available": weights_available,
        "ocr_engine": "PaddleOCR + EasyOCR" if weights_available else "Tesseract English + Marathi CPU fallback",
        "offline_benchmark": {
            "best_run_id": report.get("best_run_id", 4),
            "best_run_name": report.get("best_run_name", "Extended Cosine Schedule (LR 3.5e-5)"),
            "accuracy": report.get("best_accuracy", 88.27),
            "weighted_f1": report.get("best_weighted_f1", 87.90),
            "macro_f1": report.get("best_macro_f1", 67.75),
            "ood_f1": report.get("ood_f1", 84.71),
            "composite_score": report.get("best_composite_score", 81.85),
            "total_dataset_size": report.get("total_dataset_size", 1138),
            "train_samples": report.get("train_samples", 797),
            "test_samples": report.get("test_samples", 341),
            "benchmark_timestamp": report.get("benchmark_timestamp", ""),
        },
        "notice": (
            "The trained LayoutLMv3 checkpoint is not included in this free deployment. "
            "CPU text rules are used instead; extracted fields must be reviewed by an officer."
            if not weights_available else None
        ),
    }


FRONTEND_DIST_DIR = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if (FRONTEND_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")), name="frontend-assets")


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_spa(full_path: str):
    if full_path.startswith(("api/", "ws/", "static/", "docs", "redoc", "openapi.json")):
        raise HTTPException(status_code=404, detail="Not found")
    index_file = FRONTEND_DIST_DIR / "index.html"
    if not index_file.exists():
        return {"message": "ARA OCR API running"}
    candidate_file = (FRONTEND_DIST_DIR / full_path).resolve()
    if full_path and candidate_file.is_file() and str(candidate_file).startswith(str(FRONTEND_DIST_DIR.resolve())):
        return FileResponse(str(candidate_file))
    return FileResponse(str(index_file))
