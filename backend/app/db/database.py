"""
ARA OCR — Database Engine and Session Management

Supports PostgreSQL and an automatic SQLite fallback when the configured
PostgreSQL URL points to an unavailable local development server. The SQLite
database is stored under DATA_DIR; on Render Free this storage is ephemeral.
"""

import importlib.util
import structlog
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings

logger = structlog.get_logger(__name__)


def _normalize_pg_driver(url: str) -> str:
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    if url.startswith("postgresql://"):
        has_psycopg3 = importlib.util.find_spec("psycopg") is not None
        has_psycopg2 = importlib.util.find_spec("psycopg2") is not None
        if not has_psycopg3 and has_psycopg2:
            url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


def _resolve_database_url() -> str:
    url = _normalize_pg_driver(settings.DATABASE_URL)

    # Local PostgreSQL is not present on Render. Fall back only for this
    # explicit localhost development URL; keep all real PostgreSQL URLs intact.
    if url.startswith("postgresql") and (
        "@localhost:" in url or "@127.0.0.1:" in url
    ):
        try:
            probe_engine = create_engine(url, connect_args={"connect_timeout": 1})
            with probe_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            probe_engine.dispose()
            return url
        except Exception as exc:
            settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
            sqlite_path = (settings.DATA_DIR / "ara_ocr.db").resolve()
            logger.warning(
                "postgres_unavailable_using_sqlite_fallback",
                reason=str(exc),
                sqlite_path=str(sqlite_path),
            )
            return f"sqlite:///{sqlite_path.as_posix()}"

    return url


RESOLVED_DATABASE_URL = _resolve_database_url()

if RESOLVED_DATABASE_URL.startswith("sqlite"):
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        RESOLVED_DATABASE_URL,
        echo=False,
        connect_args={"check_same_thread": False},
    )
else:
    engine = create_engine(
        RESOLVED_DATABASE_URL,
        echo=False,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""
    pass


def get_db() -> Session:
    """Provide a database session and always close it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
