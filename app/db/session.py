"""
SmartCrop AI - SQLite Database Configuration & Session Management
"""

import os
import tempfile
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker


def _resolve_database_url() -> str:
    """Resolve database URL with a writable /tmp SQLite fallback on serverless hosts."""
    explicit_url = os.getenv("DATABASE_URL")
    is_serverless = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))
    if explicit_url:
        if is_serverless and explicit_url.startswith("sqlite:///./"):
            tmp_db = (Path(tempfile.gettempdir()) / "smartcrop.db").as_posix()
            return f"sqlite:///{tmp_db}"
        return explicit_url
    if is_serverless:
        tmp_db = (Path(tempfile.gettempdir()) / "smartcrop.db").as_posix()
        return f"sqlite:///{tmp_db}"
    Path("data").mkdir(parents=True, exist_ok=True)
    return "sqlite:///./data/smartcrop.db"


DATABASE_URL = _resolve_database_url()

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
