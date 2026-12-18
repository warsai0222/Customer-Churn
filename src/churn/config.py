"""Settings, read from environment variables (a local .env file in development)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    root: Path
    raw_dir: Path
    reference_dir: Path
    as_of: pd.Timestamp
    horizon_days: int
    db_url: str
    mlflow_uri: str
    mlflow_experiment: str
    model_name: str


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def hosted() -> bool:
    """True when the database is a remote one given as DATABASE_URL (Neon, etc.) rather than the local Docker container."""
    return bool(os.environ.get("DATABASE_URL"))


def _db_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if url:                                                    # hosted: e.g. postgresql://user:pw@host/db?sslmode=require
        if "+psycopg" not in url:
            url = url.replace("postgres://", "postgresql://", 1).replace("postgresql://", "postgresql+psycopg://", 1)
        return url
    user, pw = _env("POSTGRES_USER", "churn"), _env("POSTGRES_PASSWORD", "churn_dev_password")
    host, port, db = _env("POSTGRES_HOST", "localhost"), _env("POSTGRES_PORT", "5433"), _env("POSTGRES_DB", "churn_dw")
    return f"postgresql+psycopg://{user}:{pw}@{host}:{port}/{db}"


@lru_cache(maxsize=1)
def settings() -> Settings:
    raw = Path(_env("RAW_DIR", "data/raw"))
    return Settings(
        root=ROOT,
        raw_dir=raw if raw.is_absolute() else ROOT / raw,
        reference_dir=ROOT / "data" / "reference",
        as_of=pd.Timestamp(_env("AS_OF_DATE", "2025-12-31")),
        horizon_days=90,
        db_url=_db_url(),
        mlflow_uri=_env("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
        mlflow_experiment=_env("MLFLOW_EXPERIMENT", "churn-risk"),
        model_name=_env("MLFLOW_MODEL_NAME", "churn-risk-xgb"),
    )
