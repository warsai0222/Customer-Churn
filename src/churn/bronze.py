"""Bronze layer: the raw files exactly as received, plus load metadata. Append-only; never edited.

Every column is stored as text, so nothing is lost or guessed at this stage. Each load gets a batch id, and a file whose
contents have already been loaded (same SHA-256) is skipped, so running the step twice does not duplicate rows.
"""
from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import pandas as pd

from . import db
from .config import settings

SOURCES = {"subscriptions": "subscriptions.csv", "usage": "usage.csv"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _ensure_log() -> None:
    db.execute(
        """create table if not exists bronze.ingestion_log (
             batch_id text primary key, source text not null, source_file text not null, sha256 text not null,
             row_count integer not null, ingested_at timestamptz not null default now())"""
    )
    # "latest" means the batch most recently made current: re-loading an old file switches back to it without copying any rows
    db.execute("alter table bronze.ingestion_log add column if not exists last_loaded_at timestamptz")


def ingest(raw_dir: Path | None = None) -> dict[str, dict]:
    """Load each source file into bronze.<source>_raw. Returns what happened per source."""
    raw_dir = Path(raw_dir) if raw_dir else settings().raw_dir
    _ensure_log()
    result: dict[str, dict] = {}
    for source, fname in SOURCES.items():
        path = raw_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Put the raw file there (see README).")
        sha = _sha256(path)
        seen = db.read_df("select batch_id from bronze.ingestion_log where source = :s and sha256 = :h", s=source, h=sha)
        if not seen.empty:
            db.execute("update bronze.ingestion_log set last_loaded_at = now() where batch_id = :b", b=seen.batch_id.iloc[0])
            result[source] = {"status": "unchanged", "batch_id": seen.batch_id.iloc[0]}
            continue
        df = pd.read_csv(path, dtype=str)                       # everything as text: raw as received
        batch_id = uuid.uuid4().hex[:12]
        df["_batch_id"], df["_source_file"], df["_ingested_at"] = batch_id, fname, pd.Timestamp.now(tz="UTC")
        df["_row_id"] = range(len(df))                          # position in the file, so reads keep the original order
        db.write_df(df, "bronze", f"{source}_raw", if_exists="append")
        db.execute(
            "insert into bronze.ingestion_log (batch_id, source, source_file, sha256, row_count, last_loaded_at) values (:b, :s, :f, :h, :n, now())",
            b=batch_id, s=source, f=fname, h=sha, n=len(df),
        )
        result[source] = {"status": "loaded", "batch_id": batch_id, "rows": len(df)}
    return result


def latest_batch(source: str) -> pd.DataFrame:
    """The most recent load of a source (a full extract), without the load-metadata columns."""
    _ensure_log()
    b = db.read_df("select batch_id from bronze.ingestion_log where source = :s order by coalesce(last_loaded_at, ingested_at) desc limit 1", s=source)
    if b.empty:
        raise RuntimeError(f"bronze.{source}_raw is empty: run the bronze step first")
    df = db.read_df(f"select * from bronze.{source}_raw where _batch_id = :b order by _row_id", b=b.batch_id.iloc[0])
    return df.drop(columns=[c for c in df.columns if c.startswith("_")])
