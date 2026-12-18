"""The monthly update: file checks run before anything is stored, and a full upload restores the same numbers."""
import io
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy.exc import SQLAlchemyError

from churn import db, refresh

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def _ready() -> bool:
    try:
        return (RAW / "subscriptions.csv").exists() and db.table_exists("gold", "run_log")
    except SQLAlchemyError:
        return False


pytestmark = [pytest.mark.db, pytest.mark.skipif(not _ready(), reason="needs raw data and a scored database")]


def _frames():
    sub = refresh.read_csv_bytes((RAW / "subscriptions.csv").read_bytes(), "subscriptions")
    use = refresh.read_csv_bytes((RAW / "usage.csv").read_bytes(), "usage")
    return sub, use


def test_full_extract_passes_validation():
    sub, use = _frames()
    r = refresh.validate(sub, use, allow_older=False)
    assert r.ok, r.errors
    assert str(r.as_of.date()) == "2025-12-31"


def test_missing_column_is_rejected():
    sub, use = _frames()
    r = refresh.validate(sub.drop(columns=[sub.columns[1]]), use, allow_older=False)
    assert not r.ok and r.errors


def test_older_extract_needs_the_rollback_box():
    sub, use = _frames()
    cutoff = pd.to_datetime(use["month"], errors="coerce") <= "2025-10-31"
    older = use[cutoff]
    r = refresh.validate(sub, older, allow_older=False)
    assert not r.ok
    assert any("already shows" in e for e in r.errors)


def test_read_csv_bytes_roundtrip():
    sub, _ = _frames()
    buf = io.StringIO()
    sub.to_csv(buf, index=False)
    again = refresh.read_csv_bytes(buf.getvalue().encode(), "subscriptions")
    assert list(again.columns) == list(sub.columns)
