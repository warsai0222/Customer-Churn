"""Small PostgreSQL helpers shared by the pipeline and the app."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from .config import settings


@lru_cache(maxsize=1)
def engine() -> Engine:
    return create_engine(settings().db_url, pool_pre_ping=True)


def read_df(sql: str, **params) -> pd.DataFrame:
    with engine().connect() as con:
        return pd.read_sql_query(text(sql), con, params=params or None)


def execute(sql: str, **params) -> None:
    with engine().begin() as con:
        con.execute(text(sql), params)


def write_df(df: pd.DataFrame, schema: str, table: str, if_exists: str = "replace") -> int:
    """Write a frame to schema.table. 'replace' makes the step idempotent; 'append' is used by bronze."""
    chunk = max(100, 30000 // max(1, len(df.columns)))     # stay under PostgreSQL's parameter limit
    with engine().begin() as con:
        df.to_sql(table, con, schema=schema, if_exists=if_exists, index=False, chunksize=chunk, method="multi")
    return len(df)


def init_schemas() -> None:
    """Create the three medallion schemas. The local Docker container does this on first start; a hosted database needs it once."""
    for name in ("bronze", "silver", "gold"):
        execute(f"create schema if not exists {name}")


def table_exists(schema: str, table: str) -> bool:
    sql = "select 1 from information_schema.tables where table_schema = :s and table_name = :t"
    return not read_df(sql, s=schema, t=table).empty
