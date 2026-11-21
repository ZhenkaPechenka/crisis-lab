"""DuckDB over parquet. SQL lives in sql/*.sql; {{name}} placeholders are filled from Python.

Placeholders are only ever file paths from config, never user input.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .config import ROOT, load_settings

SQL_DIR = ROOT / "sql"


def render(sql_file: str, **params: str | Path) -> str:
    text = (SQL_DIR / sql_file).read_text(encoding="utf-8")
    for k, v in params.items():
        text = text.replace("{{" + k + "}}", str(v).replace("\\", "/").replace("'", "''"))
    if "{{" in text:
        raise ValueError(f"unfilled placeholder in {sql_file}")
    return text


def connect(prices_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with base views (prices, returns) registered."""
    con = duckdb.connect()
    path = prices_path or load_settings().prices_path
    con.execute(render("00_base_views.sql", prices_path=path))
    return con


def query(con: duckdb.DuckDBPyConnection, sql_file: str, **params) -> pd.DataFrame:
    return con.execute(render(sql_file, **params)).df()
