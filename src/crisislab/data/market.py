"""Daily prices from yfinance, cached per ticker in data/raw/yfinance/*.parquet."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ..config import load_settings
from ..net import yf_session

COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def cache_file(ticker: str) -> Path:
    safe = ticker.replace("^", "IDX_").replace("=", "_").replace("/", "_")
    return load_settings().path("raw_dir") / "yfinance" / f"{safe}.parquet"


def fetch_ticker(ticker: str, start: str, refresh: bool = False) -> pd.DataFrame:
    """Daily OHLCV for one ticker; uses the disk cache unless it is stale or refresh=True."""
    f = cache_file(ticker)
    if f.exists() and not refresh:
        cached = pd.read_parquet(f)
        if not cached.empty and cached.index.max().date() >= date.today() - timedelta(days=3):
            return cached
    import yfinance as yf

    df = yf.download(ticker, start=start, progress=False, auto_adjust=False,
                     threads=False, session=yf_session())
    if df.empty:
        raise RuntimeError(f"yfinance returned no rows for {ticker!r}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=lambda c: c.lower().replace(" ", "_"))[COLUMNS]
    df.index = pd.to_datetime(df.index).tz_localize(None).rename("date")
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f)
    return df


def ticker_currency(ticker: str) -> str | None:
    """Trading currency as reported by Yahoo metadata (None if unavailable)."""
    import yfinance as yf

    t = yf.Ticker(ticker, session=yf_session())
    t.history(period="5d")
    return (t.history_metadata or {}).get("currency")


def fetched_on(ticker: str) -> date:
    """Date the cached file was downloaded; bars dated on/after it may be incomplete."""
    return date.fromtimestamp(cache_file(ticker).stat().st_mtime)


def to_long(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """{ticker: OHLCV frame} -> long table (date, ticker, open..volume, fetched_on)."""
    parts = [df.assign(ticker=t, fetched_on=pd.Timestamp(fetched_on(t))).reset_index()
             for t, df in frames.items()]
    out = pd.concat(parts, ignore_index=True)
    return out[["date", "ticker", *COLUMNS, "fetched_on"]].sort_values(["ticker", "date"], ignore_index=True)
