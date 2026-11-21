"""Portfolio CSV loading and validation.

Universal CSV columns: ticker, quantity, entry_price, currency, entry_date.
Problems are reported as flags, never silently fixed or guessed.
IBKR Flex Query (section "Open Positions") is read-only: a file you export, no API, no trading rights.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable

import pandas as pd

REQUIRED = ["ticker", "quantity", "entry_price", "currency", "entry_date"]
KNOWN_CURRENCIES = {"USD", "KRW", "TRY", "EUR", "GBP", "JPY", "CHF", "HKD", "CNY"}


def load_csv(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"ticker": str, "currency": str})
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def validate(df: pd.DataFrame, known_tickers: set[str] | None = None) -> pd.DataFrame:
    """Return the frame with an `issues` column (empty string = row is clean).

    Raises only if required columns are missing entirely.
    """
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    out = df.copy()
    out["ticker"] = out["ticker"].str.strip().str.upper()
    out["currency"] = out["currency"].str.strip().str.upper()
    issues: list[list[str]] = [[] for _ in range(len(out))]

    qty = pd.to_numeric(out["quantity"], errors="coerce")
    px = pd.to_numeric(out["entry_price"], errors="coerce")
    dt = pd.to_datetime(out["entry_date"], errors="coerce")
    dup = out.duplicated("ticker", keep=False)

    for i in range(len(out)):
        row = out.iloc[i]
        if pd.isna(row["ticker"]) or not row["ticker"]:
            issues[i].append("empty ticker")
        if pd.isna(qty.iloc[i]):
            issues[i].append("quantity not a number")
        elif qty.iloc[i] == 0:
            issues[i].append("zero quantity")
        if pd.isna(px.iloc[i]) or px.iloc[i] <= 0:
            issues[i].append("bad entry_price")
        if pd.isna(dt.iloc[i]):
            issues[i].append("bad entry_date")
        if row["currency"] not in KNOWN_CURRENCIES:
            issues[i].append(f"unknown currency {row['currency']!r}")
        if dup.iloc[i]:
            issues[i].append("duplicate ticker")
        if known_tickers is not None and row["ticker"] not in known_tickers:
            issues[i].append("no market data")

    out["quantity"], out["entry_price"], out["entry_date"] = qty, px, dt
    out["issues"] = ["; ".join(x) for x in issues]
    return out


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _pick(columns, aliases: list[str]) -> str | None:
    by_norm = {_norm(c): c for c in columns}
    for a in aliases:
        if _norm(a) in by_norm:
            return by_norm[_norm(a)]
    return None


def read_flex_table(path: Path | str) -> pd.DataFrame:
    """Rows of the Open Positions section from a Flex Query export (XML or CSV)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("<"):
        root = ET.fromstring(text)
        rows = [el.attrib for el in root.iter("OpenPosition")]
        return pd.DataFrame(rows)
    return pd.read_csv(path, dtype=str)


def load_ibkr_flex(path: Path | str, cfg: dict) -> pd.DataFrame:
    """Map an IBKR Open Positions export to the universal columns.

    Columns not found are reported, never invented. Rows of unsupported asset classes are kept with an issue.
    Output columns: ibkr_symbol, ticker (unresolved yet), quantity, entry_price, currency, entry_date, isin,
    asset_class, mark_price, issues.
    """
    raw = read_flex_table(path)
    fields = cfg["fields"]
    found = {k: _pick(raw.columns, v) for k, v in fields.items()}
    missing = [k for k in ("ticker", "quantity", "currency") if found[k] is None]
    if missing:
        raise ValueError(f"Flex export lacks required fields {missing}; expected one of "
                         f"{ {k: fields[k] for k in missing} }. Columns present: {list(raw.columns)}")
    col = lambda k: raw[found[k]] if found[k] else pd.Series([None] * len(raw))  # noqa: E731
    out = pd.DataFrame({
        "ibkr_symbol": col("ticker").str.strip(),
        "quantity": pd.to_numeric(col("quantity"), errors="coerce"),
        "entry_price": pd.to_numeric(col("cost_price"), errors="coerce"),
        "mark_price": pd.to_numeric(col("price"), errors="coerce"),
        "currency": col("currency").str.strip().str.upper(),
        "entry_date": col("date"),
        "isin": col("isin"),
        "asset_class": col("asset_class"),
    })
    issues = []
    for ac in out["asset_class"]:
        ok = ac is None or pd.isna(ac) or str(ac).upper() in cfg["supported_asset_classes"]
        issues.append("" if ok else f"unsupported asset class {ac!r}")
    out["issues"] = issues
    out.attrs["field_map"] = found
    return out


def resolve_tickers(df: pd.DataFrame, cfg: dict, has_data: Callable[[str], bool],
                    overrides: dict[str, str] | None = None) -> pd.DataFrame:
    """Turn IBKR symbols into Yahoo tickers without guessing.

    Order: explicit override -> currency suffix candidates that actually have Yahoo data.
    Zero or several matching candidates -> ticker left empty and an issue recorded.
    """
    overrides = overrides or {}
    out = df.copy()
    tickers, issues = [], []
    for sym, ccy, prev in zip(out["ibkr_symbol"], out["currency"], out["issues"]):
        note = [prev] if prev else []
        if sym in overrides:
            tickers.append(overrides[sym])
        else:
            cands = [f"{sym}{suf}" for suf in cfg["currency_suffix_candidates"].get(ccy, [])]
            hits = [c for c in cands if has_data(c)]
            if len(hits) == 1:
                tickers.append(hits[0])
            else:
                tickers.append(None)
                note.append("no Yahoo match" if not hits else f"ambiguous: {', '.join(hits)} (add to override file)")
        issues.append("; ".join(n for n in note if n))
    out["ticker"], out["issues"] = tickers, issues
    return out
