"""Build the public demo dataset (committed to git, used by the public app).

1. Daily prices for config markets + demo portfolio tickers -> data/demo/prices.parquet (long format).
2. A SYNTHETIC portfolio -> data/demo/portfolio_demo.csv:
   - tickers and target weights below are an arbitrary illustration, not a recommendation;
   - entry_price = actual close on the first trading day >= ENTRY_DATE (from the fetched data);
   - currency = trading currency from Yahoo metadata;
   - quantity sized so the position is worth weight * NOTIONAL_USD at entry.

Usage: python scripts/build_demo_data.py [--refresh]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from crisislab.config import load_settings
from crisislab.data.market import fetch_ticker, ticker_currency, to_long
from crisislab.net import use_os_trust_store

# Synthetic, illustrative only.
DEMO_WEIGHTS = {
    "005930.KS": 0.15,  # Samsung Electronics
    "000660.KS": 0.10,  # SK hynix
    "035420.KS": 0.05,  # NAVER
    "THYAO.IS": 0.10,   # Turkish Airlines
    "GARAN.IS": 0.10,   # Garanti BBVA
    "SPY": 0.25,        # S&P 500 ETF
    "AAPL": 0.10,
    "TLT": 0.15,        # long US Treasuries ETF
}
ENTRY_DATE = "2025-01-02"
NOTIONAL_USD = 100_000
FX_TICKER = {"KRW": "KRW=X", "TRY": "TRY=X"}  # local currency per 1 USD


def main(refresh: bool) -> None:
    use_os_trust_store()
    s = load_settings()
    start = s.raw["data"]["start"]
    tickers = list(dict.fromkeys(s.all_market_tickers() + list(DEMO_WEIGHTS)))

    frames = {}
    for t in tickers:
        frames[t] = fetch_ticker(t, start, refresh=refresh)
        print(f"{t:10s} {len(frames[t]):5d} rows  {frames[t].index.min().date()} .. {frames[t].index.max().date()}")

    out_dir = s.path("demo_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    long = to_long(frames)
    long.to_parquet(out_dir / "prices.parquet", index=False)

    rows = []
    for t, w in DEMO_WEIGHTS.items():
        cur = ticker_currency(t)
        if cur is None:
            raise RuntimeError(f"no currency metadata for {t}")
        px = frames[t].loc[ENTRY_DATE:, "close"]
        d, price = px.index[0], float(px.iloc[0])
        fx = 1.0
        if cur != "USD":
            fx = float(frames[FX_TICKER[cur]].loc[:d, "close"].iloc[-1])
        qty = math.floor(w * NOTIONAL_USD * fx / price)
        rows.append({"ticker": t, "quantity": qty, "entry_price": round(price, 4),
                     "currency": cur, "entry_date": d.date().isoformat()})
    pf = pd.DataFrame(rows)
    pf.to_csv(out_dir / "portfolio_demo.csv", index=False)
    print(pf.to_string(index=False))
    size_mb = (out_dir / "prices.parquet").stat().st_size / 1e6
    print(f"prices.parquet: {len(long)} rows, {size_mb:.2f} MB")


if __name__ == "__main__":
    main(refresh="--refresh" in sys.argv)
