"""Telegram watchlist: any Yahoo ticker (stocks, ETFs, crypto such as BTC-USD).

- Tickers are validated against Yahoo when added; unknown symbols are rejected, never guessed.
- Prices: daily bars from Yahoo; the last bar can be today's unfinished session ("latest price").
- Alerts: sharp move (latest price vs previous close) and a breakout to a new N-day high/low.
- Chart: price indexed to 100 vs the S&P 500 over the same dates, plus daily volume.
  Yahoo has no split of volume into buys and sells; bars are colored by the day's direction only.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .alerts.rules import Alert
from .config import Settings

PERIOD_DAYS = {"1mo": 31, "3mo": 92, "6mo": 183, "1y": 366, "2y": 731, "5y": 1827}


@dataclass
class Quote:
    ticker: str
    bars: pd.DataFrame          # date-indexed: open, high, low, close, volume
    currency: str | None
    kind: str                   # "crypto" or "default"
    name: str | None


def fetch(ticker: str, period: str = "2y") -> Quote | None:
    """Daily bars from Yahoo (None if Yahoo knows no such ticker)."""
    import yfinance as yf

    from .net import yf_session

    t = yf.Ticker(ticker, session=yf_session())
    df = t.history(period=period, interval="1d", auto_adjust=False)
    if df is None or df.empty or df["Close"].dropna().empty:
        return None
    meta = t.history_metadata or {}
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    kind = "crypto" if str(meta.get("instrumentType", "")).upper() == "CRYPTOCURRENCY" else "default"
    return Quote(ticker, df, meta.get("currency"), kind, meta.get("longName") or meta.get("shortName"))


# ---------------------------------------------------------------- watchlist storage (data/state, gitignored)
class Watchlist:
    def __init__(self, state_dir: Path):
        self.path = Path(state_dir) / "watchlist.json"

    def load(self) -> dict[str, dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def save(self, items: dict[str, dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)


def fmt_price(x: float) -> str:
    """61938.2 -> '61,938'; 187.456 -> '187.46'; 0.000123 -> '0.000123'."""
    if pd.isna(x):
        return "n/a"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:,.2f}" if abs(x) >= 1 else f"{x:.6g}"


def human(x: float, _pos=None) -> str:
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= div:
            return f"{x / div:g}{suf}"
    return f"{x:g}"


def normalize(symbol: str) -> str:
    return symbol.strip().upper()


# ---------------------------------------------------------------- numbers
def snapshot(q: Quote) -> dict:
    b = q.bars
    last, prev = b["close"].iloc[-1], (b["close"].iloc[-2] if len(b) > 1 else np.nan)
    d = b.index[-1]

    def back(days: int) -> float:
        x = b["close"][b.index <= d - np.timedelta64(days, "D")]
        return float(last / x.iloc[-1] - 1) if len(x) else np.nan

    ytd = b["close"][b.index < pd.Timestamp(d.year, 1, 1)]
    hist = b.iloc[:-1]
    return {"last": float(last), "date": d.date(), "day": float(last / prev - 1),
            "1w": back(7), "1m": back(30), "1y": back(365),
            "ytd": float(last / ytd.iloc[-1] - 1) if len(ytd) else np.nan,
            "high_252": float(hist["high"].tail(252).max()) if len(hist) else np.nan,
            "low_252": float(hist["low"].tail(252).min()) if len(hist) else np.nan}


def move_threshold(item: dict, cfg: dict, kind: str) -> float:
    return float(item.get("move_pct") or cfg["move_pct"].get(kind, cfg["move_pct"]["default"]))


def rules(q: Quote, item: dict, cfg: dict) -> list[Alert]:
    """Sharp move and N-day breakout alerts for one ticker (last bar vs the bars before it)."""
    b = q.bars
    if len(b) < 2:
        return []
    out = []
    d = str(b.index[-1].date())
    last, prev = float(b["close"].iloc[-1]), float(b["close"].iloc[-2])
    move = last / prev - 1
    thr = move_threshold(item, cfg, q.kind)
    if abs(move) >= thr / 100:
        word = "jumped" if move > 0 else "dropped"
        out.append(Alert("watch_move", q.ticker, f"{d}:{'up' if move > 0 else 'down'}",
                         f"{q.ticker} {word} {100 * move:+.1f}% vs the previous close "
                         f"(now {fmt_price(last)} {q.currency or ''}, threshold ±{thr:g}%)."))
    for n in cfg["breakout_days"]:
        hist = b.iloc[-(n + 1):-1]
        if len(hist) < n:
            continue  # not enough history for this window: no alert rather than a wrong one
        if last > hist["high"].max():
            out.append(Alert("watch_high", f"{q.ticker}:{n}", d,
                             f"{q.ticker} broke above its {n}-day high ({fmt_price(hist['high'].max())}): now {fmt_price(last)}."))
        if last < hist["low"].min():
            out.append(Alert("watch_low", f"{q.ticker}:{n}", d,
                             f"{q.ticker} fell below its {n}-day low ({fmt_price(hist['low'].min())}): now {fmt_price(last)}."))
    return out


def price_text(q: Quote, bench: Quote | None) -> str:
    s = snapshot(q)
    f = lambda x: "n/a" if pd.isna(x) else f"{100 * x:+.1f}%"  # noqa: E731
    lines = [f"{q.ticker}{' — ' + q.name if q.name else ''}",
             f"Latest: {fmt_price(s['last'])} {q.currency or ''} (bar {s['date']}; today's bar may be unfinished)",
             f"Day {f(s['day'])} | 1w {f(s['1w'])} | 1m {f(s['1m'])} | YTD {f(s['ytd'])} | 1y {f(s['1y'])}"]
    if not pd.isna(s["high_252"]):
        lines.append(f"vs 252-day high {f(s['last'] / s['high_252'] - 1)}, vs 252-day low {f(s['last'] / s['low_252'] - 1)}")
    if bench is not None:
        b = snapshot(bench)
        lines.append(f"S&P 500 for comparison: 1m {f(b['1m'])} | 1y {f(b['1y'])}")
    lines.append("Yahoo quotes can be delayed. Analytics, not investment advice.")
    return "\n".join(lines)


# ---------------------------------------------------------------- chart (PNG for Telegram)
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e8e7e3"
ASSET, BENCH, UP, DOWN = "#2a78d6", "#8a8984", "#2a78d6", "#eb6834"


def chart_png(q: Quote, bench: Quote | None, period: str, vol_avg: int = 20) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start = q.bars.index[-1] - np.timedelta64(PERIOD_DAYS[period], "D")
    a = q.bars[q.bars.index >= start]
    has_vol = a["volume"].fillna(0).gt(0).any()
    fig, axes = plt.subplots(2 if has_vol else 1, 1, figsize=(9, 6.2 if has_vol else 4.4), dpi=130,
                             sharex=True, gridspec_kw={"height_ratios": [3, 1]} if has_vol else None,
                             facecolor=SURFACE)
    ax = axes[0] if has_vol else axes
    base = a["close"].iloc[0]
    ax.plot(a.index, 100 * a["close"] / base, color=ASSET, lw=2, label=q.ticker)
    title_bits = [f"{q.ticker} {100 * (a['close'].iloc[-1] / base - 1):+.1f}%"]
    if bench is not None:
        bb = bench.bars["close"].reindex(a.index.union(bench.bars.index)).ffill().reindex(a.index).dropna()
        if len(bb):
            ax.plot(bb.index, 100 * bb / bb.iloc[0], color=BENCH, lw=1.6, ls="--", label="S&P 500")
            title_bits.append(f"S&P 500 {100 * (bb.iloc[-1] / bb.iloc[0] - 1):+.1f}%")
            ax.annotate("S&P 500", (bb.index[-1], 100 * bb.iloc[-1] / bb.iloc[0]), xytext=(6, 0),
                        textcoords="offset points", color=TEXT_2, fontsize=9, va="center")
    ax.annotate(q.ticker, (a.index[-1], 100 * a["close"].iloc[-1] / base), xytext=(6, 0),
                textcoords="offset points", color=TEXT, fontsize=9, va="center")
    ax.axhline(100, color=TEXT_2, lw=0.8)
    ax.set_title(f"{period}: " + " vs ".join(title_bits), loc="left", color=TEXT, fontsize=12)
    ax.set_ylabel("Indexed, start = 100", color=TEXT_2)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    if has_vol:
        v = axes[1]
        up = a["close"] >= a["close"].shift(1)
        v.bar(a.index[up], a["volume"][up], color=UP, width=0.8, label="volume, day up")
        v.bar(a.index[~up], a["volume"][~up], color=DOWN, width=0.8, label="volume, day down")
        v.plot(a.index, a["volume"].rolling(vol_avg).mean(), color=TEXT_2, lw=1.2, label=f"{vol_avg}-day average")
        v.set_ylabel("Volume", color=TEXT_2)
        from matplotlib.ticker import FuncFormatter
        v.yaxis.set_major_formatter(FuncFormatter(human))
        v.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
        v.text(1.0, -0.42, "Yahoo has no buy/sell split: colors show only whether the day closed up or down.",
               transform=v.transAxes, ha="right", fontsize=7, color=TEXT_2)
    for x in np.atleast_1d(axes):
        x.set_facecolor(SURFACE)
        x.grid(color=GRID, lw=0.8)
        x.tick_params(colors=TEXT_2, labelsize=8)
        for side in ("top", "right"):
            x.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            x.spines[side].set_color(GRID)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE)
    plt.close(fig)
    return buf.getvalue()
