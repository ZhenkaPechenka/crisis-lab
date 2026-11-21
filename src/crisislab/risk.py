"""Portfolio valuation in the base currency, betas with quality flags, risk metrics and the risk score.

Conventions
- FX: Yahoo "{CCY}=X" = units of CCY per 1 USD. A local price P converts to USD as P / fx.
- Prices come from the cleaned `daily` table (sql/01_clean.sql); markets with different holidays are
  aligned on the union calendar with the last known close carried forward.
- Betas: OLS on weekly (Friday) local-currency returns against the home index (and the sector index for tagged
  positions). Weekly data avoid the closing-time mismatch between Korea, Turkey and the US.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as m
from .config import Settings


def fx_ticker(ccy: str) -> str:
    return f"{ccy}=X"


def price_panel(con, tickers: list[str]) -> pd.DataFrame:
    """date x ticker closes from the cleaned daily table, union calendar, forward-filled."""
    if not tickers:
        return pd.DataFrame()
    df = con.execute("SELECT date, ticker, close FROM daily WHERE list_contains(?, ticker)", [tickers]).df()
    p = df.pivot(index="date", columns="ticker", values="close").sort_index()
    p.index = pd.to_datetime(p.index)
    return p.ffill()


def country_of(ticker: str, s: Settings) -> str:
    suffixes = s.raw["portfolio"]["ticker_suffix_country"]
    for suf, country in sorted(suffixes.items(), key=lambda kv: -len(kv[0])):
        if suf and ticker.endswith(suf):
            return country
    return suffixes.get("", "unknown")


def holdings(pf: pd.DataFrame, panel: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Current value of each clean position in base currency. Positions without prices are kept and flagged."""
    base = s.raw["portfolio"]["base_currency"]
    rows = []
    for r in pf.itertuples():
        row = {"ticker": r.ticker, "quantity": r.quantity, "currency": r.currency,
               "country": country_of(r.ticker, s), "issues": r.issues}
        if r.ticker in panel and panel[r.ticker].notna().any():
            last = panel[r.ticker].dropna()
            fx = 1.0 if r.currency == base else panel.get(fx_ticker(r.currency), pd.Series(dtype=float)).dropna()
            if r.currency != base and fx.empty:
                row["issues"] = "; ".join(x for x in [r.issues, f"no FX series for {r.currency}"] if x)
            else:
                fx_last = fx if isinstance(fx, float) else float(fx.iloc[-1])
                row.update(price_date=last.index[-1].date(), price_local=float(last.iloc[-1]),
                           value=r.quantity * float(last.iloc[-1]) / fx_last)
        else:
            row["issues"] = "; ".join(x for x in [r.issues, "no market data"] if x)
        rows.append(row)
    h = pd.DataFrame(rows)
    priced = h["value"].notna() if "value" in h else pd.Series(False, index=h.index)
    h["weight"] = np.where(priced, h.get("value", 0) / h.loc[priced, "value"].sum(), np.nan)
    return h


def usd_panel(panel: pd.DataFrame, currencies: dict[str, str], base: str) -> pd.DataFrame:
    out = {}
    for t, ccy in currencies.items():
        if t not in panel:
            continue
        out[t] = panel[t] if ccy == base else panel[t] / panel.get(fx_ticker(ccy))
    return pd.DataFrame(out)


def position_betas(panel: pd.DataFrame, h: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Single-factor betas of each position (local currency): to its home index and, if tagged, to its sector index.

    The factors are estimated separately on purpose: Korean chip makers are a large part of KOSPI, so a joint
    regression splits the effect arbitrarily (collinearity). Reliability is judged on the home-index fit.
    """
    st, pc = s.raw["stress"], s.raw["portfolio"]
    weekly = panel.resample(st["beta_frequency"]).last().pct_change(fill_method=None).iloc[1:]
    weekly = weekly.tail(st["beta_window_weeks"])
    rows = []
    for r in h.dropna(subset=["value"]).itertuples():
        home = pc["home_index"].get(r.country)
        sector = next((tag["index"] for tag in pc["sector_tags"].values() if r.ticker in tag["tickers"]), None)
        row = {"ticker": r.ticker, "home_index": home, "sector_index": sector}
        for kind, f in (("home", home), ("sector", sector)):
            if f and f in weekly and r.ticker in weekly:
                est = m.estimate_betas(weekly[r.ticker], weekly[[f]])
                row.update({f"beta[{f}]": float(est["betas"][f]), f"r2_{kind}": est["r2"], f"n_{kind}": est["n"]})
        n, r2 = row.get("n_home", 0), row.get("r2_home", np.nan)
        row["reliable"] = bool(n >= st["min_observations"] and r2 >= st["min_r2"])
        rows.append(row)
    return pd.DataFrame(rows)


def portfolio_series(h: pd.DataFrame, upanel: pd.DataFrame, lookback: int) -> pd.Series:
    """Value of the CURRENT holdings over history (quantities held constant), base currency."""
    held = h.dropna(subset=["value"])
    vals = upanel[held["ticker"]].mul(held.set_index("ticker")["quantity"], axis=1)
    return vals.dropna().sum(axis=1).tail(lookback + 1)


def risk_metrics(h: pd.DataFrame, upanel: pd.DataFrame, panel: pd.DataFrame, s: Settings,
                 worst_stress: float) -> dict:
    rs, pc = s.raw["risk_score"], s.raw["portfolio"]
    held = h.dropna(subset=["value"]).set_index("ticker")
    w = held["weight"]
    series = portfolio_series(h, upanel, rs["lookback_days"])
    rets = m.simple_returns(series)
    weekly_p = series.resample(s.raw["stress"]["beta_frequency"]).last().pct_change().dropna()
    mkt = panel[pc["market_factor"]].resample(s.raw["stress"]["beta_frequency"]).last().pct_change().dropna()
    beta = m.estimate_betas(weekly_p, mkt.rename("market"))
    return {
        "volatility": m.annualized_vol(rets),
        "max_drawdown": m.max_drawdown(series),
        "top5_share": m.top_n_share(w, 5),
        "hhi": m.herfindahl(w),
        "beta": float(beta["betas"]["market"]),
        "beta_r2": beta["r2"], "beta_n": beta["n"],
        "max_country_share": float(m.group_shares(w, held["country"]).iloc[0]),
        "foreign_ccy_share": float(w[held["currency"] != pc["base_currency"]].sum()),
        "worst_stress_loss": worst_stress,
        "history_days": len(rets), "history_start": series.index[0].date(), "history_end": series.index[-1].date(),
    }


def risk_score(values: dict, cfg: dict) -> tuple[float, str, pd.DataFrame]:
    """Weighted 0-100 score; each component scaled linearly between its low (0) and high (100) anchors."""
    rows = []
    for name, c in cfg["components"].items():
        x = values[name]
        sub = 100 * float(np.clip((x - c["low"]) / (c["high"] - c["low"]), 0, 1))
        rows.append({"component": name, "value": x, "low (0 pts)": c["low"], "high (100 pts)": c["high"],
                     "sub_score": sub, "weight": c["weight"], "points": sub * c["weight"]})
    br = pd.DataFrame(rows)
    total = float(br["points"].sum())
    lv = cfg["levels"]
    level = ("low" if total < lv["low"] else "moderate" if total < lv["moderate"]
             else "high" if total < lv["high"] else "very high")
    return total, level, br
