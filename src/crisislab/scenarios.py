"""Stress tests: hypothetical factor shocks and replays of historical episodes.

Hypothetical: position local return = beta x shock of its home index or, for sector-tagged positions, of its
sector index; if both are shocked, the larger move is used (single-factor betas, linear); then the currency move
is applied exactly: USD return = (1 + local) / (1 + fx_shock) - 1,
where fx_shock = % change of local currency per USD (+ = dollar stronger).

Historical: actual base-currency return of each position from the episode's day -1 close to the index trough date.
A position with no price on those dates is approximated by beta x its home-index move and the actual FX move,
and marked "proxy". Linear betas estimated in calm periods tend to understate crisis losses.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .config import Settings
from .risk import fx_ticker


def hypothetical(h: pd.DataFrame, betas: pd.DataFrame, scenario: dict, s: Settings) -> pd.DataFrame:
    """Scenario return of each position in the base currency.

    Local move: beta_home x shock(home index), or beta_sector x shock(sector index) for a sector-tagged position.
    If both are shocked, the larger move in absolute terms is used (conservative, no double counting).
    Currency: USD return = (1 + local) / (1 + fx shock) - 1, fx shock = % change of local currency per USD.
    """
    base = s.raw["portfolio"]["base_currency"]
    held = h.dropna(subset=["value"]).set_index("ticker")
    b = betas.set_index("ticker")
    shocks = {k: v / 100 for k, v in scenario["shocks"].items()}
    local, driver = {}, {}
    for t in held.index:
        r = b.loc[t] if t in b.index else pd.Series(dtype=object)
        cands = {}
        for f in (r.get("home_index"), r.get("sector_index")):
            if isinstance(f, str) and f in shocks and pd.notna(r.get(f"beta[{f}]")):
                cands[f] = r[f"beta[{f}]"] * shocks[f]
        if cands:  # both indices shocked -> the larger move (conservative), never their sum
            driver[t] = max(cands, key=lambda f: abs(cands[f]))
            local[t] = cands[driver[t]]
        else:
            local[t], driver[t] = 0.0, ""
    local = pd.Series(local, dtype=float)
    fx = pd.Series([0.0 if c == base else shocks.get(c, shocks.get("USD", 0.0)) for c in held["currency"]],
                   index=held.index)
    usd = (1 + local) / (1 + fx) - 1
    out = pd.DataFrame({"weight": held["weight"], "driver": pd.Series(driver), "local_return": local,
                        "fx_shock": fx, "return": usd, "contribution": held["weight"] * usd})
    if "value" in held:
        out["pnl"] = held["value"] * usd
    return out.sort_values("contribution")


def historical(h: pd.DataFrame, betas: pd.DataFrame, panel: pd.DataFrame, upanel: pd.DataFrame,
               episode: pd.Series, s: Settings) -> pd.DataFrame:
    pc = s.raw["portfolio"]
    held = h.dropna(subset=["value"]).set_index("ticker")
    b = betas.set_index("ticker")
    d0, d1 = pd.Timestamp(episode["base_date"]), pd.Timestamp(episode["trough_date"])

    def asof(series: pd.Series, d: pd.Timestamp) -> float:
        x = series.loc[:d].dropna()
        if x.empty:
            return np.nan
        return float(x.iloc[-1]) if pd.Timestamp(x.index[-1]) >= d - timedelta(days=7) else np.nan

    rows = []
    for t, r in held.iterrows():
        a, z = asof(upanel[t], d0), asof(upanel[t], d1)
        if not np.isnan(a) and not np.isnan(z):
            rows.append({"ticker": t, "return": z / a - 1, "method": "actual"})
            continue
        home = pc["home_index"].get(r["country"])
        beta = b.loc[t].get(f"beta[{home}]", np.nan) if t in b.index else np.nan
        hi0, hi1 = asof(panel[home], d0), asof(panel[home], d1)
        fx0 = fx1 = 1.0
        if r["currency"] != pc["base_currency"]:
            fx0, fx1 = asof(panel[fx_ticker(r["currency"])], d0), asof(panel[fx_ticker(r["currency"])], d1)
        ret = (1 + beta * (hi1 / hi0 - 1)) / (fx1 / fx0) - 1
        rows.append({"ticker": t, "return": ret, "method": "proxy (beta x index)" if not np.isnan(ret) else "no data"})
    out = pd.DataFrame(rows).set_index("ticker")
    out["weight"] = held["weight"]
    out["contribution"] = out["weight"] * out["return"]
    if "value" in held:
        out["pnl"] = held["value"] * out["return"]
    return out.sort_values("contribution")


def select_episodes(episodes: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Confirmed 2026 episodes plus the configured control periods ("YYYY-MM" or "YYYY")."""
    d = pd.to_datetime(episodes["day0"])
    keep = d.dt.year == 2026
    for c in s.raw["stress"]["historical_controls"]:
        keep |= d.dt.strftime("%Y-%m").str.startswith(c) if len(c) == 7 else d.dt.year == int(c)
    return episodes[keep].sort_values(["country", "day0"])
