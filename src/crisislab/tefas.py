"""Turkish funds (TEFAS export): price/flow decomposition, episode flows, screening flags."""
from __future__ import annotations

import duckdb
import pandas as pd

from .config import Settings, load_settings
from .db import render


def connect(s: Settings | None = None, tefas_dir=None) -> duckdb.DuckDBPyConnection:
    s = s or load_settings()
    t = s.raw["tefas"]
    d = tefas_dir or (s.path("processed_dir") / "tefas")
    if not (d / "fund_snapshots.parquet").exists():
        raise FileNotFoundError(f"{d} has no TEFAS parquet; run scripts/build_tefas.py first")
    con = duckdb.connect()
    con.execute(render("30_tefas_base.sql", tefas_dir=d, start=t["flow_period"][0], end=t["flow_period"][1],
                       glitch_jump=t["glitch_jump"], glitch_offset=t["glitch_offset"]))
    return con


def episode_flows(con, s: Settings, day0: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = s.raw["tefas"]
    con.execute(render("31_tefas_episode.sql", day0=day0, k_min=t["episode_window"][0],
                       k_max=t["episode_window"][1], alert=t["outflow_alert_pct"] / 100))
    return (con.execute("SELECT * FROM tefas_episode ORDER BY category, k").df(),
            con.execute("SELECT * FROM tefas_episode_first_loss ORDER BY first_k_outflow NULLS LAST, base_value DESC").df())


def flags(con, s: Settings, tefas_dir=None) -> pd.DataFrame:
    f = s.raw["tefas"]["flags"]
    d = tefas_dir or (s.path("processed_dir") / "tefas")
    con.execute(render(
        "33_tefas_flags.sql", tefas_dir=d, window=f["returns_window_days"], min_obs=f["min_return_obs"],
        min_peers=f["min_peer_group"], smooth_pct=f["smooth_peer_pctile"], smooth_min=f["smooth_min_share_up"],
        ac_min=f["autocorr_min"], sharpe_pct=f["sharpe_peer_pctile"], conc_max=f["concentration_max_class_pct"],
        illiquid_csv=",".join(f["illiquid_classes"]), illiquid_min=f["illiquid_min_pct"], min_start_aum=f["inflow_min_start_aum_tl"],
        min_growth=f["inflow_min_growth"], cash_csv=",".join(f["cash_like_classes"]), cash_max=f["cash_like_exempt_pct"], min_flow_share=f["inflow_min_flow_share"],
        inv_growth=f["investor_growth_min"], inv_min_start=f["investor_min_start"]))
    df = con.execute("SELECT * FROM fund_flags").df()
    cols = [c for c in df.columns if c.startswith("flag_")]
    df["n_flags"] = df[cols].sum(axis=1)
    return df.sort_values(["n_flags", "end_value"], ascending=[False, False])


FLAG_TEXT = {
    "flag_smooth_returns": "unusually few down days vs category peers",
    "flag_autocorrelation": "daily returns strongly autocorrelated (smoothed valuations)",
    "flag_outlier_return_to_risk": "return-to-volatility in the top of its category",
    "flag_concentration": "one asset class dominates the portfolio",
    "flag_illiquid_assets": "mostly non-traded / appraisal-valued assets",
    "flag_inflow_driven_growth": "assets grew mainly from new money, not returns",
    "flag_investor_surge": "investor count jumped",
}
NOT_COMPUTABLE = {
    "rising bond coupons of issuers": "no issuer / bond issuance data in the TEFAS export",
    "high-interest borrowing": "no loan or interest-rate data in the TEFAS export",
}
