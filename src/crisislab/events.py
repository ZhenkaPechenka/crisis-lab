"""Event study orchestration: SQL in sql/0x-1x, parameters from config.yaml."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .config import Settings, load_settings
from .db import connect, render


def _maps(s: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = s.raw["markets"]
    index_map = pd.DataFrame([
        {"ticker": v["ticker"], "market": name, "country": v["country"],
         "fx_ticker": m["fx"][v["fx"]]["ticker"]}
        for name, v in m["indices"].items()
    ])
    proxies = s.raw["episodes"]["classification"]["sector_proxies"]
    sector_map = pd.DataFrame([{"country": c, "ticker": t} for c, ts in proxies.items() for t in ts],
                              columns=["country", "ticker"])
    return index_map, sector_map


def prepare(s: Settings | None = None, prices_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    s = s or load_settings()
    con = connect(prices_path)
    index_map, sector_map = _maps(s)
    con.register("index_map_df", index_map)
    con.register("sector_map_df", sector_map)
    con.execute("CREATE OR REPLACE TABLE index_map AS SELECT * FROM index_map_df")
    con.execute("CREATE OR REPLACE TABLE sector_map AS SELECT * FROM sector_map_df")
    con.execute(render("01_clean.sql"))
    return con


def build_episodes(con, s: Settings, threshold_pct: float | None = None, gap: int | None = None) -> None:
    e = s.raw["episodes"]
    con.execute(render("10_episodes.sql",
                       threshold=(threshold_pct if threshold_pct is not None else e["crash_threshold_pct"]) / 100,
                       gap=gap if gap is not None else e["merge_gap_days"]))


def run(s: Settings | None = None, prices_path: Path | None = None) -> dict[str, pd.DataFrame]:
    s = s or load_settings()
    e, c = s.raw["episodes"], s.raw["episodes"]["classification"]
    ctrl = s.raw["markets"]["controls"]
    con = prepare(s, prices_path)
    build_episodes(con, s)
    con.execute(render("11_episode_metrics.sql", window_after=e["window_after"],
                       spx=ctrl["SP500"]["ticker"], sox=ctrl["SOX"]["ticker"],
                       sector_beta_window=c["sector_beta_window"]))
    con.execute(render("12_classify.sql",
                       global_spx=c["global_spx_prev_drop_pct"] / 100,
                       sector_sox=c["sector_sox_prev_drop_pct"] / 100,
                       sector_excess=c["sector_excess_pp"] / 100,
                       liq_volume=c["liquidity_rel_volume"],
                       liq_days=c["liquidity_recovery_days"],
                       local_fx=c["local_fx_move_pct"] / 100))
    con.execute(render("13_event_paths.sql", window_before=e["window_before"], window_after=e["window_after"]))
    out = {
        "episodes": con.execute("SELECT * FROM episode_classified ORDER BY country, day0").df(),
        "paths": con.execute("SELECT * FROM event_paths").df(),
        "crash_days": con.execute(
            "SELECT country, date, ret, rel_volume_20d, ep_seq FROM crash_days ORDER BY country, date").df(),
        "flags": con.execute(
            "SELECT ticker, date, close, volume, flag FROM prices_flagged WHERE flag IS NOT NULL "
            "ORDER BY ticker, date").df(),
        "distribution": con.execute(
            "SELECT m.country, d.ticker, d.date, d.ret FROM daily d JOIN index_map m USING (ticker) "
            "WHERE d.ret IS NOT NULL").df(),
        "as_of": con.execute(
            "SELECT m.country, MAX(d.date) AS last_complete_bar FROM daily d JOIN index_map m USING (ticker) "
            "GROUP BY 1").df(),
    }
    out["sensitivity"] = sensitivity(con, s)
    out["candidates"] = verify_candidates(out["episodes"], out["crash_days"], s)
    return out


def sensitivity(con, s: Settings) -> pd.DataFrame:
    """Number of crash days and episodes for alternative thresholds / merge gaps."""
    e = s.raw["episodes"]
    rows = []
    for thr in e["sensitivity_thresholds_pct"]:
        for gap in e["sensitivity_gaps"]:
            build_episodes(con, s, thr, gap)
            r = con.execute("""SELECT country, COUNT(*) AS episodes, SUM(n_crash_days) AS crash_days,
                                      COUNT(*) FILTER (WHERE year(day0) = 2026) AS episodes_2026
                               FROM episodes GROUP BY country""").df()
            rows.append(r.assign(threshold_pct=thr, gap_days=gap))
    build_episodes(con, s)  # restore configured episodes
    return pd.concat(rows, ignore_index=True)


def verify_candidates(episodes: pd.DataFrame, crash_days: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Check each user-supplied candidate (YYYY-MM-DD or YYYY-MM) against the rule-based crash days."""
    cand = s.raw["episodes"]["candidates"]
    cd = crash_days.assign(date=pd.to_datetime(crash_days["date"]))
    ep = episodes.assign(day0=pd.to_datetime(episodes["day0"]), last_crash_day=pd.to_datetime(episodes["last_crash_day"]))
    rows = []
    for country, items in cand.items():
        days = cd[cd["country"] == country]
        eps = ep[ep["country"] == country]
        for item in items:
            if len(item) == 7:  # month
                hit = days[days["date"].dt.strftime("%Y-%m") == item]
            else:
                hit = days[days["date"] == pd.Timestamp(item)]
            matched = [r["episode_id"] for _, r in eps.iterrows()
                       if any(r["day0"] <= d <= r["last_crash_day"] for d in hit["date"])]
            rows.append({
                "country": country, "candidate": item, "confirmed": not hit.empty,
                "crash_days_matched": ", ".join(d.strftime("%Y-%m-%d") for d in hit["date"]),
                "worst_ret_matched": hit["ret"].min() if not hit.empty else None,
                "episodes": ", ".join(matched),
            })
    return pd.DataFrame(rows)


def forward_returns(s: Settings | None = None, prices_path: Path | None = None) -> pd.DataFrame:
    """Forward 1/5/20-day index returns for every day, with crash-day and episode tags (sql/20)."""
    s = s or load_settings()
    con = prepare(s, prices_path)
    build_episodes(con, s)
    con.execute(render("20_forward_returns.sql", threshold=s.raw["episodes"]["crash_threshold_pct"] / 100))
    return con.execute("SELECT * FROM forward_returns ORDER BY country, date").df()
