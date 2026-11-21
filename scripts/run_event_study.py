"""Stage 3: rule-based crash episodes, event-study metrics, charts and a generated report.

Outputs (all numbers in the report are computed here):
  data/demo/episodes.parquet, data/demo/event_paths.parquet, data/demo/crash_days.parquet
  reports/event_study.md, reports/figures/*.html

Usage: python scripts/run_event_study.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from crisislab import charts
from crisislab.config import load_settings
from crisislab.events import run

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"


def pct(x, nd=1):
    return "" if pd.isna(x) else f"{100 * x:+.{nd}f}%"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


def threshold_section(dist: pd.DataFrame, s) -> str:
    thr = s.raw["episodes"]["crash_threshold_pct"] / 100
    rows = []
    for country, g in dist.groupby("country"):
        r = g["ret"]
        row = {"country": country, "trading days": len(r),
               "first": str(g["date"].min().date()), "last": str(g["date"].max().date()),
               "daily st.dev.": f"{100 * r.std():.2f}%",
               "1st percentile": f"{100 * r.quantile(0.01):.2f}%",
               "0.5th percentile": f"{100 * r.quantile(0.005):.2f}%",
               f"share of days <= -{100 * thr:.0f}%": f"{100 * (r <= -thr).mean():.2f}%"}
        for t in s.raw["episodes"]["sensitivity_thresholds_pct"]:
            row[f"days <= -{t}%"] = int((r <= -t / 100).sum())
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def main() -> None:
    s = load_settings()
    o = run(s)
    ep, paths = o["episodes"], o["paths"]
    demo = s.path("demo_dir")
    ep.to_parquet(demo / "episodes.parquet", index=False)
    paths.to_parquet(demo / "event_paths.parquet", index=False)
    o["crash_days"].to_parquet(demo / "crash_days.parquet", index=False)

    FIG.mkdir(parents=True, exist_ok=True)
    cand = o["candidates"]
    ep["day0"] = pd.to_datetime(ep["day0"])
    figs = {}
    for country, name in [("KR", "KOSPI"), ("TR", "BIST 100")]:
        hl = sorted({e for x in cand.loc[cand["country"] == country, "episodes"] for e in x.split(", ") if e})
        p = paths[paths["country"] == country]
        figs[f"overlay_{country}"] = charts.episodes_chart(
            p, hl, title=f"{name}: crash episodes aligned on day 0 (candidate episodes highlighted, all others gray)")
        figs[f"fx_{country}"] = charts.episodes_chart(
            p, hl, value="fx_level", ytitle=f"{'KRW' if country == 'KR' else 'TRY'} per USD, day −1 = 100",
            title=f"{name} episodes: local currency per USD (up = local currency weaker)")
    full = ep[ep["window_complete"]]  # medians only over episodes with all 60 days observed
    groups = {
        "KR 2026": full.loc[(full.country == "KR") & (full.day0.dt.year == 2026), "episode_id"].tolist(),
        "TR 2026": full.loc[(full.country == "TR") & (full.day0.dt.year == 2026), "episode_id"].tolist(),
        "KR 2019-25": full.loc[(full.country == "KR") & (full.day0.dt.year < 2026), "episode_id"].tolist(),
        "TR 2019-25": full.loc[(full.country == "TR") & (full.day0.dt.year < 2026), "episode_id"].tolist(),
    }
    groups = {k: v for k, v in groups.items() if v}
    figs["compare_countries"] = charts.country_medians(
        paths, groups, title="Median path after day 0 (episodes with a complete 60-day window)")
    for name, f in figs.items():
        f.write_html(FIG / f"{name}.html", include_plotlyjs="cdn")

    # ---------- report
    fl = o["flags"]
    fl_idx = fl[fl["ticker"].isin(["^KS11", "XU100.IS"])].assign(date=lambda d: d["date"].dt.date)
    ep_tbl = pd.DataFrame({
        "episode": ep["episode_id"],
        "crash days (≤ threshold)": ep["crash_dates"],
        "day 0": ep["day0_ret"].map(pct),
        "worst day": ep["worst_day_ret"].map(pct),
        "depth (≤60d)": ep["depth"].map(pct),
        "days to trough": ep["days_to_trough"],
        "days to recover": ep["days_to_recovery"].map(lambda v: "not recovered" if pd.isna(v) else int(v)),
        "overlaps next": ep["overlaps_next"].map({True: "yes", False: ""}),
        "FX day 0": ep["fx_change_day0"].map(pct),
        "FX max weaker": ep["fx_max_weakening"].map(pct),
        "volume ×20d": ep["day0_rel_volume"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}"),
    })
    feat_tbl = pd.DataFrame({
        "episode": ep["episode_id"],
        "S&P prev session": ep["spx_prev_ret"].map(pct),
        "S&P day 0": ep["spx_day0_ret"].map(pct),
        "SOX prev session": ep["sox_prev_ret"].map(pct),
        "chips beyond beta": ep["sector_abnormal_ret"].map(pct),
        "labels (interpretation)": ep["labels"],
    })
    cand_tbl = cand.assign(confirmed=cand["confirmed"].map({True: "yes", False: "NO"}),
                           worst_ret_matched=cand["worst_ret_matched"].map(pct))
    sens = o["sensitivity"].pivot_table(index=["country", "threshold_pct"], columns="gap_days",
                                        values="episodes", aggfunc="first").reset_index()
    sens.columns = [f"gap {c}" if isinstance(c, (int, float)) else c for c in sens.columns]
    ctrl_rows = []
    for country in ["KR", "TR"]:
        for label, mask in [("March 2020", (ep.day0.dt.year == 2020) & (ep.day0.dt.month == 3)),
                            ("2022", ep.day0.dt.year == 2022)]:
            ids = ep.loc[(ep.country == country) & mask, "episode_id"].tolist()
            ctrl_rows.append({"country": country, "control period": label,
                              "episodes found": ", ".join(ids) or "none at this threshold"})
    e = s.raw["episodes"]
    c = e["classification"]
    as_of = ", ".join(f"{r.country} {r.last_complete_bar.date()}" for r in o["as_of"].itertuples())

    md = f"""# Event study: crash episodes in Korea and Turkey

*Generated by `scripts/run_event_study.py`; every number below is computed from `data/demo/prices.parquet`
(yfinance daily data). Last complete bar used: {as_of}. Analytics, not investment advice.*

## Rule
- **Crash day:** index close-to-close return ≤ −{e['crash_threshold_pct']}%.
- **Episode:** crash days at most {e['merge_gap_days']} trading days apart are merged. Day 0 is the first crash day.
- **Base:** close on day −1 = 100. **Depth:** lowest close in days 0…{e['window_after']}.
  **Recovery:** first close at or above the day −1 level after the trough, searched up to the last bar.
- **FX:** local currency per USD (Yahoo `KRW=X`, `TRY=X`), taken as the last quote on or before each equity date.
  Up means the local currency is weaker. The FX close time differs from the equity close, so day-0 moves are approximate.
- **Volume ×20d:** day-0 volume divided by the mean of the previous 20 sessions. It is blank where the vendor's volume units change.
- **Circuit breakers** are not used. Daily OHLCV has no halt log, and I have not verified the official trigger
  rules of the exchanges, so I don't apply them.

## Threshold choice
{threshold_section(o['distribution'], s)}

The chosen threshold sits near the 1st percentile for both indices (row above), so a "crash" means
roughly the same rarity in both markets, even though BIST is quoted in a high-inflation currency.
Sensitivity: the number of episodes for other thresholds and merge gaps.

{md_table(sens)}

## Candidate dates checked against prices
Your list was treated as hypotheses to test. "Confirmed" means the rule above flags a crash day on that date or in that month.

{md_table(cand_tbl)}

## Episodes (all, 2019 – last bar)
{md_table(ep_tbl)}

Many 2026 Korean episodes have overlapping windows ("overlaps next" = yes). For these, depth and recovery mix several shocks
and should not be read as the effect of a single event.

## Control periods
{md_table(pd.DataFrame(ctrl_rows))}

## Shock labels (interpretation from measurable features)
Several labels can apply to one episode. The primary label is *global* if the S&P 500 fell ≥ {c['global_spx_prev_drop_pct']}% in the US session
before day 0 or the session dated day 0. Otherwise it is *sector* if the chip stocks ({', '.join(c['sector_proxies']['KR'])}) fell ≥ {c['sector_excess_pp']} pp more
than their {c['sector_beta_window']}-day beta to KOSPI implies, or the SOX underperformed the S&P 500 by ≥ {c['sector_sox_prev_drop_pct']} pp the session before.
Otherwise it is *country-specific*: prices alone cannot tell a geopolitical shock from a domestic political or policy shock.
Extra tags: *currency stress* = local currency weakened ≥ {c['local_fx_move_pct']}% on day 0.
*Liquidity* = volume ≥ {c['liquidity_rel_volume']}× its 20-day mean and back to the day −1 level within {c['liquidity_recovery_days']} trading days.
No sector series is loaded for Turkey, so Turkish episodes can only be *global* or *country-specific*.

{md_table(feat_tbl)}

## Data-quality flags on the two indices
{md_table(fl_idx[['ticker', 'date', 'close', 'volume', 'flag']])}

Missing bars are not filled. The vendor has no `^KS11` bar for 2026-11-19, and the `XU100.IS` bar for 2026-11-19 is empty.

## Limitations
- For TRY, "FX max weaker" includes the currency's steady inflation-driven depreciation, not only crisis stress.
- There are few episodes, and the 2026 Korean ones overlap. The results describe what happened; they don't establish causes.
- The threshold and merge gap are choices (see the sensitivity table). Episode counts and day-0 dates change with them.
- The labels are rule-based interpretations, not reported causes.
- Charts: `reports/figures/` (open the HTML files in a browser).
"""
    (REPORTS / "event_study.md").write_text(md, encoding="utf-8")
    print(f"episodes: {len(ep)}  figures: {len(figs)}  report: reports/event_study.md")


if __name__ == "__main__":
    main()
