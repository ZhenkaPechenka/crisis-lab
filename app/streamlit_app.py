"""crisis-lab: Streamlit app.

Public (demo) deployment reads only precomputed files in data/demo/ (no raw vendor prices, synthetic portfolio,
anonymized funds). An uploaded CSV is analysed in memory with prices downloaded from Yahoo at that moment.
Private mode (CRISISLAB_MODE=private, local only) reads data/private/out/ and shows amounts.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st

from crisislab import charts
from crisislab.config import load_settings

st.set_page_config(page_title="crisis-lab", layout="wide")
S = load_settings()
DEMO = S.path("demo_dir")
DISCLAIMER = ("Analytics and education only, not investment advice. No buy/sell signals. "
              "Historical patterns and stress tests do not predict future losses.")


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(DEMO / name)


def pct(x, nd=1):
    return "" if pd.isna(x) else f"{100 * x:+.{nd}f}%"


st.title("crisis-lab")
st.caption("Equity-market crises in Korea and Turkey (2026) · fund flows · portfolio stress tests · "
           f"mode: **{S.mode}**" + (" (synthetic portfolio, % only)" if S.mode == "demo" else ""))
st.info(DISCLAIMER)

tabs = st.tabs(["Crises", "After a crash day", "Turkey: funds", "Portfolio", "Stress & risk class", "Alerts",
                "Stock screener"])

# ------------------------------------------------------------------ 1. crises
with tabs[0]:
    ep, paths = load("episodes.parquet"), load("event_paths.parquet")
    e = S.raw["episodes"]
    st.subheader("Crash episodes, defined by a rule")
    st.write(f"A **crash day** is an index close-to-close return ≤ −{e['crash_threshold_pct']}%. Crash days at most "
             f"{e['merge_gap_days']} trading days apart form one episode, and day 0 is the first of them. Paths are "
             "rebased to the close on day −1 = 100. Threshold choice and sensitivity: `reports/event_study.md`.")
    country = st.radio("Market", ["KR", "TR"], format_func={"KR": "KOSPI (Korea)", "TR": "BIST 100 (Turkey)"}.get,
                       horizontal=True)
    sub = ep[ep["country"] == country].sort_values("day0")
    ids = sub["episode_id"].tolist()
    # default: the episodes that contain the dates listed as candidates in config.yaml (checked in the event study)
    cand = S.raw["episodes"]["candidates"].get(country, [])
    hits = sub[[any(str(pd.Timestamp(d0).date()) <= (c if len(c) > 7 else c + "-31") and
                    (c if len(c) > 7 else c + "-01") <= str(pd.Timestamp(last).date()) for c in cand)
                for d0, last in zip(sub["day0"], sub["last_crash_day"])]]
    default = hits["episode_id"].tolist()[:4] or [i for i in ids if i.startswith(f"{country}-2026")][:4]
    pick = st.multiselect("Highlight up to 4 episodes (the others stay gray)", ids, default=default, max_selections=4)
    p = paths[paths["country"] == country]
    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.overlay(p, pick, title="Index, day −1 = 100"), width="stretch")
    c2.plotly_chart(charts.overlay(p, pick, value="fx_level", title="Local currency per USD (up = weaker)",
                                   ytitle="day −1 = 100"), width="stretch")
    view = pd.DataFrame({
        "episode": sub["episode_id"], "crash days": sub["n_crash_days"], "day 0": sub["day0_ret"].map(pct),
        "depth ≤60d": sub["depth"].map(pct), "days to trough": sub["days_to_trough"],
        "days to recover": sub["days_to_recovery"].map(lambda v: "not recovered" if pd.isna(v) else int(v)),
        "overlaps next": sub["overlaps_next"].map({True: "yes", False: ""}),
        "FX day 0": sub["fx_change_day0"].map(pct), "labels (interpretation)": sub["labels"]})
    st.dataframe(view, hide_index=True, width="stretch")
    st.caption("Labels come from measurable rules (S&P 500 and SOX in the adjacent US session, chip stocks beyond "
               "their beta, FX, volume). Prices cannot tell a geopolitical shock from a domestic one, so both count "
               "as 'country-specific'. Overlapping windows mix several shocks.")

# ------------------------------------------------------------------ 2. after a crash day
with tabs[1]:
    t = load("after_crash.parquet")
    st.subheader("What did the index do 1, 5 and 20 days after a crash day?")
    st.write("This replaces the planned retail-flow study: investor-group data from KRX is not available. "
             "Crash days are resampled by episode (cluster bootstrap), and the baseline uses a moving-block "
             "bootstrap. The result is descriptive: it is not a trading rule and does not show causality.")
    st.plotly_chart(charts.after_crash_fig(t), width="stretch")
    show = t.assign(**{"mean": t["mean"].map(lambda v: pct(v, 2)),
                       "95% CI": [f"{pct(l, 2)} … {pct(h, 2)}" if ok else "too few episodes"
                                  for l, h, ok in zip(t.ci_low, t.ci_high, t.ci_meaningful)],
                       "excess vs all days": t["excess_vs_all"].map(lambda v: pct(v, 2))})
    st.dataframe(show[["country", "sample", "horizon", "n_days", "n_episodes", "mean", "95% CI", "excess vs all days"]],
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ 3. Turkey funds
with tabs[2]:
    st.subheader("Turkish funds (TEFAS export, data end 2026-08-21)")
    ov = load("tefas_overview.parquet")
    st.write("Change in fund assets = **price effect** + **net flow**. The split is exact: assets equal shares × price.")
    st.dataframe(ov.assign(**{c: (ov[c] / 1e9).round(1) for c in ["start_value", "end_value", "cum_flow", "cum_price"]})
                 .rename(columns={"start_value": "start, bn TL", "end_value": "end, bn TL",
                                  "cum_flow": "net flows, bn TL", "cum_price": "price effect, bn TL"}),
                 hide_index=True, width="stretch")
    eps_files = sorted(DEMO.glob("tefas_episode_*.parquet"))
    if eps_files:
        path = pd.read_parquet(eps_files[-1])
        day0 = eps_files[-1].stem.split("_")[-1]
        big = (path[path["k"] == -1].sort_values("base_value", ascending=False)
               .query("base_value >= @S.raw['tefas']['min_category_value_tl']"))
        options = [f"{c} ({f})" for c, f in zip(big["category"], big["fund_type"])]
        chosen = st.multiselect("Categories (up to 4)", options, default=options[:4], max_selections=4)
        pairs = [(o.rsplit(" (", 1)[0], o.rsplit(" (", 1)[1][:-1]) for o in chosen]
        st.plotly_chart(charts.tefas_flows_fig(path, pairs, day0), width="stretch")
    fl = load("tefas_flags.parquet")
    st.subheader("Screening flags (outliers to look into, not a fraud verdict)")
    st.write("Each flag is a single measurable rule; the thresholds are in `config.yaml` → `tefas.flags`. "
             "Funds are anonymized in this public version.")
    flag_cols = [c for c in fl.columns if c.startswith("flag_")]
    st.dataframe(pd.DataFrame({"flag": [c[5:] for c in flag_cols], "funds flagged": [int(fl[c].sum()) for c in flag_cols]}),
                 hide_index=True)
    st.dataframe(fl[fl["n_flags"] >= 2][["fund_code", "fund_type", "category", "n_flags", *flag_cols]],
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ 4-5. portfolio + stress
def portfolio_results() -> dict | None:
    """Uploaded portfolio (analysed live) if present, else private results (local) or the demo files."""
    up = st.session_state.get("uploaded_result")
    if up is not None:
        return up
    if S.mode == "private" and (S.path("private_dir") / "out" / "holdings.parquet").exists():
        o = S.path("private_dir") / "out"
        rs = pd.read_parquet(o / "risk_score.parquet")
        return {"holdings": pd.read_parquet(o / "holdings.parquet"), "betas": pd.read_parquet(o / "betas.parquet"),
                "totals": pd.read_parquet(o / "stress.parquet"), "breakdown": rs,
                "score": float(rs["total"].iloc[0]), "level": rs["level"].iloc[0], "source": "data/private"}
    rs = load("portfolio_risk_score.parquet")
    return {"holdings": load("portfolio_holdings.parquet"), "betas": load("portfolio_betas.parquet"),
            "totals": load("portfolio_stress.parquet"), "breakdown": rs, "score": float(rs["total"].iloc[0]),
            "level": rs["level"].iloc[0], "source": "synthetic demo portfolio"}


@st.cache_data(show_spinner="Downloading prices from Yahoo and running the analysis…")
def analyze_upload(raw: bytes) -> dict:
    from crisislab import pipeline
    from crisislab import portfolio as pfm

    df = pfm.load_csv(io.BytesIO(raw))
    r = pipeline.analyze(S, live=True, portfolio=df)
    h = r["holdings"].drop(columns=[c for c in ("quantity", "value", "price_local") if c in r["holdings"]])
    return {"holdings": h, "betas": r["betas"], "totals": r["totals"], "breakdown": r["breakdown"],
            "score": r["score"], "level": r["level"], "source": "uploaded file", "issues": r["pf"]}


with tabs[3]:
    st.subheader("Portfolio")
    st.write("Upload a CSV with the columns `ticker, quantity, entry_price, currency, entry_date`. Use Yahoo symbols, "
             "for example AAPL, 005930.KS, THYAO.IS. The file is analysed in memory: prices are downloaded from Yahoo, "
             "and results are shown in % only. **Do not upload real holdings to a public deployment.**")
    f = st.file_uploader("Portfolio CSV", type="csv")
    if f is not None:
        from crisislab import portfolio as pfm

        raw = f.getvalue()
        try:
            checked = pfm.validate(pfm.load_csv(io.BytesIO(raw)))
            st.dataframe(checked, hide_index=True, width="stretch")
            if st.button("Analyse this portfolio"):
                st.session_state["uploaded_result"] = analyze_upload(raw)
        except ValueError as e:
            st.error(str(e))
    if st.session_state.get("uploaded_result") is not None and st.button("Back to the demo portfolio"):
        st.session_state["uploaded_result"] = None
    r = portfolio_results()
    st.caption(f"Showing: {r['source']}")
    h = r["holdings"]
    c1, c2 = st.columns([2, 1])
    c1.dataframe(h.assign(weight=h["weight"].map(lambda v: "" if pd.isna(v) else f"{100 * v:.1f}%")),
                 hide_index=True, width="stretch")
    w = h.dropna(subset=["weight"])
    c2.write("**By country**")
    c2.dataframe(w.groupby("country")["weight"].sum().map(lambda v: f"{100 * v:.0f}%"))
    c2.write("**By currency**")
    c2.dataframe(w.groupby("currency")["weight"].sum().map(lambda v: f"{100 * v:.0f}%"))
    st.write("**Betas** (weekly returns, single-factor; 'reliable' = enough observations and R² ≥ threshold)")
    st.dataframe(r["betas"], hide_index=True, width="stretch")

with tabs[4]:
    r = portfolio_results()
    st.subheader(f"Risk class: {r['level']} ({r['score']:.0f}/100)")
    st.caption(f"Portfolio: {r['source']}. The class depends on the anchors and weights in config.yaml → risk_score.")
    br = r["breakdown"]
    import plotly.express as px

    bs = br.sort_values("points")
    fig = px.bar(bs, x="points", y="component", orientation="h", color_discrete_sequence=[charts.SERIES[0]],
                 labels={"points": "points (sub-score × weight)", "component": ""})
    fig.update_layout(paper_bgcolor=charts.SURFACE, plot_bgcolor=charts.SURFACE, height=320,
                      margin=dict(l=8, r=8, t=8, b=8))
    fig.update_xaxes(gridcolor=charts.GRID)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(br[["component", "value", "low (0 pts)", "high (100 pts)", "sub_score", "weight", "points"]]
                 .sort_values("points", ascending=False).round(3), hide_index=True, width="stretch")
    tt = r["totals"].assign(**{"portfolio return": r["totals"]["return"].map(pct)})
    st.write("**Stress tests** (hypothetical: beta × shock with exact FX; historical: today's holdings replayed over "
             "each confirmed episode). Linear betas understate crisis losses.")
    st.dataframe(tt.drop(columns="return").sort_values("portfolio return"), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 6. alerts
with tabs[5]:
    a, wcfg = S.raw["alerts"], S.raw["watch"]
    lim = a["concentration_limits"]
    st.subheader("Telegram alerts")
    st.write("The bot runs separately: locally, on a VPS or in a scheduled job, never on Streamlit Cloud. "
             "It answers allowed chat ids only." + (" This public page shows the rules only." if S.mode == "demo" else ""))
    st.markdown(f"""
**Portfolio**
- ≥ {a['portfolio_drawdown_pct']}% below its {a['drawdown_window_days']}-day high
- risk class change
- concentration: position > {100 * lim['position']:.0f}%, country > {100 * lim['country']:.0f}%, non-{S.raw['portfolio']['base_currency']} > {100 * lim['foreign_currency']:.0f}%

**Watchlist** (any Yahoo ticker, stocks or crypto, managed with `/watch` and `/unwatch`)
- sharp move vs previous close: ±{wcfg['move_pct']['default']:g}% (crypto ±{wcfg['move_pct']['crypto']:g}%), or a custom threshold
- new {' / '.join(map(str, wcfg['breakout_days']))}-day high or low
- `/price` and `/chart` (price vs S&P 500 with volume)

The same alert is sent at most once per {a['cooldown_hours']} h. Messages show percentages; amounts only in private mode.
""")

# ------------------------------------------------------------------ 7. stock screener
with tabs[6]:
    from crisislab import screener as SC
    sc = S.raw["screener"]
    st.subheader("Stock screener: world markets without China, Russia and Africa")
    st.write("Yahoo's equity screener, one query per market; companies are also excluded by reporting currency and "
             "profile country, secondary listings and duplicates are removed, and market cap is converted to USD. "
             "Free fundamentals have gaps and mix-ups: the **check** column says why a row deserves a second look. "
             "A screen lists companies that match numbers; it is not a recommendation.")
    d = SC.Filters.defaults(S)

    def opt(label, value, key, help=None):
        on = st.checkbox(label, value=value is not None, key=f"on_{key}", help=help)
        return st.number_input(label, value=float(value if value is not None else 0.0), key=key,
                               label_visibility="collapsed", disabled=not on) if on else None

    c = st.columns(4)
    with c[0]:
        pe_max = opt("P/E at most", d.pe_max, "pe_max")
        pe_min = opt("P/E at least", d.pe_min, "pe_min", "0 removes loss-making companies")
    with c[1]:
        dy = opt("Dividend yield at least, %", d.dividend_yield_min, "dy", "forward dividend yield")
        roe = opt("ROE at least, %", d.roe_min, "roe")
    with c[2]:
        ev = opt("EV / EBITDA at most", d.ev_ebitda_max, "ev")
        nd = opt("Net debt / EBITDA at most", d.net_debt_ebitda_max, "nd")
    with c[3]:
        rg = opt("Revenue growth at least, %", d.revenue_growth_min, "rg", "last twelve months vs the year before")
        cap = st.number_input("Market cap at least, USD bn", value=d.min_market_cap_usd / 1e9, min_value=0.1, step=0.5)
    regions = SC.allowed_regions(S)
    c2 = st.columns([2, 2, 1])
    pick_regions = c2[0].multiselect("Markets (empty = all allowed)", regions,
                                     help=f"left out: {', '.join(sc['exclude_regions'])} (China, Hong Kong, Russia, "
                                          "South Africa, Egypt)")
    pick_sectors = c2[1].multiselect("Sectors (empty = all)", SC.sectors())
    top = c2[2].number_input("Rows with news and profile", 5, 150, int(sc["enrich_top"]), step=5)
    f = SC.Filters(pe_min, pe_max, dy, ev, roe, nd, rg, cap * 1e9, tuple(pick_regions) or None, tuple(pick_sectors) or None)
    run_it = st.button("Run the screen", type="primary")
    if run_it:
        bar = st.progress(0.0, text="Querying markets...")
        try:
            df, when = SC.cached_run(f, S, refresh=False, progress=lambda x: bar.progress(x, text="Querying markets..."))
            bar.progress(1.0, text="Fetching company profiles and news...")
            st.session_state["screen"] = (f, df, SC.enrich(df, S, top=int(top)), when)
        except Exception as e:  # noqa: BLE001
            st.error(f"The screen could not run: {e}")
        bar.empty()
    if "screen" in st.session_state:
        f0, df, rich, when = st.session_state["screen"]
        if f0 != f:
            st.caption("Filters changed since the last run: press the button to update.")
        st.write(f"**{len(df)} companies** matched ({when:%Y-%m-%d %H:%M}); the {len(rich)} largest with profile and news "
                 "are shown (rows from excluded countries removed).")
        if len(rich):
            show = rich.assign(market_cap_usd_bn=(rich["market_cap_usd"] / 1e9).round(1))
            cols = ["symbol", "name", "country", "sector", "market_cap_usd_bn", "pe", "dividend_yield", "enterpriseToEbitda",
                    "ebitdaMargins", "returnOnEquity", "debtToEquity", "revenueGrowth", "payoutRatio", "change_52w",
                    "news_recent", "news_risk_words", "news_positive_words", "check"]
            st.dataframe(show[[c for c in cols if c in show]].round(2).astype(object).where(
                             show[[c for c in cols if c in show]].notna(), ""), hide_index=True, width="stretch",
                         column_config={"market_cap_usd_bn": "mkt cap, USD bn", "enterpriseToEbitda": "EV/EBITDA",
                                        "ebitdaMargins": "EBITDA margin %", "returnOnEquity": "ROE %",
                                        "debtToEquity": "debt/equity %", "revenueGrowth": "revenue growth %",
                                        "payoutRatio": "payout %", "change_52w": "52w change %",
                                        "dividend_yield": "dividend yield %",
                                        "news_recent": f"news, last {sc['news_days']} days (max ~10)"})
            st.markdown("**Latest headline per company**")
            st.caption("Yahoo's news feed for a ticker also carries market and peer stories, so a headline is not "
                       "always about the company itself.")
            for r in rich.dropna(subset=["latest_headline"]).itertuples():
                flag = f" — words: {r.news_risk_words}" if r.news_risk_words else ""
                link = f"[{r.latest_headline}]({r.latest_url})" if r.latest_url else r.latest_headline
                st.markdown(f"- **{r.symbol}** {r.latest_date} · {r.latest_source or ''}: {link}{flag}")
            st.download_button("Download the full result (CSV)", df.to_csv(index=False), file_name="screen.csv")
        st.caption("News flags count words such as " + ", ".join(sc["news_flags"]["risk"][:6]) + " in recent headlines: "
                   "a reason to read, not a verdict.")
