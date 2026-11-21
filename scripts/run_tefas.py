"""Stage 4D: Turkish funds around the 2026 BIST episodes + fund screening flags.

Inputs: data/processed/tefas/*.parquet (scripts/build_tefas.py), data/demo/prices.parquet, data/demo/episodes.parquet.
Outputs: reports/tefas_funds.md, reports/figures/tefas_*.html, data/demo/tefas_*.parquet (aggregates + flag metrics).
Usage: python scripts/run_tefas.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from crisislab import charts, tefas
from crisislab.config import load_settings

FIG = ROOT / "reports" / "figures"


def pct(x, nd=2):
    return "" if pd.isna(x) else f"{100 * x:+.{nd}f}%"


def bn(x):
    return "" if pd.isna(x) else f"{x / 1e9:,.1f}"


def table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |"
                            for r in df.itertuples(index=False))


def main() -> None:
    s = load_settings()
    t = s.raw["tefas"]
    con = tefas.connect(s)
    demo = s.path("demo_dir")

    # ---- coverage and cleaning
    cov = con.execute("SELECT COALESCE(flag, 'kept') AS status, COUNT(*) AS rows FROM tefas_snap_flagged "
                      "GROUP BY 1 ORDER BY 2 DESC").df()
    sus = con.execute("SELECT COUNT(*) FILTER (WHERE flow_suspect) AS suspect, COUNT(*) AS n, "
                      "COUNT(DISTINCT fund_code) AS funds, COUNT(DISTINCT date) AS dates, "
                      "MIN(date) AS first, MAX(date) AS last FROM tefas_daily").df().iloc[0]
    sus["first"], sus["last"] = pd.Timestamp(sus["first"]).date(), pd.Timestamp(sus["last"]).date()

    # ---- market overview by fund type
    overview = con.execute("""
        WITH b AS (SELECT MIN(date) d0, MAX(date) d1 FROM tefas_category_daily)
        SELECT fund_type,
               SUM(value) FILTER (WHERE date = (SELECT d0 FROM b)) AS start_value,
               SUM(value) FILTER (WHERE date = (SELECT d1 FROM b)) AS end_value,
               SUM(net_flow) AS cum_flow, SUM(price_effect) AS cum_price
        FROM tefas_category_daily GROUP BY 1 ORDER BY end_value DESC NULLS LAST""").df()
    overview.to_parquet(demo / "tefas_overview.parquet", index=False)
    ov = pd.DataFrame({"fund type": overview["fund_type"], "assets start, bn TL": overview["start_value"].map(bn),
                       "assets end, bn TL": overview["end_value"].map(bn),
                       "net flows, bn TL": overview["cum_flow"].map(bn),
                       "price effect, bn TL": overview["cum_price"].map(bn)})

    # ---- episodes inside the flow period
    eps = pd.read_parquet(demo / "episodes.parquet")
    eps = eps[(eps["country"] == "TR")]
    lo, hi = pd.Timestamp(t["flow_period"][0]), pd.Timestamp(t["flow_period"][1])
    inside = eps[(pd.to_datetime(eps["day0"]) >= lo) & (pd.to_datetime(eps["day0"]) <= hi)]
    outside = eps[pd.to_datetime(eps["day0"]).dt.year == 2026].loc[lambda d: ~d["episode_id"].isin(inside["episode_id"])]
    ep_sections = []
    for _, e in inside.iterrows():
        day0 = str(pd.Timestamp(e["day0"]).date())
        path, first = tefas.episode_flows(con, s, day0)
        path.to_parquet(demo / f"tefas_episode_{day0}.parquet", index=False)
        first = first[first["base_value"] >= t["min_category_value_tl"]]
        ft = pd.DataFrame({
            "category": first["category"], "type": first["fund_type"],
            "assets day −1, bn TL": first["base_value"].map(bn),
            f"first day cum. flow ≤ −{t['outflow_alert_pct']}%": first["first_k_outflow"].map(
                lambda v: "never" if pd.isna(v) else f"day {int(v)}"),
            "lowest cum. flow": first["min_cum_flow_pct"].map(pct),
            f"cum. flow at day {t['episode_window'][1]}": first["cum_flow_pct_end"].map(pct),
            f"cum. price effect at day {t['episode_window'][1]}": first["cum_price_pct_end"].map(pct),
        })
        # figure: cumulative flows of the four largest YAT categories
        top = first[first["fund_type"] == "YAT"].sort_values("base_value", ascending=False).head(4)
        fig = charts.tefas_flows_fig(path, list(zip(top["category"], top["fund_type"])), day0)
        FIG.mkdir(parents=True, exist_ok=True)
        fig.write_html(FIG / f"tefas_flows_{day0}.html", include_plotlyjs="cdn")
        ep_sections.append(f"### {e['episode_id']} (BIST 100 day 0: {pct(e['day0_ret'], 1)})\n"
                           f"Categories with at least {t['min_category_value_tl'] / 1e9:.0f} bn TL on day −1. "
                           f"Chart: `reports/figures/tefas_flows_{day0}.html`.\n\n{table(ft)}")

    # ---- flows vs index, daily, equity categories
    cats = "', '".join(t["equity_categories"])
    fx = con.execute(f"""SELECT date, SUM(net_flow) / SUM(prev_value) AS equity_flow_pct
                         FROM tefas_daily WHERE fund_type = 'YAT' AND category IN ('{cats}') AND net_flow IS NOT NULL
                         GROUP BY date ORDER BY date""").df()
    px = pd.read_parquet(demo / "prices.parquet")
    xu = px[px["ticker"] == "XU100.IS"].set_index("date")["close"].sort_index()
    xu = xu[xu > 0].pct_change().rename("xu100_ret").reset_index()
    m = fx.assign(date=pd.to_datetime(fx["date"])).merge(xu, on="date", how="inner").sort_values("date")
    m["xu100_ret_prev"] = m["xu100_ret"].shift(1)
    rows = []
    for label, col in [("same day", "xu100_ret"), ("index return the day before", "xu100_ret_prev")]:
        d = m[["equity_flow_pct", col]].dropna()
        rows.append({"pair": f"equity-fund net flow vs {label}", "n days": len(d),
                     "Spearman": f"{d['equity_flow_pct'].rank().corr(d[col].rank()):.2f}",  # Pearson on ranks
                     "Pearson": f"{d['equity_flow_pct'].corr(d[col]):.2f}"})
    corr_tbl = pd.DataFrame(rows)

    # ---- screening flags
    fl = tefas.flags(con, s)
    keep = ["fund_code", "fund_type", "category", "n_flags", *[c for c in fl.columns if c.startswith("flag_")],
            "n_obs", "share_up", "autocorr_1", "mean_to_vol", "pct_share_up", "pct_mean_to_vol",
            "max_class", "max_class_pct", "typical_class", "illiquid_pct", "value_growth",
            "flow_share_of_growth", "investor_growth", "start_value", "end_value"]
    s.path("processed_dir").mkdir(parents=True, exist_ok=True)
    fl[keep].to_parquet(s.path("processed_dir") / "tefas_flags_full.parquet", index=False)  # local only
    if t.get("anonymize_public", True):
        # stable anonymous ids: order by number of flags, then fund size
        order = fl.sort_values(["n_flags", "end_value"], ascending=[False, False])["fund_code"].tolist()
        anon = {code: f"F-{i:04d}" for i, code in enumerate(order, start=1)}
        fl = fl.assign(fund_code=fl["fund_code"].map(anon))
    fl[keep].to_parquet(demo / "tefas_flags.parquet", index=False)
    f = s.raw["tefas"]["flags"]
    flag_cols = [c for c in fl.columns if c.startswith("flag_")]
    data_cov = {
        "flag_smooth_returns": fl["pct_share_up"].notna().sum(),
        "flag_autocorrelation": fl["autocorr_1"].notna().sum(),
        "flag_outlier_return_to_risk": fl["pct_mean_to_vol"].notna().sum(),
        "flag_concentration": fl["max_class_pct"].notna().sum(),
        "flag_illiquid_assets": fl["max_class_pct"].notna().sum(),
        "flag_inflow_driven_growth": fl["start_value"].notna().sum(),
        "flag_investor_surge": fl["start_investors"].notna().sum(),
    }
    rules = {
        "flag_smooth_returns": f"share of up days in the top {100 * (1 - f['smooth_peer_pctile']):.0f}% of its category and ≥ {100 * f['smooth_min_share_up']:.0f}% (cash-like funds exempt)",
        "flag_autocorrelation": f"lag-1 autocorrelation of daily returns ≥ {f['autocorr_min']}",
        "flag_outlier_return_to_risk": f"mean / st.dev. of daily returns in the top {100 * (1 - f['sharpe_peer_pctile']):.0f}% of its category (cash-like funds exempt)",
        "flag_concentration": f"≥ {f['concentration_max_class_pct']}% in one asset class that is illiquid or not the category's typical class (cash-like funds exempt)",
        "flag_illiquid_assets": f"≥ {f['illiquid_min_pct']}% in {', '.join(f['illiquid_classes'])}",
        "flag_inflow_driven_growth": f"assets ≥ {1 + f['inflow_min_growth']:.0f}× over the flow period, start ≥ {f['inflow_min_start_aum_tl'] / 1e6:.0f} mn TL, ≥ {100 * f['inflow_min_flow_share']:.0f}% of the increase from net flows",
        "flag_investor_surge": f"investors ×{f['investor_growth_min']:.0f} or more, starting from ≥ {f['investor_min_start']}",
    }
    rule_tbl = pd.DataFrame({"flag": list(rules), "what it measures": [tefas.FLAG_TEXT[k] for k in rules],
                             "rule": list(rules.values()), "funds with data": [data_cov[k] for k in rules],
                             "funds flagged": [int(fl[k].sum()) for k in rules]})
    dist = fl["n_flags"].value_counts().sort_index().rename_axis("flags").reset_index(name="funds")
    worst = fl[fl["n_flags"] >= 3]
    worst_tbl = pd.DataFrame({
        "fund": worst["fund_code"], "type": worst["fund_type"], "category": worst["category"],
        "flags": worst[flag_cols].apply(lambda r: "; ".join(tefas.FLAG_TEXT[c] for c in flag_cols if r[c]), axis=1),
        "share up days": worst["share_up"].map(lambda v: "" if pd.isna(v) else f"{100 * v:.0f}%"),
        "autocorr": worst["autocorr_1"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}"),
        "assets growth": worst["value_growth"].map(lambda v: pct(v, 0)),
        "from flows": worst["flow_share_of_growth"].map(lambda v: "" if pd.isna(v) else f"{100 * v:.0f}%"),
        "top class": worst.apply(lambda r: "" if pd.isna(r["max_class_pct"]) else f"{r['max_class']} {r['max_class_pct']:.0f}%", axis=1),
    })
    nc = pd.DataFrame({"requested flag": list(tefas.NOT_COMPUTABLE), "status": list(tefas.NOT_COMPUTABLE.values())})

    out_eps = ", ".join(f"{r.episode_id}" for r in outside.itertuples()) or "none"
    cash, cl = f["cash_like_exempt_pct"], ", ".join(f["cash_like_classes"])
    anon_note = (" (fund codes are replaced by anonymous ids in the public version; the local run keeps the full list "
                 "in `data/processed/tefas_flags_full.parquet`. Check the prospectus and KAP disclosures before drawing "
                 "any conclusion):") if t.get("anonymize_public", True) else \
        " (codes as listed on TEFAS; check the prospectus and KAP disclosures before drawing conclusions):"
    md = f"""# Turkish funds (TEFAS) around the 2026 crashes, and fund screening flags

*Generated by `scripts/run_tefas.py` from a manual TEFAS export (`data/raw/TEFAS/`, not committed).
Analytics, not investment advice. The screening flags are statistical outliers to look into. They are **not**
evidence of fraud, and no fund is labelled a "pyramid".*

## Data
- Usable daily fund snapshots: {sus['funds']:,} funds, {sus['dates']} reporting days, {sus['first']} – {sus['last']}.
- The export has assets, shares and investor counts only from February 2026, and it **ends {sus['last']}**.
  So the 2026 TEFAS window covers no BIST episodes after that date ({out_eps}).
- Rows removed with a stated reason:

{table(cov)}

- Share-count glitches: {sus['suspect']:,} fund-days with a net flow above {100 * t['glitch_jump']:.0f}% of assets that the next
  snapshot offsets by at least {100 * t['glitch_offset']:.0f}% of its TL amount (shares jump, then come back). Their flows are excluded,
  and the funds stay in.

## Price vs flow decomposition
For every fund and every pair of consecutive snapshots:
Δ(shares·price) = shares₍t−1₎·Δprice (**price effect**) + Δshares·price₍t₎ (**net flow** = subscriptions − redemptions).
Reported assets equal shares × price within 1% on every kept row, so the split is exact.

### {sus['first']} – {sus['last']}, by fund type (bn TL)
{table(ov)}

YAT = securities investment funds, EMK = pension funds, GSYF = venture capital, GYF = real estate, BYF = ETFs.

## Fund flows around the BIST crash days
{chr(10).join(ep_sections) if ep_sections else "No BIST episode falls inside the TEFAS flow period."}

Cumulative flows start on day 0. For a category, "first day" is when its net outflow first reached
{t['outflow_alert_pct']}% of its day −1 assets. Turkish fund orders settle with a lag of one or more days
(`buy_valor`/`sell_valor` in the export), so day-0 flows partly reflect earlier orders.

## Do equity-fund flows move with the index?
Daily net flow of equity funds ({', '.join(t['equity_categories'])}, YAT) as % of their assets, against BIST 100 returns:

{table(corr_tbl)}

A correlation is not causation. Flows and returns also share common drivers such as rates, the currency and news.

## Screening flags
Each flag is a single measurable rule, and the thresholds are in `config.yaml` → `tefas.flags`.
Peer comparisons are made within the fund's own category.

{table(rule_tbl)}

**Funds by number of flags**

{table(dist)}

**Funds with 3 or more flags**{anon_note}

{table(worst_tbl)}

**Requested flags that these data cannot measure**

{table(nc)}

## Limitations
- The concentration flags use only allocation rows whose asset classes add up to 90–110%. Many rows in the export
  cover only part of the portfolio, especially for venture and real-estate funds, so their concentration is often unknown.
- Smooth returns are normal for money-market and deposit-like funds. Funds with ≥ {cash}% in {cl} are therefore exempt from the
  smoothness, return-to-risk and concentration flags. Funds whose allocation is unknown are not exempt.
- New funds grow mostly from inflows by construction. The inflow flag therefore requires a minimum starting size.
- Not covered: the regulatory chronology (the plan requires verified sources with links, and none have been collected yet)
  and the stock-level link to BIST constituents (only THYAO.IS and GARAN.IS are loaded).
"""
    (ROOT / "reports" / "tefas_funds.md").write_text(md, encoding="utf-8")
    print(md[:3000])


if __name__ == "__main__":
    main()
