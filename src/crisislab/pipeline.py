"""Portfolio analysis pipeline shared by the report script, the Telegram bot and the app.

analyze() = load portfolio -> validate -> prices -> holdings -> betas -> stress tests -> metrics -> risk class.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import portfolio as pfm
from . import risk, scenarios
from .config import ROOT, Settings
from .events import prepare


def load_portfolio(s: Settings) -> tuple[pd.DataFrame, str]:
    if s.mode == "demo":
        return pfm.load_csv(s.portfolio_path), str(s.portfolio_path.relative_to(ROOT))
    priv = s.path("private_dir")
    for name in ("ibkr_flex.xml", "ibkr_flex.csv"):
        if (priv / name).exists():
            cfg = s.raw["portfolio"]["ibkr"]
            raw = pfm.load_ibkr_flex(priv / name, cfg)
            from .data.market import fetch_ticker

            def has_data(t: str) -> bool:
                try:
                    return not fetch_ticker(t, s.raw["data"]["start"]).empty
                except Exception:  # noqa: BLE001 - "no data" is an answer here
                    return False

            ov_path = ROOT / cfg["override_file"]
            overrides = dict(pd.read_csv(ov_path).values) if ov_path.exists() else {}
            res = pfm.resolve_tickers(raw, cfg, has_data, overrides)
            res["ticker"] = res["ticker"].fillna(res["ibkr_symbol"] + "?")
            return res[["ticker", "quantity", "entry_price", "currency", "entry_date", "issues"]], name
    return pfm.load_csv(s.portfolio_path), str(s.portfolio_path.relative_to(ROOT))


def support_tickers(s: Settings, currencies: list[str]) -> list[str]:
    pc = s.raw["portfolio"]
    base = pc["base_currency"]
    return ([*pc["home_index"].values(), pc["market_factor"]] + [t["index"] for t in pc["sector_tags"].values()]
            + [risk.fx_ticker(c) for c in sorted(set(currencies) - {base})])


def complete_after(ticker: str, s: Settings, now: datetime | None = None) -> pd.Timestamp:
    """First bar date that may still be incomplete for this ticker ("fetched_on" in the price table).

    Today's bar counts as complete once the market's configured close time (UTC) has passed.
    """
    now = now or datetime.now(timezone.utc)
    closes = s.raw["alerts"]["market_close_utc"]
    suffix_country = s.raw["portfolio"]["ticker_suffix_country"]
    country = next((c for suf, c in sorted(suffix_country.items(), key=lambda kv: -len(kv[0]))
                    if suf and ticker.endswith(suf)), None)
    key = {"^KS11": "KR", "XU100.IS": "TR"}.get(ticker) or country or ("FX" if ticker.endswith("=X") else "US")
    hh, mm = map(int, closes.get(key, closes["US"]).split(":"))
    today = now.date()
    return pd.Timestamp(today + timedelta(days=1) if now.time() >= time(hh, mm) else today)


def prices_for(s: Settings, tickers: list[str], live: bool = False, now: datetime | None = None) -> Path:
    """Price file for the analysis.

    demo, not live: the committed data/demo/prices.parquet.
    private or live: committed prices + missing tickers (and, if live, a fresh download of every ticker),
    written to data/private/ (private) or data/processed/ (demo live), both gitignored.
    """
    demo = s.prices_path
    if s.mode == "demo" and not live:
        return demo
    from .data.market import fetch_ticker, to_long
    from .net import use_os_trust_store

    use_os_trust_store()
    # the raw price file is not in git (vendor terms); on a fresh deploy it does not exist and is downloaded
    base = pd.read_parquet(demo) if demo.exists() else pd.DataFrame(
        columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "fetched_on"])
    if base.empty:
        live = True
    have = set(base["ticker"].unique())
    wanted = sorted(set(tickers) | (have if live else set()))
    fresh = {}
    for t in wanted:
        if t in have and not live:
            continue
        try:
            fresh[t] = fetch_ticker(t, s.raw["data"]["start"], refresh=live)
        except Exception as e:  # noqa: BLE001 - reported, the ticker is then flagged as missing data
            print(f"no data for {t}: {e}")
    frames = [base[~base["ticker"].isin(fresh)]]
    if fresh:
        long = to_long(fresh)
        long["fetched_on"] = long["ticker"].map(lambda t: complete_after(t, s, now))
        frames.append(long)
    out = (s.path("private_dir") / "prices.parquet" if s.mode == "private"
           else s.path("processed_dir") / "prices_live.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out, index=False)
    return out


def analyze(s: Settings, live: bool = False, portfolio: pd.DataFrame | None = None) -> dict:
    """Full analysis. `portfolio` (universal CSV columns) overrides the configured file, e.g. an app upload."""
    pc, rs = s.raw["portfolio"], s.raw["risk_score"]
    base = pc["base_currency"]
    if portfolio is not None:
        pf_raw, source = portfolio.assign(issues=portfolio.get("issues", "")), "uploaded file"
    else:
        pf_raw, source = load_portfolio(s)
    support = support_tickers(s, list(pf_raw["currency"].dropna().str.upper()))
    prices_path = prices_for(s, list(pf_raw["ticker"].dropna()) + support, live=live)
    con = prepare(s, prices_path)
    known = set(con.execute("SELECT DISTINCT ticker FROM daily").df()["ticker"])
    pf = pfm.validate(pf_raw, known_tickers=known)

    panel = risk.price_panel(con, sorted(set(pf["ticker"]) & known | set(support) & known))
    h = risk.holdings(pf[pf["ticker"].isin(known)], panel, s)
    betas = risk.position_betas(panel, h, s)
    upanel = risk.usd_panel(panel, dict(zip(h["ticker"], h["currency"])), base)

    hyp = {sc["name"]: scenarios.hypothetical(h, betas, sc, s) for sc in s.raw["stress"]["scenarios"]}
    eps = scenarios.select_episodes(pd.read_parquet(s.path("demo_dir") / "episodes.parquet"), s)
    hist = {r.episode_id: scenarios.historical(h, betas, panel, upanel, pd.Series(r._asdict()), s)
            for r in eps.itertuples()}
    totals = pd.DataFrame(
        [{"kind": "hypothetical", "scenario": k, "return": v["contribution"].sum(),
          "most vulnerable": ", ".join(v.index[v["contribution"] < 0][:3])} for k, v in hyp.items()]
        + [{"kind": "historical", "scenario": k, "return": v["contribution"].sum(),
            "most vulnerable": ", ".join(v.index[v["contribution"] < 0][:3]),
            "proxied positions": int((v["method"] != "actual").sum())} for k, v in hist.items()])
    worst = float(totals["return"].min())
    values = risk.risk_metrics(h, upanel, panel, s, worst)
    score, level, breakdown = risk.risk_score(values, rs)
    series = risk.portfolio_series(h, upanel, rs["lookback_days"])
    return {"source": source, "pf": pf, "holdings": h, "betas": betas, "panel": panel, "upanel": upanel,
            "hyp": hyp, "hist": hist, "episodes": eps, "totals": totals, "values": values, "score": score,
            "level": level, "breakdown": breakdown, "series": series,
            "prices_path": prices_path}
