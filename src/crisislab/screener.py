"""World stock screener on Yahoo's equity screener (yfinance.screen), excluding China, Russia and Africa.

How it works
1. One query per allowed Yahoo region. Ratio filters (P/E, dividend yield, EV/EBITDA, ROE, net debt / EBITDA,
   revenue growth) run inside Yahoo's screener. Its market-cap field is in the listing currency, so the USD
   minimum is converted to each region's trading currency with Yahoo FX rates (sub-units such as GBp handled).
2. Yahoo filters by listing venue, not by company: secondary venues (Frankfurt, OTC, Cboe Europe, ...) are
   dropped, companies reporting in excluded currencies are dropped (PetroChina trades in Frankfurt but reports
   in CNY), and duplicates of one company are reduced to its most traded listing.
3. The top rows are enriched with the company profile (country, sector, EBITDA, ROE, debt) and recent news
   (count over the last days, latest headline, and flags from a transparent word list). Rows whose profile
   country is excluded are removed.

Field names come from yfinance's own list of valid screener fields and are checked at import. Units, checked
against live queries: dividend yield, ROE, EBITDA margin and revenue growth in percent; EV/EBITDA and net
debt / EBITDA as plain ratios.

Yahoo's fundamentals are free and uneven (missing values, currency mix-ups in some foreign listings). A screen
lists companies that match numeric criteria; it is not a recommendation to buy or sell anything.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import ROOT, Settings
from .net import yf_session

FIELDS = {
    "pe": "peratio.lasttwelvemonths",
    "dividend_yield": "forward_dividend_yield",
    "ev_ebitda": "lastclosetevebitda.lasttwelvemonths",
    "roe": "returnonequity.lasttwelvemonths",
    "net_debt_ebitda": "netdebtebitda.lasttwelvemonths",
    "revenue_growth": "totalrevenues1yrgrowth.lasttwelvemonths",
    "market_cap": "intradaymarketcap",
}
AFRICA = {"Algeria", "Angola", "Benin", "Botswana", "Burkina Faso", "Burundi", "Cameroon", "Cape Verde", "Cabo Verde",
          "Central African Republic", "Chad", "Comoros", "Congo", "Democratic Republic of the Congo", "Djibouti",
          "Egypt", "Equatorial Guinea", "Eritrea", "Eswatini", "Swaziland", "Ethiopia", "Gabon", "Gambia", "Ghana",
          "Guinea", "Guinea-Bissau", "Ivory Coast", "Côte d'Ivoire", "Cote d'Ivoire", "Kenya", "Lesotho", "Liberia",
          "Libya", "Madagascar", "Malawi", "Mali", "Mauritania", "Mauritius", "Morocco", "Mozambique", "Namibia",
          "Niger", "Nigeria", "Rwanda", "Sao Tome and Principe", "Senegal", "Seychelles", "Sierra Leone", "Somalia",
          "South Africa", "South Sudan", "Sudan", "Tanzania", "Togo", "Tunisia", "Uganda", "Zambia", "Zimbabwe"}
# Yahoo region code -> the country names Yahoo uses in company profiles (a listing elsewhere is "foreign")
REGION_COUNTRY = {
    "ae": {"United Arab Emirates"}, "ar": {"Argentina"}, "at": {"Austria"}, "au": {"Australia"}, "be": {"Belgium"},
    "br": {"Brazil"}, "ca": {"Canada"}, "ch": {"Switzerland"}, "cl": {"Chile"}, "co": {"Colombia"},
    "cz": {"Czech Republic", "Czechia"}, "de": {"Germany"}, "dk": {"Denmark"}, "ee": {"Estonia"}, "es": {"Spain"},
    "fi": {"Finland"}, "fr": {"France"}, "gb": {"United Kingdom"}, "gr": {"Greece"}, "hu": {"Hungary"},
    "id": {"Indonesia"}, "ie": {"Ireland"}, "il": {"Israel"}, "in": {"India"}, "is": {"Iceland"}, "it": {"Italy"},
    "jp": {"Japan"}, "kr": {"South Korea", "Korea"}, "kw": {"Kuwait"}, "lk": {"Sri Lanka"}, "lt": {"Lithuania"},
    "lv": {"Latvia"}, "mx": {"Mexico"}, "my": {"Malaysia"}, "nl": {"Netherlands"}, "no": {"Norway"},
    "nz": {"New Zealand"}, "pe": {"Peru"}, "ph": {"Philippines"}, "pk": {"Pakistan"}, "pl": {"Poland"},
    "pt": {"Portugal"}, "qa": {"Qatar"}, "ro": {"Romania"}, "sa": {"Saudi Arabia"}, "se": {"Sweden"},
    "sg": {"Singapore"}, "sr": {"Suriname"}, "th": {"Thailand"}, "tr": {"Turkey", "Türkiye"}, "tw": {"Taiwan"},
    "us": {"United States"}, "ve": {"Venezuela"}, "vn": {"Vietnam"},
}
PROFILE = ["country", "sector", "industry", "ebitda", "enterpriseToEbitda", "ebitdaMargins", "returnOnEquity",
           "debtToEquity", "revenueGrowth", "payoutRatio", "forwardPE", "financialCurrency"]


def _check_fields() -> None:
    from yfinance import const
    valid = {f for group in const.EQUITY_SCREENER_FIELDS.values() for f in group}
    missing = [f for f in FIELDS.values() if f not in valid]
    if missing:
        raise RuntimeError(f"yfinance no longer accepts screener fields {missing}")


@dataclass(frozen=True)
class Filters:
    pe_min: float | None = 0.0
    pe_max: float | None = 15.0
    dividend_yield_min: float | None = 3.0      # percent
    ev_ebitda_max: float | None = 12.0
    roe_min: float | None = 0.0                 # percent
    net_debt_ebitda_max: float | None = 3.0
    revenue_growth_min: float | None = None     # percent
    min_market_cap_usd: float = 2e9
    regions: tuple[str, ...] | None = None      # None = every allowed region
    sectors: tuple[str, ...] | None = None

    @classmethod
    def defaults(cls, s: Settings) -> "Filters":
        d = s.raw["screener"]["defaults"]
        return cls(d["pe_min"], d["pe_max"], d["dividend_yield_min"], d["ev_ebitda_max"], d["roe_min"],
                   d["net_debt_ebitda_max"], d["revenue_growth_min"], float(s.raw["screener"]["min_market_cap_usd"]))

    def key(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def allowed_regions(s: Settings) -> list[str]:
    from yfinance import const
    excl = set(s.raw["screener"]["exclude_regions"])
    return [r for r in const.EQUITY_SCREENER_EQ_MAP["region"] if r not in excl]


def sectors() -> list[str]:
    from yfinance import const
    return sorted(const.EQUITY_SCREENER_EQ_MAP["sector"])


def query(f: Filters, region: str, local_cap: float | None):
    """Yahoo EquityQuery for one region. Missing limits are simply left out."""
    import yfinance as yf
    Q = yf.EquityQuery
    parts = [Q("eq", ["region", region])]
    if local_cap:
        parts.append(Q("gt", [FIELDS["market_cap"], local_cap]))
    lo_hi = {"pe": (f.pe_min, f.pe_max), "dividend_yield": (f.dividend_yield_min, None),
             "ev_ebitda": (None, f.ev_ebitda_max), "roe": (f.roe_min, None),
             "net_debt_ebitda": (None, f.net_debt_ebitda_max), "revenue_growth": (f.revenue_growth_min, None)}
    for k, (lo, hi) in lo_hi.items():
        if lo is not None and hi is not None:
            parts.append(Q("btwn", [FIELDS[k], lo, hi]))
        elif lo is not None:
            parts.append(Q("gt", [FIELDS[k], lo]))
        elif hi is not None:
            parts.append(Q("lt", [FIELDS[k], hi]))
    if f.sectors:
        parts.append(Q("is-in", ["sector", *f.sectors]) if len(f.sectors) > 1 else Q("eq", ["sector", f.sectors[0]]))
    return Q("and", parts)


# ---------------------------------------------------------------- currencies
def unit(currency: str | None, subunits: dict) -> tuple[str | None, float]:
    """Yahoo quote currency -> (ISO currency, divisor). GBp -> (GBP, 100)."""
    if currency in subunits:
        iso, div = subunits[currency]
        return iso, float(div)
    return currency, 1.0


def fx_to_usd(isos: set[str]) -> dict[str, float]:
    """USD per one unit of each currency, last close of Yahoo's <CUR>USD=X."""
    import yfinance as yf
    out = {"USD": 1.0}

    def one(c):
        try:
            h = yf.Ticker(f"{c}USD=X", session=yf_session()).history(period="10d")
            return c, float(h["Close"].dropna().iloc[-1]) if len(h) else np.nan
        except Exception:  # noqa: BLE001
            return c, np.nan
    with ThreadPoolExecutor(8) as ex:
        out.update(dict(ex.map(one, sorted(c for c in isos if c and c != "USD"))))
    return out


# ---------------------------------------------------------------- the screen
THREADS = 4


def _screen(*args, attempts: int = 4, **kwargs) -> dict:
    """yfinance.screen with retries: Yahoo answers 401 / 429 now and then while it renews its session token."""
    import time

    import yfinance as yf
    for k in range(attempts):
        try:
            return yf.screen(*args, session=yf_session(), **kwargs)
        except Exception:  # noqa: BLE001
            if k == attempts - 1:
                raise
            time.sleep(1.5 * (k + 1))
    return {}


def _region_currency(region: str) -> str | None:
    import yfinance as yf
    try:
        r = _screen(yf.EquityQuery("eq", ["region", region]), size=10, sortField=FIELDS["market_cap"], sortAsc=False)
    except Exception:  # noqa: BLE001
        return None
    cur = pd.Series([q.get("currency") for q in r.get("quotes", [])]).dropna()
    return None if cur.empty else str(cur.mode().iat[0])


def _fetch_region(f: Filters, region: str, local_cap: float | None, max_rows: int) -> list[dict]:
    import yfinance as yf
    rows, offset = [], 0
    while offset < max_rows:
        res = _screen(query(f, region, local_cap), size=min(250, max_rows - offset), offset=offset,
                      sortField=FIELDS["market_cap"], sortAsc=False)
        quotes = res.get("quotes", [])
        rows += [{**q, "_region": region} for q in quotes]
        offset += len(quotes)
        if not quotes or offset >= res.get("total", 0):
            break
    return rows


def tidy(raw: list[dict], s: Settings, fx: dict[str, float]) -> pd.DataFrame:
    """Quotes -> one row per company, excluded and secondary listings removed, market cap in USD."""
    cfg = s.raw["screener"]
    if not raw:
        return pd.DataFrame()
    df = pd.DataFrame(raw)
    out = pd.DataFrame({
        "symbol": df["symbol"],
        "name": df.get("longName", pd.Series(None, index=df.index, dtype=object)).combine_first(
            df.get("shortName", pd.Series(None, index=df.index, dtype=object))),
        "region": df["_region"], "exchange": df.get("exchange"), "currency": df.get("currency"),
        "financial_currency": df.get("financialCurrency"), "price": df.get("regularMarketPrice"),
        "market_cap": df.get("marketCap"), "pe": df.get("trailingPE"), "dividend_yield": df.get("dividendYield"),
        "price_to_book": df.get("priceToBook"), "change_52w": df.get("fiftyTwoWeekChangePercent"),
        "avg_volume_3m": df.get("averageDailyVolume3Month"), "quote_type": df.get("quoteType"),
    })
    out = out[out["quote_type"].fillna("EQUITY").eq("EQUITY")]
    out = out[~out["exchange"].isin(cfg["secondary_exchanges"])]
    out = out[~out["financial_currency"].isin(cfg["exclude_financial_currencies"])]
    iso_div = out["currency"].map(lambda c: unit(c, cfg["subunits"]))
    rate = iso_div.map(lambda t: fx.get(t[0], np.nan) / t[1])
    out["market_cap_usd"] = out["market_cap"] * rate
    out["dollar_volume"] = out["avg_volume_3m"] * out["price"] * rate
    out = out[out["market_cap_usd"].notna()]
    # one row per company: its most traded listing
    key = out["name"].fillna(out["symbol"]).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    out = out.assign(_k=key).sort_values("dollar_volume", ascending=False).drop_duplicates("_k").drop(columns="_k")
    return out.drop(columns=["quote_type"]).reset_index(drop=True)


def run(f: Filters, s: Settings, progress=None) -> pd.DataFrame:
    """Full screen across allowed regions (or the chosen ones). Returns one row per company."""
    _check_fields()
    cfg = s.raw["screener"]
    regions = [r for r in (f.regions or allowed_regions(s)) if r in allowed_regions(s)]
    with ThreadPoolExecutor(THREADS) as ex:
        cur = dict(zip(regions, ex.map(_region_currency, regions)))
    isos = {unit(c, cfg["subunits"])[0] for c in cur.values() if c}
    fx = fx_to_usd(isos)
    jobs = []
    for r, c in cur.items():
        if c is None:
            continue
        iso, div = unit(c, cfg["subunits"])
        usd_per_unit = fx.get(iso, np.nan) / div
        local_cap = f.min_market_cap_usd / usd_per_unit if usd_per_unit and np.isfinite(usd_per_unit) else None
        jobs.append((r, local_cap))
    raw = []
    with ThreadPoolExecutor(THREADS) as ex:
        futs = [ex.submit(_fetch_region, f, r, cap, int(cfg["max_rows_per_region"])) for r, cap in jobs]
        for i, fu in enumerate(futs, 1):
            try:
                raw += fu.result()
            except Exception:  # noqa: BLE001  one failing region should not stop the screen
                pass
            if progress:
                progress(i / len(futs))
    out = tidy(raw, s, fx)
    if len(out):
        out = out[out["market_cap_usd"] >= f.min_market_cap_usd]
    return out.sort_values("market_cap_usd", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- enrichment: profile and news
def news_summary(items: list[dict], days: int, flags: dict, now: dt.datetime | None = None) -> dict:
    """Recent headline count, latest headline and word-list flags. `items` = yfinance Ticker.news."""
    now = now or dt.datetime.now(dt.timezone.utc)
    rows = []
    for it in items or []:
        c = it.get("content", it)
        title = c.get("title") or ""
        when = pd.to_datetime(c.get("pubDate") or c.get("displayTime"), utc=True, errors="coerce")
        url = (c.get("canonicalUrl") or {}).get("url") if isinstance(c.get("canonicalUrl"), dict) else None
        rows.append((title, when, url, (c.get("provider") or {}).get("displayName")))
    recent = [r for r in rows if r[1] is not pd.NaT and r[1] >= now - dt.timedelta(days=days)]
    text = " ".join(r[0].lower() for r in recent)

    def hits(words):
        return sorted({w for w in words if re.search(rf"\b{re.escape(w.lower())}\b", text)})
    latest = max(rows, key=lambda r: r[1] if r[1] is not pd.NaT else pd.Timestamp.min.tz_localize("UTC"),
                 default=None)
    return {"news_recent": len(recent), "news_risk_words": ", ".join(hits(flags["risk"])),
            "news_positive_words": ", ".join(hits(flags["positive"])),
            "latest_headline": latest[0] if latest else None,
            "latest_date": latest[1].date() if latest and latest[1] is not pd.NaT else None,
            "latest_url": latest[2] if latest else None, "latest_source": latest[3] if latest else None}


def _enrich_one(symbol: str, days: int, flags: dict) -> dict:
    import yfinance as yf
    t = yf.Ticker(symbol, session=yf_session())
    row = {"symbol": symbol}
    try:
        info = t.get_info()
        row.update({k: info.get(k) for k in PROFILE})
    except Exception:  # noqa: BLE001
        pass
    try:
        row.update(news_summary(t.news, days, flags))
    except Exception:  # noqa: BLE001
        row.update({"news_recent": None})
    return row


def excluded_country(country: str | None, s: Settings) -> bool:
    cfg = s.raw["screener"]
    if not country:
        return False
    return country in cfg["exclude_countries"] or (cfg["exclude_continent_africa"] and country in AFRICA)


def enrich(df: pd.DataFrame, s: Settings, top: int | None = None) -> pd.DataFrame:
    """Profile and news for the first `top` rows; rows whose country is excluded are dropped."""
    cfg = s.raw["screener"]
    top = int(top or cfg["enrich_top"])
    head = df.head(top)
    with ThreadPoolExecutor(THREADS) as ex:
        extra = pd.DataFrame(list(ex.map(lambda x: _enrich_one(x, int(cfg["news_days"]), cfg["news_flags"]),
                                         head["symbol"])))
    out = head.merge(extra, on="symbol", how="left")
    keep = ~out["country"].map(lambda c: excluded_country(c, s))
    out = out[keep]
    # depositary receipts and other cross-listings: keep them only where configured (US ADRs are liquid and
    # well covered; e.g. Brazilian BDRs of US companies carry distorted ratios)
    home = [c in REGION_COUNTRY.get(r, set()) if isinstance(c, str) else True for c, r in zip(out["country"], out["region"])]
    out["listing"] = np.where(home, "home", "foreign")
    keep_in = set(cfg.get("keep_foreign_listings_in", ["us"]))
    out = out[out["listing"].eq("home") | out["region"].isin(keep_in)]
    # Yahoo gives ROE / margins / growth as fractions in the profile; show percent like the screener
    for c in ("ebitdaMargins", "returnOnEquity", "revenueGrowth", "payoutRatio"):
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce") * 100
    out["check"] = [", ".join(quality_notes(r)) for r in out.to_dict("records")]
    return out.reset_index(drop=True)


def quality_notes(r: dict) -> list[str]:
    """Plain reasons to double-check a row before trusting it (free data has gaps and mix-ups)."""
    notes = []
    dy = r.get("dividend_yield")
    if dy is not None and pd.notna(dy) and dy > 10:
        notes.append("dividend yield above 10%")
    if r.get("pe") is None or pd.isna(r.get("pe")):
        notes.append("no trailing P/E in the quote")
    ev = pd.to_numeric(r.get("enterpriseToEbitda"), errors="coerce")
    if pd.notna(ev) and (ev > 50 or ev < 0):
        notes.append("profile EV/EBITDA out of range")
    pr = pd.to_numeric(r.get("payoutRatio"), errors="coerce")
    if pd.notna(pr) and pr > 100:
        notes.append("pays out more than it earns")
    if r.get("listing") == "foreign":
        notes.append("foreign listing")
    return notes


# ---------------------------------------------------------------- cache
def cache_path(s: Settings, f: Filters):
    return ROOT / "data" / "processed" / "screener" / f"screen_{f.key()}.parquet"


def cached_run(f: Filters, s: Settings, refresh: bool = False, progress=None) -> tuple[pd.DataFrame, dt.datetime]:
    p = cache_path(s, f)
    hours = float(s.raw["screener"]["cache_hours"])
    if p.exists() and not refresh:
        age = dt.datetime.now() - dt.datetime.fromtimestamp(p.stat().st_mtime)
        if age < dt.timedelta(hours=hours):
            return pd.read_parquet(p), dt.datetime.fromtimestamp(p.stat().st_mtime)
    df = run(f, s, progress)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p)
    return df, dt.datetime.now()
