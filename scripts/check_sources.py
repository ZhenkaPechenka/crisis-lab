"""Stage 1: probe data-source availability.

Runs one small request per source, records what came back (rows, date range,
columns, error) and caches successful pulls to data/raw/_probe/*.parquet.
Nothing here is analysis; it only answers "does this source work from here?".

Usage:  python scripts/check_sources.py
API keys (optional) are read from APIS.txt (or .env): ECOS_API_KEY, EVDS_API_KEY, FRED_API_KEY.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from datetime import date
from pathlib import Path

try:  # use the OS certificate store (needed behind TLS-inspecting antivirus/proxy)
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "_probe"
OUT.mkdir(parents=True, exist_ok=True)
START = "2019-01-01"
TODAY = date.today().isoformat()
UA = {"User-Agent": "Mozilla/5.0 (crisis-lab data probe)"}


def load_env() -> dict[str, str]:
    """Keys from APIS.txt / .env / environment (see src/crisislab/keys.py)."""
    sys.path.insert(0, str(ROOT / "src"))
    from crisislab import keys

    return keys.load(ROOT)


ENV = load_env()
RESULTS: list[dict] = []


def record(source: str, item: str, df: pd.DataFrame | None = None, note: str = "", error: str = "",
           ok: bool | None = None):
    if ok is None:
        ok = df is not None and not df.empty and not error
    row = {"source": source, "item": item, "ok": ok,
           "rows": 0, "first": "", "last": "", "columns": "", "note": note, "error": error[:300]}
    if df is not None and not df.empty:
        idx = df.index if isinstance(df.index, pd.DatetimeIndex) else None
        if idx is not None:
            row["first"], row["last"] = str(idx.min().date()), str(idx.max().date())
        row["rows"] = len(df)
        row["columns"] = ", ".join(map(str, df.columns))[:200]
        safe = f"{source}_{item}".replace("/", "_").replace("^", "").replace("=", "").replace(" ", "_")
        df.to_parquet(OUT / f"{safe}.parquet")
    RESULTS.append(row)
    status = "OK " if row["ok"] else "FAIL"
    print(f"[{status}] {source:8s} {item:35s} rows={row['rows']:<6} {row['first']}..{row['last']} {note} {row['error']}")


def guard(source: str, item: str):
    def deco(fn):
        def run():
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - probe must never crash
                record(source, item, error=f"{type(e).__name__}: {e}")
                traceback.print_exc(limit=1, file=sys.stderr)
        return run
    return deco


# ---------------------------------------------------------------- yfinance
def probe_yfinance():
    import yfinance as yf
    from curl_cffi import requests as creq

    pem = ROOT / ".certs" / "windows-roots.pem"  # OS roots, exported locally (gitignored)
    sess = creq.Session(impersonate="chrome", verify=str(pem) if pem.exists() else True)

    for t in ["^KS11", "XU100.IS", "KRW=X", "TRY=X", "^GSPC", "^SOX"]:
        @guard("yfinance", t)
        def _():
            df = yf.download(t, start=START, end=None, progress=False, auto_adjust=False,
                             threads=False, session=sess)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            vol = df["Volume"] if "Volume" in df else pd.Series(dtype=float)
            note = f"volume>0 on {int((vol > 0).sum())}/{len(df)} days" if len(df) else ""
            record("yfinance", t, df, note=note)
        _()


# ---------------------------------------------------------------- pykrx
def probe_pykrx():
    # pykrx >=1.2 logs in to data.krx.co.kr at import time using KRX_ID / KRX_PW env vars
    for k in ("KRX_ID", "KRX_PW"):
        if ENV.get(k):
            os.environ[k] = ENV[k]
    from pykrx import stock

    s, e = "20260101", TODAY.replace("-", "")

    @guard("pykrx", "KOSPI index OHLCV (1001)")
    def _a():
        df = stock.get_index_ohlcv_by_date(s, e, "1001")
        record("pykrx", "KOSPI index OHLCV (1001)", df)
    _a()

    @guard("pykrx", "KOSPI value by investor (daily)")
    def _b():
        df = stock.get_market_trading_value_by_date(s, e, "KOSPI")
        record("pykrx", "KOSPI value by investor (daily)", df)
    _b()

    @guard("pykrx", "KOSPI net buy by investor (detail)")
    def _c():
        df = stock.get_market_trading_value_by_date(s, e, "KOSPI", detail=True)
        record("pykrx", "KOSPI net buy by investor (detail)", df)
    _c()


# ---------------------------------------------------------------- ECOS (Bank of Korea)
def probe_ecos():
    key = ENV.get("ECOS_API_KEY")

    @guard("ECOS", "endpoint reachability")
    def _():
        # Documented URL pattern: /api/StatisticSearch/{key}/{format}/{lang}/{start}/{end}/{stat}/{cycle}/{from}/{to}/{item}
        # 731Y001 = main exchange rates (daily), item 0000001 = KRW/USD. Verified against the response below.
        k = key or "sample"
        url = f"https://ecos.bok.or.kr/api/StatisticSearch/{k}/json/kr/1/10/731Y001/D/20260101/20261231/0000001"
        r = requests.get(url, timeout=30, headers=UA)
        body = r.json() if "json" in r.headers.get("content-type", "") or r.text.startswith("{") else {}
        rows = body.get("StatisticSearch", {}).get("row", [])
        note = f"HTTP {r.status_code}, key={'own' if key else 'sample'}"
        if rows:
            df = pd.DataFrame(rows)
            df.index = pd.to_datetime(df["TIME"], format="%Y%m%d")
            record("ECOS", "KRW/USD 731Y001", df[["DATA_VALUE", "ITEM_NAME1"]], note=note)
        else:
            record("ECOS", "KRW/USD 731Y001", note=note, error=r.text[:300])
    _()


# ---------------------------------------------------------------- EVDS (CBRT)
def probe_evds():
    key = ENV.get("EVDS_API_KEY")
    for host in ["https://evds2.tcmb.gov.tr", "https://evds3.tcmb.gov.tr"]:
        @guard("EVDS", f"reach {host}")
        def _():
            r = requests.get(host, timeout=30, headers=UA)
            record("EVDS", f"reach {host}", note=f"HTTP {r.status_code}, final URL {r.url}",
                   error="" if r.ok else r.text[:200], ok=r.ok)
        _()
    if not key:
        record("EVDS", "data request", note="skipped: no EVDS_API_KEY in .env", error="no key")


# ---------------------------------------------------------------- FRED
def probe_fred():
    key = ENV.get("FRED_API_KEY")
    for sid in ["DEXKOUS", "CCUSMA02TRM618N", "VIXCLS"]:
        @guard("FRED", sid)
        def _():
            if key:  # official API: api.stlouisfed.org/fred/series/observations
                r = requests.get("https://api.stlouisfed.org/fred/series/observations", timeout=60,
                                 params={"series_id": sid, "api_key": key, "file_type": "json"})
                r.raise_for_status()
                df = pd.DataFrame(r.json()["observations"])
                df.index = pd.to_datetime(df["date"])
                record("FRED", sid, df[["value"]], note="API with key")
                return
            # No key: public graph CSV (host is unreachable from some networks).
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
            r = requests.get(url, timeout=60, headers=UA)
            r.raise_for_status()
            from io import StringIO
            df = pd.read_csv(StringIO(r.text))
            df.index = pd.to_datetime(df.iloc[:, 0])
            df = df.iloc[:, 1:]
            record("FRED", sid, df, note="fredgraph.csv, no key")
        _()


# ---------------------------------------------------------------- TEFAS
def probe_tefas():
    @guard("TEFAS", "site reachability")
    def _():
        r = requests.get("https://www.tefas.gov.tr/TarihselVeriler.aspx", timeout=30, headers=UA)
        (OUT / "tefas_TarihselVeriler.html").write_text(r.text, encoding="utf-8")
        blocked = "Request Rejected" in r.text or "TSPD" in r.text
        record("TEFAS", "site reachability", note=f"HTTP {r.status_code}, {len(r.text)} bytes",
               error="F5 WAF bot challenge / request rejected" if blocked else ("" if r.ok else r.text[:200]),
               ok=r.ok and not blocked)
    _()


if __name__ == "__main__":
    # KRX (pykrx) is excluded: data.krx.co.kr blocked the author's IP as abusive traffic. Never re-enable automatically.
    which = sys.argv[1:] or ["yfinance", "ecos", "evds", "fred"]
    if "pykrx" in which:
        sys.exit("pykrx/KRX probing is disabled (KRX blocked this client). Use Yahoo data.")
    for name in which:
        globals()[f"probe_{name}"]()
    pd.DataFrame(RESULTS).to_csv(OUT / f"summary_{'_'.join(which)}.csv", index=False)
    print(json.dumps({"ok": sum(r["ok"] for r in RESULTS), "total": len(RESULTS)}))
