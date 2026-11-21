"""TEFAS SQL on a synthetic mini-export with hand-computed answers."""
import pandas as pd
import pytest

from crisislab import tefas
from crisislab.config import load_settings

DATES = pd.bdate_range("2026-03-02", periods=6)


def write_export(d, snaps, prices=None, alloc=None):
    d.mkdir(parents=True, exist_ok=True)
    codes = sorted({r["fund_code"] for r in snaps})
    pd.DataFrame({"fund_code": codes, "fund_title": codes, "fund_type": "YAT", "founder_code": "X",
                  "scraped_at": "2026-08-21"}).to_parquet(d / "funds.parquet", index=False)
    pd.DataFrame({"fund_code": codes, "title": codes, "category": "Test", "risk_level": 3,
                  "interest_content": None}).to_parquet(d / "fund_details.parquet", index=False)
    pd.DataFrame(snaps).to_parquet(d / "fund_snapshots.parquet", index=False)
    (prices if prices is not None else pd.DataFrame(
        {"fund_code": ["A"], "date": [DATES[0]], "value": [1.0]})).to_parquet(d / "fund_prices.parquet", index=False)
    base = {"fund_code": "A", "fund_title": "A", "date": DATES[0], "stock": 100.0, "reverse_repo": 0.0, "other": 0.0}
    (alloc if alloc is not None else pd.DataFrame([base])).to_parquet(d / "asset_allocations.parquet", index=False)


def snap(code, date, price, shares, investors=10):
    return {"fund_code": code, "snapshot_date": date, "last_price": price, "daily_return_percent": 0.0,
            "total_shares": shares, "total_value_tl": price * shares, "investor_count": investors,
            "market_share_percent": 0.0}


def test_price_flow_decomposition_is_exact(tmp_path):
    # day0: 100 shares @ 10 = 1000; day1: price 11, shares 120 -> value 1320
    # price effect = 100 * (11 - 10) = 100 ; flow = (120 - 100) * 11 = 220 ; 100 + 220 = 320 = 1320 - 1000
    write_export(tmp_path, [snap("A", DATES[0], 10.0, 100), snap("A", DATES[1], 11.0, 120)])
    con = tefas.connect(load_settings(), tefas_dir=tmp_path)
    r = con.execute("SELECT price_effect, net_flow FROM tefas_daily WHERE date = ?", [DATES[1].date()]).fetchall()[0]
    assert r == pytest.approx((100.0, 220.0))


def test_weekend_and_inconsistent_rows_dropped_with_reason(tmp_path):
    bad = snap("A", DATES[1], 10.0, 100)
    bad["total_value_tl"] = 2000.0  # assets != shares x price
    weekend = snap("A", pd.Timestamp("2026-03-07"), 10.0, 100)  # Saturday
    write_export(tmp_path, [snap("A", DATES[0], 10.0, 100), bad, weekend])
    con = tefas.connect(load_settings(), tefas_dir=tmp_path)
    flags = dict(con.execute("SELECT flag, COUNT(*) FROM tefas_snap_flagged WHERE flag IS NOT NULL GROUP BY 1").fetchall())
    assert flags == {"inconsistent": 1, "weekend": 1}


def test_share_count_glitch_excluded_real_flow_kept(tmp_path):
    # A: shares 100 -> 150 -> 100 (jump reversed next day) = glitch on both days
    # B: shares 100 -> 150 -> 150 (real subscription, not reversed)
    rows = [snap("A", DATES[i], 1.0, s) for i, s in enumerate([100, 150, 100])]
    rows += [snap("B", DATES[i], 1.0, s) for i, s in enumerate([100, 150, 150])]
    write_export(tmp_path, rows)
    con = tefas.connect(load_settings(), tefas_dir=tmp_path)
    got = con.execute("SELECT fund_code, date, flow_suspect, net_flow FROM tefas_daily "
                      "WHERE prev_date IS NOT NULL ORDER BY 1, 2").df()
    a, b = got[got.fund_code == "A"], got[got.fund_code == "B"]
    assert a["flow_suspect"].all() and a["net_flow"].isna().all()
    assert not b["flow_suspect"].any() and b["net_flow"].tolist() == pytest.approx([50.0, 0.0])


def test_cash_like_fund_is_exempt_from_concentration(tmp_path):
    rows = [snap(c, DATES[0], 1.0, 100) for c in ("A", "B")]
    alloc = pd.DataFrame([
        {"fund_code": "A", "fund_title": "A", "date": DATES[0], "stock": 0.0, "reverse_repo": 100.0, "other": 0.0},
        {"fund_code": "B", "fund_title": "B", "date": DATES[0], "stock": 0.0, "reverse_repo": 0.0, "other": 100.0},
    ])
    write_export(tmp_path, rows, alloc=alloc)
    s = load_settings()
    con = tefas.connect(s, tefas_dir=tmp_path)
    fl = tefas.flags(con, s, tefas_dir=tmp_path).set_index("fund_code")
    assert not fl.loc["A", "flag_concentration"]                       # 100 % reverse repo: cash-like, exempt
    assert fl.loc["B", "flag_concentration"] and fl.loc["B", "flag_illiquid_assets"]  # 100 % "other"
