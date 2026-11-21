"""Stage 5: IBKR import, scenario math, historical replay and risk score, on hand-checkable inputs."""
import numpy as np
import pandas as pd
import pytest

from crisislab import portfolio as pfm
from crisislab import risk, scenarios
from crisislab.config import load_settings

S = load_settings()
IBKR = S.raw["portfolio"]["ibkr"]


# ---------------- IBKR Flex (Open Positions)
def test_ibkr_xml_open_positions(tmp_path):
    xml = """<FlexQueryResponse><FlexStatements><FlexStatement><OpenPositions>
      <OpenPosition symbol="005930" quantity="10" markPrice="70000" costBasisPrice="60000" currency="KRW"
                    assetClass="STK" reportDate="20261120" isin="KR7005930003"/>
      <OpenPosition symbol="AAPL  261218C00200000" quantity="1" markPrice="5" costBasisPrice="4" currency="USD"
                    assetClass="OPT" reportDate="20261120"/>
    </OpenPositions></FlexStatement></FlexStatements></FlexQueryResponse>"""
    f = tmp_path / "flex.xml"
    f.write_text(xml, encoding="utf-8")
    df = pfm.load_ibkr_flex(f, IBKR)
    assert df.loc[0, "ibkr_symbol"] == "005930" and df.loc[0, "quantity"] == 10
    assert df.loc[0, "entry_price"] == 60000 and df.loc[0, "currency"] == "KRW"
    assert df.loc[0, "issues"] == ""
    assert "unsupported asset class" in df.loc[1, "issues"]  # options kept and flagged, not dropped


def test_ibkr_csv_labels_and_missing_fields(tmp_path):
    f = tmp_path / "flex.csv"
    f.write_text("Symbol,Quantity,Mark Price,Cost Basis Price,Currency,Asset Class\nSPY,5,600,500,USD,STK\n",
                 encoding="utf-8")
    df = pfm.load_ibkr_flex(f, IBKR)
    assert df.loc[0, "mark_price"] == 600
    bad = tmp_path / "bad.csv"
    bad.write_text("Symbol,Mark Price\nSPY,600\n", encoding="utf-8")
    with pytest.raises(ValueError, match="quantity"):
        pfm.load_ibkr_flex(bad, IBKR)


def test_resolve_tickers_never_guesses():
    df = pd.DataFrame({"ibkr_symbol": ["005930", "123456", "SPY", "XYZ"], "currency": ["KRW", "KRW", "USD", "KRW"],
                       "issues": ["", "", "", ""]})
    yahoo = {"005930.KS", "123456.KS", "123456.KQ", "SPY"}
    out = pfm.resolve_tickers(df, IBKR, lambda t: t in yahoo, overrides={"XYZ": "XYZ.KQ"})
    assert out["ticker"].tolist()[0] == "005930.KS"
    assert out.loc[1, "ticker"] is None and "ambiguous" in out.loc[1, "issues"]
    assert out.loc[2, "ticker"] == "SPY"
    assert out.loc[3, "ticker"] == "XYZ.KQ"  # explicit override wins


# ---------------- hypothetical scenarios
def _holdings():
    return pd.DataFrame({"ticker": ["K", "U"], "value": [600.0, 400.0], "weight": [0.6, 0.4],
                         "currency": ["KRW", "USD"], "country": ["KR", "US"]})


def _betas():
    return pd.DataFrame({"ticker": ["K", "U"], "home_index": ["^KS11", "^GSPC"], "sector_index": ["^SOX", None],
                         "beta[^KS11]": [1.5, np.nan], "beta[^SOX]": [0.5, np.nan], "beta[^GSPC]": [np.nan, 1.0]})


def test_fx_shock_is_exact():
    # dollar +10 %: KRW asset worth 1/1.1 - 1 = -9.09 % in USD; USD asset unchanged
    t = scenarios.hypothetical(_holdings(), _betas(), {"name": "x", "shocks": {"USD": 10}}, S)
    assert t.loc["K", "return"] == pytest.approx(1 / 1.1 - 1)
    assert t.loc["U", "return"] == 0
    assert t["contribution"].sum() == pytest.approx(0.6 * (1 / 1.1 - 1))


def test_home_and_sector_use_larger_move_not_sum():
    # KOSPI -10 % -> K: 1.5 x -10 % = -15 % ; SOX -10 % -> K: 0.5 x -10 % = -5 % ; both shocked -> -15 % (not -20 %)
    t = scenarios.hypothetical(_holdings(), _betas(), {"name": "x", "shocks": {"^KS11": -10, "^SOX": -10}}, S)
    assert t.loc["K", "local_return"] == pytest.approx(-0.15) and t.loc["K", "driver"] == "^KS11"
    only_sector = scenarios.hypothetical(_holdings(), _betas(), {"name": "x", "shocks": {"^SOX": -30}}, S)
    assert only_sector.loc["K", "local_return"] == pytest.approx(-0.15)  # 0.5 x -30 %
    assert only_sector.loc["U", "local_return"] == 0


def test_local_and_fx_combined():
    # KOSPI -20 %, KRW +10 % per USD: (1 - 0.30) / 1.10 - 1
    t = scenarios.hypothetical(_holdings(), _betas(), {"name": "x", "shocks": {"^KS11": -20, "KRW": 10}}, S)
    assert t.loc["K", "return"] == pytest.approx(0.70 / 1.10 - 1)


# ---------------- historical replay
def test_historical_actual_and_proxy():
    d = pd.bdate_range("2026-03-02", periods=5)
    panel = pd.DataFrame({"^KS11": [100, 100, 80, 80, 80], "KRW=X": [1000.0] * 5, "^GSPC": [100.0] * 5,
                          "U": [10, 10, 9, 9, 9], "K": [np.nan] * 5}, index=d, dtype=float)
    upanel = pd.DataFrame({"U": panel["U"], "K": panel["K"]})
    ep = pd.Series({"base_date": d[1], "trough_date": d[2]})
    out = scenarios.historical(_holdings(), _betas(), panel, upanel, ep, S)
    assert out.loc["U", "return"] == pytest.approx(-0.10) and out.loc["U", "method"] == "actual"
    # K has no prices -> proxy: beta 1.5 x KOSPI -20 % = -30 %, FX flat
    assert out.loc["K", "return"] == pytest.approx(-0.30) and out.loc["K", "method"].startswith("proxy")


# ---------------- risk score
def test_risk_score_linear_and_levels():
    cfg = {"components": {"a": {"weight": 0.5, "low": 0.0, "high": 1.0},
                          "b": {"weight": 0.5, "low": -0.1, "high": -0.5}},
           "levels": {"low": 25, "moderate": 50, "high": 75}}
    # a = 0.5 -> 50 pts ; b = -0.3 -> halfway between -0.1 and -0.5 -> 50 pts ; total 50 -> "high" (>= 50, < 75)
    total, level, br = risk.risk_score({"a": 0.5, "b": -0.3}, cfg)
    assert total == pytest.approx(50) and level == "high"
    # clipping: beyond the anchors stays at 0 / 100
    total, level, _ = risk.risk_score({"a": 2.0, "b": 0.0}, cfg)
    assert total == pytest.approx(50) and level == "high"
    total, level, _ = risk.risk_score({"a": -1.0, "b": 0.0}, cfg)
    assert total == 0 and level == "low"


def test_holdings_flag_missing_fx_and_prices():
    d = pd.bdate_range("2026-03-02", periods=3)
    panel = pd.DataFrame({"A": [10.0, 11, 12], "B": [5.0, 5, 5]}, index=d)
    pf = pd.DataFrame({"ticker": ["A", "B", "C"], "quantity": [1, 2, 3], "currency": ["USD", "EUR", "USD"],
                       "issues": ["", "", ""]})
    h = risk.holdings(pf, panel, S).set_index("ticker")
    assert h.loc["A", "value"] == 12 and h.loc["A", "weight"] == 1.0
    assert "no FX series for EUR" in h.loc["B", "issues"] and pd.isna(h.loc["B", "weight"])
    assert "no market data" in h.loc["C", "issues"]
