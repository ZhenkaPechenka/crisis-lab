"""Offline tests for the stock screener (no Yahoo requests)."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from crisislab import screener as SC
from crisislab.config import load_settings

S = load_settings()


def q(symbol, name, region, exchange, currency, fin_cur, cap, price=10.0, vol=1e6, pe=10.0, dy=4.0):
    return {"symbol": symbol, "longName": name, "_region": region, "exchange": exchange, "currency": currency,
            "financialCurrency": fin_cur, "marketCap": cap, "regularMarketPrice": price, "averageDailyVolume3Month": vol,
            "trailingPE": pe, "dividendYield": dy, "quoteType": "EQUITY"}


FX = {"USD": 1.0, "EUR": 1.1, "GBP": 1.3, "JPY": 0.0067}


def test_fields_are_valid_yfinance_screener_fields():
    SC._check_fields()


def test_excluded_regions_not_queried():
    allowed = SC.allowed_regions(S)
    assert not {"cn", "hk", "ru", "za", "eg"} & set(allowed) and "us" in allowed and "tw" in allowed


def test_tidy_drops_secondary_listings_excluded_currencies_and_duplicates():
    raw = [q("PC60.F", "PetroChina Company Limited", "de", "FRA", "EUR", "CNY", 4e11),
           q("SHEL", "Shell plc", "us", "NYQ", "USD", "USD", 2.7e11, vol=5e6),
           q("SHEL.L", "Shell plc", "gb", "LSE", "GBp", "USD", 2.0e13, price=2500, vol=1e6),
           q("XYZ.ME", "Some Russian Co", "us", "NYQ", "USD", "RUB", 5e10),
           q("7203.T", "Toyota Motor Corporation", "jp", "JPX", "JPY", "JPY", 4.0e13)]
    out = SC.tidy(raw, S, FX)
    assert list(out["symbol"]) == ["SHEL", "7203.T"]          # Frankfurt + CNY, RUB dropped; Shell once
    toyota = out.set_index("symbol").loc["7203.T"]
    assert toyota.market_cap_usd == pytest.approx(4.0e13 * 0.0067)


def test_sub_units_are_converted():
    assert SC.unit("GBp", S.raw["screener"]["subunits"]) == ("GBP", 100.0)
    assert SC.unit("ILA", S.raw["screener"]["subunits"]) == ("ILS", 100.0)
    out = SC.tidy([q("BP.L", "BP p.l.c.", "gb", "LSE", "GBp", "USD", 6.0e12)], S, FX)   # 6e12 pence
    assert out.market_cap_usd.iloc[0] == pytest.approx(6.0e12 / 100 * 1.3)


def test_country_exclusion_includes_africa():
    assert SC.excluded_country("China", S) and SC.excluded_country("Hong Kong", S)
    assert SC.excluded_country("Russia", S) and SC.excluded_country("Nigeria", S) and SC.excluded_country("Egypt", S)
    assert not SC.excluded_country("Taiwan", S) and not SC.excluded_country("Spain", S)
    assert not SC.excluded_country(None, S)


def test_news_summary_counts_recent_items_and_flags_words():
    now = dt.datetime(2026, 11, 30, tzinfo=dt.timezone.utc)
    items = [{"content": {"title": "Regulator opens probe into XYZ accounting", "pubDate": "2026-11-29T10:00:00Z",
                          "canonicalUrl": {"url": "https://example.com/a"}, "provider": {"displayName": "Wire"}}},
             {"content": {"title": "XYZ announces share repurchase", "pubDate": "2026-11-27T10:00:00Z"}},
             {"content": {"title": "Old lawsuit story", "pubDate": "2026-10-01T10:00:00Z"}}]
    flags = S.raw["screener"]["news_flags"]
    r = SC.news_summary(items, 7, flags, now=now)
    assert r["news_recent"] == 2
    assert r["news_risk_words"] == "probe" and "lawsuit" not in r["news_risk_words"]   # old item ignored
    assert r["news_positive_words"] == "share repurchase"
    assert r["latest_headline"].startswith("Regulator") and r["latest_url"] == "https://example.com/a"
    assert SC.news_summary([], 7, flags, now=now)["news_recent"] == 0


def test_quality_notes():
    notes = SC.quality_notes({"dividend_yield": 12.0, "pe": np.nan, "enterpriseToEbitda": 80, "payoutRatio": 150,
                              "listing": "foreign"})
    assert notes == ["dividend yield above 10%", "no trailing P/E in the quote", "profile EV/EBITDA out of range",
                     "pays out more than it earns", "foreign listing"]
    assert SC.quality_notes({"dividend_yield": 4.0, "pe": 9.0, "enterpriseToEbitda": 7, "payoutRatio": 40,
                             "listing": "home"}) == []


def test_query_has_only_the_limits_that_are_set():
    f = SC.Filters(pe_min=None, pe_max=12, dividend_yield_min=None, ev_ebitda_max=None, roe_min=10,
                   net_debt_ebitda_max=None, revenue_growth_min=None, sectors=("Energy",))
    text = str(SC.query(f, "es", 1e9).to_dict())
    assert "peratio.lasttwelvemonths" in text and "returnonequity.lasttwelvemonths" in text
    assert "forward_dividend_yield" not in text and "netdebtebitda" not in text and "Energy" in text
    assert SC.Filters.defaults(S).key() == SC.Filters.defaults(S).key()
