"""Watchlist: validation, sharp moves, N-day breakouts, price text and chart. Yahoo and Telegram are mocked."""
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from crisislab import watch as wl
from crisislab.alerts import bot as botlogic
from crisislab.alerts.state import Store
from crisislab.config import load_settings

S = load_settings()
CFG = S.raw["watch"]


def quote(closes, ticker="AAA", kind="default", volume=100.0):
    d = pd.bdate_range("2025-01-01", periods=len(closes))
    c = pd.Series(closes, index=d, dtype=float)
    bars = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": volume}, index=d)
    return wl.Quote(ticker, bars, "USD", kind, f"{ticker} Inc")


def test_sharp_move_up_and_down():
    up = {a.rule: a for a in wl.rules(quote([100] * 30 + [106]), {}, CFG)}
    assert "watch_move" in up and "+6.0%" in up["watch_move"].text          # 6 % >= default 5 %
    assert not [a for a in wl.rules(quote([100] * 30 + [104]), {}, CFG) if a.rule == "watch_move"]
    down = [a for a in wl.rules(quote([100] * 30 + [93]), {}, CFG) if a.rule == "watch_move"]
    assert down and "dropped" in down[0].text


def test_crypto_and_custom_thresholds():
    q = quote([100] * 30 + [106], kind="crypto")
    assert not [a for a in wl.rules(q, {}, CFG) if a.rule == "watch_move"]           # crypto default 8 %
    assert [a for a in wl.rules(q, {"move_pct": 3}, CFG) if a.rule == "watch_move"]  # user threshold 3 %


def test_breakouts_need_full_history():
    # 25 bars of 100, then 103: above the 20-day high (101 = 100 x 1.01); no 252-day check (not enough history)
    hits = {(a.rule, a.subject) for a in wl.rules(quote([100] * 25 + [103]), {}, CFG)}
    assert ("watch_high", "AAA:20") in hits and ("watch_high", "AAA:252") not in hits
    lows = {(a.rule, a.subject) for a in wl.rules(quote([100] * 25 + [97]), {}, CFG)}
    assert ("watch_low", "AAA:20") in lows


def test_snapshot_math():
    s = wl.snapshot(quote([100] * 30 + [110]))
    assert s["day"] == pytest.approx(0.10) and s["last"] == 110
    assert s["high_252"] == pytest.approx(101)  # previous bars only


def test_watch_command_validates_and_stores(tmp_path):
    store = Store(tmp_path)
    fetch = lambda t, p: quote([1, 2], ticker=t, kind="crypto") if t == "BTC-USD" else None  # noqa: E731
    msg = botlogic.handle_command("/watch btc-usd 7", 1, {1}, S, store, Mock(), fetch=fetch)
    assert "Watching BTC-USD" in msg and "±7%" in msg
    assert "Yahoo has no data" in botlogic.handle_command("/watch NOPE", 1, {1}, S, store, Mock(), fetch=fetch)
    assert list(wl.Watchlist(tmp_path).load()) == ["BTC-USD"]  # the unknown ticker was not added
    assert "between 0 and 100" in botlogic.handle_command("/watch BTC-USD abc", 1, {1}, S, store, Mock(), fetch=fetch)
    assert "Removed" in botlogic.handle_command("/unwatch BTC-USD", 1, {1}, S, store, Mock(), fetch=fetch)
    assert wl.Watchlist(tmp_path).load() == {}


def test_watchlist_limit(tmp_path):
    items = {f"T{i}": {} for i in range(CFG["max_tickers"])}
    wl.Watchlist(tmp_path).save(items)
    msg = botlogic.handle_command("/watch NEW", 1, {1}, S, Store(tmp_path), Mock(), fetch=lambda t, p: quote([1, 2]))
    assert "full" in msg


def test_price_and_chart(tmp_path):
    q = quote(list(np.linspace(100, 130, 300)), ticker="AAPL")
    bench = quote(list(np.linspace(100, 110, 300)), ticker="^GSPC")
    fetch = lambda t, p: bench if t == "^GSPC" else q  # noqa: E731
    text = botlogic.handle_command("/price AAPL", 1, {1}, S, Store(tmp_path), Mock(), fetch=fetch)
    assert "AAPL" in text and "S&P 500" in text and "not investment advice" in text
    photo = botlogic.handle_command("/chart AAPL 1y", 1, {1}, S, Store(tmp_path), Mock(), fetch=fetch)
    assert isinstance(photo, botlogic.Photo) and photo.png[:8] == b"\x89PNG\r\n\x1a\n"
    assert "Period must be" in botlogic.handle_command("/chart AAPL 7y", 1, {1}, S, Store(tmp_path), Mock(), fetch=fetch)


def test_chart_without_volume_has_single_panel():
    png = wl.chart_png(quote(list(np.linspace(1, 2, 100)), volume=0.0), None, "3mo")
    assert png[:4] == b"\x89PNG"


def test_watch_alerts_go_through_check(tmp_path):
    store = Store(tmp_path)
    wl.Watchlist(tmp_path).save({"AAA": {"kind": "default"}})
    alerts = botlogic.watch_alerts(S, store, fetch=lambda t, p: quote([100] * 30 + [90]))
    assert {a.rule for a in alerts} >= {"watch_move", "watch_low"}


def test_poll_sends_photo_for_chart(tmp_path):
    batches = iter([[{"update_id": 1, "message": {"chat": {"id": 1}, "text": "/chart AAA"}}]])
    fake = Mock()
    fake.updates.side_effect = lambda offset, wait: next(batches, [])
    botlogic.poll(fake, S, Store(tmp_path), {1}, Mock(), max_seconds=0.5, wait=0,
                  fetch=lambda t, p: quote(list(np.linspace(1, 2, 300)), ticker=t))
    assert fake.send_photo.call_count == 1 and fake.send.call_count == 0
