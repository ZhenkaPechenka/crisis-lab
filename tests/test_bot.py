"""Stage 6: alert rules, dedup + cooldown, authorization and privacy. Telegram is mocked; nothing is sent."""
from unittest.mock import Mock

import pandas as pd
import pytest

from crisislab.alerts import bot as botlogic
from crisislab.alerts.rules import Alert, evaluate
from crisislab.alerts.state import Store, dispatch
from crisislab.alerts.telegram import Bot
from crisislab.config import load_settings

S = load_settings()  # demo mode: show_amounts is always False


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def fake_result(level="high", last_ret=-0.06, prices=(100, 120, 100), weights=(0.3, 0.7)):
    d = pd.bdate_range("2026-11-02", periods=len(prices))
    return {
        "index_returns": pd.DataFrame({"ticker": ["^KS11", "^GSPC"], "date": [d[-1], d[-1]], "ret": [last_ret, 0.01]}),
        "series": pd.Series(prices, index=d, dtype=float),
        "holdings": pd.DataFrame({"ticker": ["A.KS", "SPY"], "weight": list(weights), "country": ["KR", "US"],
                                  "currency": ["KRW", "USD"]}),
        "level": level, "score": 60.0,
        "breakdown": pd.DataFrame({"component": ["volatility"], "value": [0.3], "sub_score": [100.0],
                                   "weight": [0.2], "points": [20.0]}),
        "totals": pd.DataFrame({"kind": ["hypothetical", "historical"], "scenario": ["X", "Y"],
                                "return": [-0.2, -0.1], "most vulnerable": ["A.KS", ""]}),
    }


def test_rules_fire_on_thresholds():
    # portfolio 100 vs high 120 = -16.7 % (threshold 15 %);
    # SPY 70 % > 25 % position limit; US 70 % > 60 % country limit; non-USD 30 % < 70 % -> no FX alert
    rules = {(a.rule, a.subject) for a in evaluate(fake_result(), S, last_level="high")}
    assert not any(r == "index_drop" for r, _ in rules)  # index alerts were removed on request
    assert ("drawdown", "portfolio") in rules
    assert ("concentration", "position:SPY") in rules and ("concentration", "position:A.KS") in rules
    assert ("concentration", "country:US") in rules
    assert ("concentration", "foreign_currency") not in rules
    assert ("risk_class", "portfolio") not in rules  # level unchanged


def test_risk_class_change_and_first_run():
    assert any(a.rule == "risk_class" for a in evaluate(fake_result(level="very high"), S, last_level="high"))
    assert not any(a.rule == "risk_class" for a in evaluate(fake_result(), S, last_level=None))  # first run: no alert


def test_demo_messages_have_no_amounts():
    for a in evaluate(fake_result(prices=(1_000_000, 1_200_000, 900_000)), S, last_level=None):
        assert "000" not in a.text  # no absolute values, only percentages
    status = botlogic.reply_status(fake_result(prices=(1_000_000, 1_200_000, 900_000)), S)
    assert "Value:" not in status and "DEMO" in status


def test_dedup_and_cooldown(tmp_path):
    clock, send = Clock(), Mock()
    store, state = Store(tmp_path), {}
    a1 = Alert("index_drop", "^KS11", "2026-11-20", "KOSPI -6%")
    a2 = Alert("index_drop", "^KS11", "2026-11-21", "KOSPI -7%")
    out = dispatch([a1, a1], state, send, 3600, store, clock)
    assert [o for _, o in out] == ["sent", "duplicate"]
    clock.t += 1800
    assert dispatch([a2], state, send, 3600, store, clock)[0][1] == "cooldown"  # same rule+subject within 1 h
    clock.t += 1801
    assert dispatch([a2], state, send, 3600, store, clock)[0][1] == "sent"
    assert send.call_count == 2


def test_failed_send_is_retried_later(tmp_path):
    state = {}
    a = Alert("drawdown", "portfolio", "2026-11-20", "x")
    out = dispatch([a], state, Mock(side_effect=RuntimeError("down")), 3600, Store(tmp_path), Clock())
    assert out[0][1].startswith("error") and a.dedup_key not in state["sent"]


def test_send_log_has_no_private_text(tmp_path):
    store = Store(tmp_path)
    dispatch([Alert("concentration", "position:SECRET.KS", "d", "SECRET.KS is 40%")], {}, Mock(), 60, store, Clock())
    log = (tmp_path / "sent.log").read_text(encoding="utf-8")
    assert "SECRET" not in log and "40%" not in log and '"rule": "concentration"' in log


def test_unauthorized_chat_gets_no_reply(tmp_path):
    analysis = Mock()
    reply = botlogic.handle_command("/status", 999, {424242}, S, Store(tmp_path), analysis)
    assert reply is None and analysis.call_count == 0  # nothing computed, nothing sent


def test_pause_resume_and_check_respects_pause(tmp_path):
    store, allowed = Store(tmp_path), {1}
    assert "paused" in botlogic.handle_command("/pause", 1, allowed, S, store, Mock())
    send = Mock()
    assert botlogic.run_check(S, store, send, fake_result()) == [] and send.call_count == 0
    assert "resumed" in botlogic.handle_command("/resume", 1, allowed, S, store, Mock())
    assert botlogic.run_check(S, store, send, fake_result()) and send.call_count > 0


def test_commands_produce_text(tmp_path):
    store, r = Store(tmp_path), fake_result()
    for cmd in ("/status", "/risk", "/stress", "/alerts", "/help", "/status@ibkrobserverbot", "/list"):
        text = botlogic.handle_command(cmd, 1, {1}, S, store, lambda: r, fetch=lambda t, p: None)
        assert text and len(text) < 4096
    assert botlogic.handle_command("hello", 1, {1}, S, store, lambda: r) is None


def test_poll_answers_allowed_and_ignores_others(tmp_path):
    batches = iter([[{"update_id": 5, "message": {"chat": {"id": 1}, "text": "/alerts"}},
                     {"update_id": 6, "message": {"chat": {"id": 2}, "text": "/status"}}]])
    fake = Mock()
    fake.updates.side_effect = lambda offset, wait: next(batches, [])
    store = Store(tmp_path)
    n = botlogic.poll(fake, S, store, {1}, Mock(), max_seconds=0.5, wait=0)
    assert n == 1 and fake.send.call_args[0][0] == 1
    assert store.control()["offset"] == 7  # both updates acknowledged


def test_bot_repr_hides_token():
    assert "secret" not in repr(Bot("123:secret"))
    with pytest.raises(ValueError):
        Bot("")
