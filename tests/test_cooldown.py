"""Cooldown logic with a fake clock and a mock sender: nothing is sent anywhere."""
from unittest.mock import Mock

import pytest

from crisislab.alerts.cooldown import Cooldown


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_same_alert_blocked_within_cooldown():
    clock, send = FakeClock(), Mock()
    cd = Cooldown(60, clock=clock)
    assert cd.try_send("index_drop:KOSPI", send)
    clock.t = 59
    assert not cd.try_send("index_drop:KOSPI", send)
    clock.t = 60
    assert cd.try_send("index_drop:KOSPI", send)
    assert send.call_count == 2


def test_different_keys_are_independent():
    clock, send = FakeClock(), Mock()
    cd = Cooldown(60, clock=clock)
    assert cd.try_send("a", send) and cd.try_send("b", send)
    assert send.call_count == 2


def test_failed_send_is_not_recorded():
    cd = Cooldown(60, clock=FakeClock())
    with pytest.raises(RuntimeError):
        cd.try_send("a", Mock(side_effect=RuntimeError("network")))
    assert cd.allowed("a")  # the alert was never delivered, so a retry is allowed
