"""Deduplicate alerts: the same alert key is not sent again within the cooldown window.

The clock is injectable so the logic can be tested without waiting or sending anything.
State is a plain dict {key: last_sent_ts}; persistence (JSON in data/state/) comes in stage 6.
"""
from __future__ import annotations

import time
from typing import Callable


class Cooldown:
    def __init__(self, seconds: float, clock: Callable[[], float] = time.time,
                 state: dict[str, float] | None = None):
        if seconds < 0:
            raise ValueError("cooldown must be >= 0")
        self.seconds = seconds
        self.clock = clock
        self.state: dict[str, float] = state if state is not None else {}

    def allowed(self, key: str) -> bool:
        last = self.state.get(key)
        return last is None or self.clock() - last >= self.seconds

    def mark(self, key: str) -> None:
        self.state[key] = self.clock()

    def try_send(self, key: str, send: Callable[[], object]) -> bool:
        """Call `send` only if allowed; record the time only when it succeeds."""
        if not self.allowed(key):
            return False
        send()
        self.mark(key)
        return True
