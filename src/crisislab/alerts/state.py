"""Persistent bot state (data/state/, gitignored) and the alert dispatcher.

Two files so the polling loop and the scheduled check never overwrite each other's data:
  control.json  {"paused": bool, "offset": int}          written by the command loop
  alerts.json   {"cooldown": {key: ts}, "sent": [keys], "last_level": str}   written by the check
  sent.log      one JSON line per delivered/suppressed alert: time, rule, hashed key, outcome.
                No message text, tickers, amounts or chat ids (privacy).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable

from .cooldown import Cooldown
from .rules import Alert

MAX_SENT_KEYS = 1000


def _read(path: Path, default: dict) -> dict:
    try:
        return {**default, **json.loads(path.read_text(encoding="utf-8"))}
    except (FileNotFoundError, json.JSONDecodeError):
        return dict(default)


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)  # atomic on the same volume


class Store:
    def __init__(self, state_dir: Path):
        self.dir = Path(state_dir)

    def control(self) -> dict:
        return _read(self.dir / "control.json", {"paused": False, "offset": 0})

    def save_control(self, c: dict) -> None:
        _write(self.dir / "control.json", c)

    def alerts(self) -> dict:
        return _read(self.dir / "alerts.json", {"cooldown": {}, "sent": [], "last_level": None})

    def save_alerts(self, a: dict) -> None:
        a["sent"] = a["sent"][-MAX_SENT_KEYS:]
        _write(self.dir / "alerts.json", a)

    def log(self, rule: str, key: str, outcome: str, clock: Callable[[], float] = time.time) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        rec = {"ts": round(clock()), "rule": rule, "key": hashlib.sha256(key.encode()).hexdigest()[:12],
               "outcome": outcome}
        with open(self.dir / "sent.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def dispatch(alerts: list[Alert], state: dict, send: Callable[[str], object], cooldown_seconds: float,
             store: Store | None = None, clock: Callable[[], float] = time.time) -> list[tuple[Alert, str]]:
    """Send each alert at most once (dedup) and not more often than the cooldown per rule+subject.

    Returns (alert, outcome) with outcome in {"sent", "duplicate", "cooldown", "error: ..."}; mutates `state`.
    """
    cd = Cooldown(cooldown_seconds, clock=clock, state=state.setdefault("cooldown", {}))
    sent = state.setdefault("sent", [])
    results = []
    for al in alerts:
        if al.dedup_key in sent:
            outcome = "duplicate"
        elif not cd.allowed(al.cooldown_key):
            outcome = "cooldown"
        else:
            try:
                cd.try_send(al.cooldown_key, lambda: send(al.text))
                sent.append(al.dedup_key)
                outcome = "sent"
            except Exception as e:  # noqa: BLE001 - delivery failure is reported, alert stays unsent
                outcome = f"error: {type(e).__name__}"
        if store:
            store.log(al.rule, al.dedup_key, outcome, clock)
        results.append((al, outcome))
    return results
