"""Bot logic: command replies, the scheduled alert check and the long-polling loop.

Only chats listed in ALLOWED_CHAT_IDS get replies or alerts; updates from any other chat are ignored silently
(no reply, nothing logged except a counter). Messages show percentages; absolute amounts only in private mode
with alerts.show_amounts: true.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from ..config import Settings
from .. import watch as wl
from .rules import DISCLAIMER, evaluate
from .state import Store, dispatch

COMMANDS = ("/status", "/risk", "/stress", "/alerts", "/pause", "/resume", "/watch", "/unwatch", "/list",
            "/price", "/chart", "/help")


@dataclass
class Photo:
    png: bytes
    caption: str


def _header(s: Settings) -> str:
    return "DEMO (synthetic portfolio)" if s.mode == "demo" else "PRIVATE portfolio"


def _pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:+.{nd}f}%"


def reply_status(r: dict, s: Settings) -> str:
    series = r["series"]
    day = float(series.iloc[-1] / series.iloc[-2] - 1) if len(series) > 1 else float("nan")
    window = s.raw["alerts"]["drawdown_window_days"]
    dd = float(series.iloc[-1] / series.tail(window + 1).max() - 1)
    lines = [f"{_header(s)}, as of {series.index[-1].date()}",
             f"Portfolio: {_pct(day, 2)} on the day, {_pct(dd)} from its {window}-day high",
             f"Risk class: {r['level']} ({r['score']:.0f}/100)"]
    if s.show_amounts:
        lines.append(f"Value: {series.iloc[-1]:,.0f} {s.raw['portfolio']['base_currency']}")
    lines += [DISCLAIMER]
    return "\n".join(lines)


def reply_risk(r: dict, s: Settings) -> str:
    rows = [f"  {b.component}: {b.value:.3g} → {b.sub_score:.0f} pts × {b.weight} = {b.points:.1f}"
            for b in r["breakdown"].itertuples()]
    return "\n".join([f"{_header(s)}: risk class {r['level']} ({r['score']:.0f}/100)",
                      "metric: value → sub-score × weight = points", *rows,
                      "Anchors and weights: config.yaml → risk_score. The class depends on them.", DISCLAIMER])


def reply_stress(r: dict, s: Settings, n: int = 3) -> str:
    t = r["totals"]
    out = [f"{_header(s)}: stress tests (portfolio return)"]
    for kind in ("hypothetical", "historical"):
        worst = t[t["kind"] == kind].nsmallest(n, "return")
        out.append(f"Worst {kind}:")
        out += [f"  {x.scenario}: {_pct(x['return'])}; most hit: {x['most vulnerable'] or '—'}"
                for _, x in worst.iterrows()]
    out += ["Linear betas understate crisis losses.", DISCLAIMER]
    return "\n".join(out)


def reply_alerts(s: Settings, paused: bool, watch_items: dict | None = None) -> str:
    a, w = s.raw["alerts"], s.raw["watch"]
    lim = a["concentration_limits"]
    watch_items = watch_items or {}
    return "\n".join([
        f"Automatic alerts: {'PAUSED' if paused else 'on'} ({_header(s)})",
        "Portfolio:",
        f"• ≥ {a['portfolio_drawdown_pct']}% below its {a['drawdown_window_days']}-day high",
        "• Risk class change",
        f"• Concentration: position > {100 * lim['position']:.0f}%, country > {100 * lim['country']:.0f}%, "
        f"non-{s.raw['portfolio']['base_currency']} > {100 * lim['foreign_currency']:.0f}%",
        f"• Daily summary: {'on' if a.get('daily_summary') else 'off'}",
        f"Watchlist ({len(watch_items)} tickers):",
        f"• Sharp move vs previous close: ±{w['move_pct']['default']:g}% (crypto ±{w['move_pct']['crypto']:g}%), "
        "or your own threshold per ticker",
        f"• New high / low over {', '.join(str(n) for n in w['breakout_days'])} trading days",
        f"Same alert at most once per {a['cooldown_hours']} h. Amounts: {'on' if s.show_amounts else 'off (% only)'}.",
    ])


HELP = ("Portfolio: /status, /risk, /stress. Watchlist: /watch TICKER [move%], /unwatch TICKER, /list, "
        "/price TICKER, /chart TICKER [1mo|3mo|6mo|1y|2y|5y]. Alerts: /alerts, /pause, /resume. "
        "Tickers as on Yahoo Finance: AAPL, 005930.KS, BTC-USD, ETH-USD.")


def handle_command(text: str, chat_id: int, allowed: set[int], s: Settings, store: Store,
                   analysis: Callable[[], dict], fetch: Callable = wl.fetch) -> str | Photo | None:
    """Reply for one incoming message, or None to stay silent (unauthorized chat / not a command)."""
    if chat_id not in allowed:
        return None
    parts = (text or "").strip().split()
    if not parts:
        return None
    cmd, args = parts[0].split("@")[0].lower(), parts[1:]
    w = s.raw["watch"]
    watchlist = wl.Watchlist(store.dir)
    if cmd in ("/start", "/help"):
        return f"{_header(s)} crisis-lab bot.\n{HELP}\n{DISCLAIMER}"
    if cmd in ("/pause", "/resume"):
        c = store.control()
        c["paused"] = cmd == "/pause"
        store.save_control(c)
        return "Automatic alerts paused. Commands still work." if c["paused"] else "Automatic alerts resumed."
    if cmd == "/alerts":
        return reply_alerts(s, store.control()["paused"], watchlist.load())
    if cmd in ("/status", "/risk", "/stress"):
        r = analysis()
        return {"/status": reply_status, "/risk": reply_risk, "/stress": reply_stress}[cmd](r, s)
    if cmd == "/list":
        items = watchlist.load()
        if not items:
            return "Watchlist is empty. Add a ticker: /watch AAPL or /watch BTC-USD"
        lines = ["Watchlist (day change vs previous close):"]
        for t, it in items.items():
            q = fetch(t, "1mo")
            day = wl.snapshot(q)["day"] if q else float("nan")
            thr = wl.move_threshold(it, w, it.get("kind", "default"))
            lines.append(f"  {t}: {'n/a' if pd.isna(day) else _pct(day, 2)} (alert ±{thr:g}%)")
        return "\n".join(lines)
    if cmd in ("/watch", "/unwatch", "/price", "/chart") and not args:
        return f"Usage: {cmd} TICKER" + (" [move%]" if cmd == "/watch" else "") + \
            (" [1mo|3mo|6mo|1y|2y|5y]" if cmd == "/chart" else "")
    if cmd == "/unwatch":
        items, t = watchlist.load(), wl.normalize(args[0])
        if items.pop(t, None) is None:
            return f"{t} is not in the watchlist."
        watchlist.save(items)
        return f"Removed {t}."
    if cmd == "/watch":
        items, t = watchlist.load(), wl.normalize(args[0])
        if t not in items and len(items) >= w["max_tickers"]:
            return f"Watchlist is full ({w['max_tickers']} tickers). Remove one with /unwatch."
        move = None
        if len(args) > 1:
            try:
                move = float(args[1].rstrip("%").replace(",", "."))
                assert 0 < move <= 100
            except (ValueError, AssertionError):
                return "Threshold must be a number of percent between 0 and 100, e.g. /watch BTC-USD 7"
        q = fetch(t, "1mo")
        if q is None:
            return (f"Yahoo has no data for {t}. Use the Yahoo Finance symbol: AAPL, 005930.KS, THYAO.IS, "
                    "BTC-USD, ETH-USD.")
        items[t] = {"kind": q.kind, "currency": q.currency, "name": q.name, "move_pct": move}
        watchlist.save(items)
        thr = wl.move_threshold(items[t], w, q.kind)
        return (f"Watching {t}{' — ' + q.name if q.name else ''} ({q.kind}, {q.currency}). "
                f"Alerts: move ±{thr:g}% vs previous close, new {', '.join(map(str, w['breakout_days']))}-day high/low.")
    if cmd == "/price":
        t = wl.normalize(args[0])
        q = fetch(t, "2y")
        if q is None:
            return f"Yahoo has no data for {t}."
        return wl.price_text(q, fetch(w["benchmark"], "2y"))
    if cmd == "/chart":
        t = wl.normalize(args[0])
        period = args[1].lower() if len(args) > 1 else w["chart_default"]
        if period not in w["chart_periods"]:
            return f"Period must be one of: {', '.join(w['chart_periods'])}"
        q = fetch(t, "5y" if period == "5y" else "2y")
        if q is None:
            return f"Yahoo has no data for {t}."
        bench = fetch(w["benchmark"], "5y" if period == "5y" else "2y")
        return Photo(wl.chart_png(q, bench, period, w["volume_avg_days"]),
                     f"{t} vs S&P 500, {period}. Volume colors = day up/down (Yahoo has no buy/sell split).")
    return HELP if cmd.startswith("/") else None


def watch_alerts(s: Settings, store: Store, fetch: Callable = wl.fetch) -> list:
    alerts = []
    for t, item in wl.Watchlist(store.dir).load().items():
        q = fetch(t, "2y")
        if q is not None:
            alerts += wl.rules(q, item, s.raw["watch"])
    return alerts


def run_check(s: Settings, store: Store, send_all: Callable[[str], object], r: dict,
              clock: Callable[[], float] = time.time, extra: list | None = None) -> list:
    """Evaluate portfolio rules (+ `extra` watchlist alerts) and dispatch. Does nothing while paused."""
    if store.control()["paused"]:
        store.log("check", "paused", "skipped", clock)
        return []
    st = store.alerts()
    alerts = evaluate(r, s, st.get("last_level")) + list(extra or [])
    results = dispatch(alerts, st, send_all, s.raw["alerts"]["cooldown_hours"] * 3600, store, clock)
    st["last_level"] = r["level"]
    store.save_alerts(st)
    return results


def poll(bot, s: Settings, store: Store, allowed: set[int], analysis: Callable[[], dict],
         max_seconds: float | None = None, wait: int = 25, fetch: Callable = wl.fetch) -> int:
    """Long-polling loop answering commands. Returns the number of replies sent."""
    start, replies, ignored = time.time(), 0, 0
    while max_seconds is None or time.time() - start < max_seconds:
        c = store.control()
        for u in bot.updates(c["offset"], wait=wait):
            c["offset"] = u["update_id"] + 1
            msg = u.get("message") or {}
            chat = (msg.get("chat") or {}).get("id")
            try:
                text = handle_command(msg.get("text", ""), chat, allowed, s, store, analysis, fetch=fetch)
            except Exception as e:  # noqa: BLE001 - keep the loop alive, tell the owner what failed
                text = f"Error while computing the answer: {type(e).__name__}" if chat in allowed else None
            if text is None:
                ignored += chat not in allowed
                continue
            if isinstance(text, Photo):
                bot.send_photo(chat, text.png, text.caption)
            else:
                bot.send(chat, text)
            replies += 1
            c = {**store.control(), "offset": c["offset"]}  # keep a /pause written just above
        store.save_control(c)
    if ignored:
        store.log("poll", "unauthorized", f"ignored {ignored}")
    return replies
