"""crisis-lab Telegram bot.

  python scripts/bot.py check [--dry-run] [--cached]   one alert check (for cron / Task Scheduler / systemd / Actions)
  python scripts/bot.py poll [--max-seconds N]          answer commands (portfolio, watchlist, charts, alerts)

Token and allowed chats: TELEGRAM_BOT_TOKEN, ALLOWED_CHAT_IDS in APIS.txt (or environment variables).
Mode: config.yaml `mode` or CRISISLAB_MODE. The public demo bot must run in demo mode (synthetic portfolio).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crisislab import keys, pipeline
from crisislab.alerts import bot as botlogic
from crisislab.alerts.state import Store
from crisislab.alerts.telegram import Bot
from crisislab.config import load_settings
from crisislab.net import use_os_trust_store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["check", "poll"])
    ap.add_argument("--dry-run", action="store_true", help="print alerts instead of sending (state not saved)")
    ap.add_argument("--cached", action="store_true", help="use stored prices instead of downloading fresh ones")
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args()

    use_os_trust_store()
    s = load_settings()
    store = Store(ROOT / s.raw["alerts"]["state_dir"])
    allowed = keys.allowed_chat_ids()
    if not allowed:
        sys.exit("ALLOWED_CHAT_IDS is empty: the bot would have nobody to talk to.")

    if args.action == "check":
        r = pipeline.analyze(s, live=not args.cached)
        if args.dry_run:
            from crisislab.alerts.rules import evaluate
            st = store.alerts()
            for al in evaluate(r, s, st.get("last_level")) + botlogic.watch_alerts(s, store):
                print(f"[{al.rule}] {al.text}")
            return
        bot = Bot(keys.get("TELEGRAM_BOT_TOKEN"))
        send_all = lambda text: [bot.send(c, f"Alert: {text}") for c in allowed]  # noqa: E731
        for al, outcome in botlogic.run_check(s, store, send_all, r, extra=botlogic.watch_alerts(s, store)):
            print(f"{outcome:10s} {al.rule}")
        return

    bot = Bot(keys.get("TELEGRAM_BOT_TOKEN"))
    cache: dict = {}

    def analysis() -> dict:  # recompute at most every 30 minutes
        if not cache or time.time() - cache["t"] > 1800:
            cache.update(r=pipeline.analyze(s, live=not args.cached), t=time.time())
        return cache["r"]

    n = botlogic.poll(bot, s, store, allowed, analysis, max_seconds=args.max_seconds)
    print(f"replies sent: {n}")


if __name__ == "__main__":
    main()
