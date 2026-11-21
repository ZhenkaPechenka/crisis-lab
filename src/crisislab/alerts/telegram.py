"""Minimal Telegram Bot API client (sendMessage, getUpdates) over HTTPS. The token is never logged."""
from __future__ import annotations

import requests

API = "https://api.telegram.org/bot{token}/{method}"
LIMIT = 4096  # Telegram message length limit


class TelegramError(RuntimeError):
    pass


class Bot:
    def __init__(self, token: str, session: requests.Session | None = None, timeout: float = 30):
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is empty (set it in APIS.txt)")
        self._token = token
        self.http = session or requests.Session()
        self.timeout = timeout

    def __repr__(self) -> str:  # keep the token out of tracebacks and logs
        return "Bot(token=***)"

    def _call(self, method: str, params: dict, http_timeout: float | None = None) -> dict | list:
        try:
            r = self.http.post(API.format(token=self._token, method=method), json=params,
                               timeout=http_timeout or self.timeout)
            body = r.json()
        except (requests.RequestException, ValueError) as e:
            raise TelegramError(f"{method}: {type(e).__name__}") from None  # no URL (it contains the token)
        if not body.get("ok"):
            raise TelegramError(f"{method}: {body.get('description', 'error')}")
        return body["result"]

    def send(self, chat_id: int, text: str) -> None:
        for i in range(0, len(text), LIMIT):
            self._call("sendMessage", {"chat_id": chat_id, "text": text[i:i + LIMIT],
                                       "disable_web_page_preview": True})

    def send_photo(self, chat_id: int, png: bytes, caption: str = "") -> None:
        try:
            r = self.http.post(API.format(token=self._token, method="sendPhoto"),
                               data={"chat_id": chat_id, "caption": caption[:1024]},
                               files={"photo": ("chart.png", png, "image/png")}, timeout=60)
            body = r.json()
        except (requests.RequestException, ValueError) as e:
            raise TelegramError(f"sendPhoto: {type(e).__name__}") from None
        if not body.get("ok"):
            raise TelegramError(f"sendPhoto: {body.get('description', 'error')}")

    def updates(self, offset: int, wait: int = 25) -> list[dict]:
        """Long polling: Telegram holds the request up to `wait` seconds until a message arrives."""
        return self._call("getUpdates", {"offset": offset, "timeout": wait, "allowed_updates": ["message"]},
                          http_timeout=wait + 10)
