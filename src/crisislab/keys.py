"""Read API keys. Order: APIS.txt, then .env, then environment variables (highest).

Values are never printed or logged; use `has()` / `describe()` for status output.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from .config import ROOT

KEYS = ("ECOS_API_KEY", "EVDS_API_KEY", "FRED_API_KEY", "KRX_ID", "KRX_PW",
        "TELEGRAM_BOT_TOKEN", "ALLOWED_CHAT_IDS")
FILES = ("APIS.txt", ".env")


def _parse(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split(" #", 1)[0].strip().strip('"').strip("'")
        if v:
            out[k.strip()] = v
    return out


@lru_cache(maxsize=1)
def load(root: Path = ROOT) -> dict[str, str]:
    merged: dict[str, str] = {}
    for name in FILES:
        merged.update(_parse(root / name))
    merged.update({k: os.environ[k] for k in KEYS if os.environ.get(k)})
    return merged


def get(name: str) -> str | None:
    return load().get(name)


def has(name: str) -> bool:
    return bool(get(name))


def describe() -> dict[str, str]:
    return {k: ("set" if has(k) else "missing") for k in KEYS}


def allowed_chat_ids() -> set[int]:
    raw = get("ALLOWED_CHAT_IDS") or ""
    return {int(x) for x in raw.replace(" ", "").split(",") if x.lstrip("-").isdigit()}
