"""Load config.yaml and resolve the run mode (demo | private)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
MODES = ("demo", "private")


@dataclass(frozen=True)
class Settings:
    raw: dict[str, Any]
    mode: str

    def path(self, key: str) -> Path:
        return ROOT / self.raw["data"][key]

    @property
    def portfolio_path(self) -> Path:
        if self.mode == "private":
            return self.path("private_dir") / "portfolio.csv"
        return self.path("demo_dir") / "portfolio_demo.csv"

    @property
    def prices_path(self) -> Path:
        return self.path("demo_dir") / "prices.parquet"

    @property
    def show_amounts(self) -> bool:
        # Absolute amounts never appear in demo mode.
        return self.mode == "private" and bool(self.raw["alerts"].get("show_amounts"))

    def all_market_tickers(self) -> list[str]:
        m = self.raw["markets"]
        return [v["ticker"] for group in ("indices", "fx", "controls") for v in m[group].values()]


@lru_cache(maxsize=4)
def load_settings(path: str | None = None) -> Settings:
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    mode = os.environ.get("CRISISLAB_MODE", raw.get("mode", "demo")).lower()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return Settings(raw=raw, mode=mode)
