import re

import duckdb
import pytest

from crisislab import keys
from crisislab.config import ROOT, load_settings
from crisislab.db import connect

REQUIRED_IGNORES = [".env", "APIS.txt", "data/private/", "data/raw/", ".certs/"]


@pytest.fixture
def fresh_settings():
    load_settings.cache_clear()
    yield
    load_settings.cache_clear()


def test_config_loads():
    s = load_settings()
    assert s.mode in ("demo", "private")
    assert "^KS11" in s.all_market_tickers()


def test_demo_never_shows_amounts(monkeypatch, fresh_settings):
    monkeypatch.setenv("CRISISLAB_MODE", "demo")
    s = load_settings()
    assert not s.show_amounts
    assert "data/demo" in s.portfolio_path.as_posix()


def test_private_portfolio_lives_in_private_dir(monkeypatch, fresh_settings):
    monkeypatch.setenv("CRISISLAB_MODE", "private")
    assert "data/private" in load_settings().portfolio_path.as_posix()


def test_gitignore_covers_secrets_and_private_data():
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for pattern in REQUIRED_IGNORES:
        assert pattern in lines, pattern


def test_keys_parser(tmp_path):
    (tmp_path / "APIS.txt").write_text("# comment\nECOS_API_KEY=abc  # note\nEVDS_API_KEY=\n", encoding="utf-8")
    keys.load.cache_clear()
    got = keys.load(tmp_path)
    keys.load.cache_clear()
    assert got.get("ECOS_API_KEY") == "abc"
    assert "EVDS_API_KEY" not in got


def test_demo_files_contain_no_tokens():
    token = re.compile(r"\d{8,10}:[A-Za-z0-9_-]{35}")  # Telegram bot token shape
    for f in (ROOT / "data" / "demo").glob("*.csv"):
        assert not token.search(f.read_text(encoding="utf-8")), f


def test_sql_returns_view_on_tiny_table(tmp_path):
    # close 100 -> 110 -> 99: returns NULL, +10 %, -10 %
    p = tmp_path / "p.parquet"
    duckdb.sql("""SELECT * FROM (VALUES
        (DATE '2026-01-01','X',0,0,0,100.0,100.0,10,DATE '2099-01-01'),
        (DATE '2026-01-02','X',0,0,0,110.0,110.0,20,DATE '2099-01-01'),
        (DATE '2026-01-05','X',0,0,0, 99.0, 99.0,30,DATE '2099-01-01'))
        t(date,ticker,open,high,low,close,adj_close,volume,fetched_on)""").write_parquet(str(p))
    df = connect(p).execute("SELECT ret, rel_volume_20d FROM returns ORDER BY date").df()
    assert df["ret"].iloc[1:].tolist() == pytest.approx([0.10, -0.10])
    # day 3 volume 30 vs mean of previous two days (10, 20) = 15 -> 2.0
    assert df["rel_volume_20d"].iloc[2] == pytest.approx(2.0)
