"""Event-study SQL on a tiny synthetic market where every answer can be computed by hand."""
import pandas as pd
import pytest

from crisislab.config import load_settings
from crisislab.events import run

DATES = pd.bdate_range("2026-01-05", periods=10)
FAR = pd.Timestamp("2099-01-01")


def series(ticker, closes, volume=1000, opens=None):
    return pd.DataFrame({
        "date": DATES, "ticker": ticker, "open": opens or [c * 1.001 for c in closes],
        "high": [c * 1.01 for c in closes], "low": [c * 0.99 for c in closes],
        "close": closes, "adj_close": closes, "volume": volume, "fetched_on": FAR,
    })


@pytest.fixture
def result(tmp_path):
    # KOSPI: day -1 = 100, day 0 = 94 (-6 %), trough 90 on day +1, back above 100 on day +3.
    ks = series("^KS11", [100, 100, 100, 100, 94, 90, 92, 101, 102, 103])
    krw = series("KRW=X", [1000, 1000, 1000, 1000, 1010, 1020, 1000, 990, 990, 990], volume=0)
    # S&P: -3 % in the session before day 0 (dated 2026-01-08) -> "global"
    spx = series("^GSPC", [100, 100, 100, 97, 97, 97, 97, 97, 97, 97])
    sox = series("^SOX", [100] * 10, volume=0)
    p = tmp_path / "prices.parquet"
    pd.concat([ks, krw, spx, sox]).to_parquet(p, index=False)
    return run(load_settings(), prices_path=p)


def test_one_episode_with_hand_computed_metrics(result):
    ep = result["episodes"]
    assert len(ep) == 1
    e = ep.iloc[0]
    assert str(pd.Timestamp(e["day0"]).date()) == "2026-01-09"
    assert e["day0_ret"] == pytest.approx(-0.06)
    assert e["depth"] == pytest.approx(-0.10)          # 90 / 100 - 1
    assert e["days_to_trough"] == 1
    assert e["days_to_recovery"] == 3                  # 101 >= 100 on day +3
    assert e["fx_change_day0"] == pytest.approx(0.01)  # 1010 / 1000 - 1, KRW weaker
    assert e["fx_max_weakening"] == pytest.approx(0.02)
    assert not e["window_complete"]                    # only 5 days observed after day 0
    assert e["primary_label"] == "global"
    assert "currency stress" in e["labels"]


def test_paths_rebased_to_day_minus_one(result):
    p = result["paths"].set_index("k")
    assert p.loc[-1, "index_level"] == pytest.approx(100)
    assert p.loc[1, "index_level"] == pytest.approx(90)
    assert p.loc[-1, "fx_level"] == pytest.approx(100)


def test_placeholder_bar_is_excluded(tmp_path):
    ks = series("^KS11", [100, 100, 100, 100, 94, 90, 92, 101, 102, 103])
    ks.loc[2, ["open", "high", "low", "close", "adj_close"]] = 50.0  # filler bar O=H=L=C, no volume
    ks.loc[2, "volume"] = 0
    p = tmp_path / "prices.parquet"
    ks.to_parquet(p, index=False)
    out = run(load_settings(), prices_path=p)
    flags = out["flags"]
    assert flags.loc[flags["ticker"] == "^KS11", "flag"].tolist() == ["placeholder_bar"]
    assert len(out["episodes"]) == 1  # the fake 100 -> 50 -> 100 swing does not create crash days
