import numpy as np
import pandas as pd
import pytest

from crisislab.after_crash import block_bootstrap_means, cluster_bootstrap_means, summarize
from crisislab.config import load_settings
from crisislab.events import forward_returns


def test_cluster_bootstrap_constant_values_has_zero_width():
    rng = np.random.default_rng(0)
    b = cluster_bootstrap_means(np.full(6, 0.02), np.array([1, 1, 2, 2, 3, 3]), 500, rng)
    assert np.allclose(b, 0.02)


def test_cluster_bootstrap_resamples_whole_clusters():
    # cluster 1 = {0, 0}, cluster 2 = {1}: pooled means can only be 0, 1/3, 1/2... never e.g. 0.25
    rng = np.random.default_rng(1)
    b = cluster_bootstrap_means(np.array([0.0, 0.0, 1.0]), np.array([1, 1, 2]), 2000, rng)
    assert set(np.round(b, 6)) <= {0.0, round(1 / 3, 6), 1.0}


def test_block_bootstrap_mean_centered():
    rng = np.random.default_rng(2)
    v = np.arange(100, dtype=float)
    b = block_bootstrap_means(v, 10, 4000, rng)
    assert b.mean() == pytest.approx(v.mean(), rel=0.05)


def test_forward_returns_sql(tmp_path):
    dates = pd.bdate_range("2026-01-05", periods=30)
    closes = [100.0] * 5 + [94.0] + [94.0 * (1.01 ** i) for i in range(1, 25)]  # crash on day 5, then +1 %/day
    df = pd.DataFrame({"date": dates, "ticker": "^KS11", "open": closes, "high": closes, "low": closes,
                       "close": closes, "adj_close": closes, "volume": 1000, "fetched_on": pd.Timestamp("2099-01-01")})
    p = tmp_path / "p.parquet"
    df.to_parquet(p, index=False)
    fr = forward_returns(load_settings(), prices_path=p)
    crash = fr[fr["is_crash_day"]].iloc[0]
    assert crash["ret"] == pytest.approx(-0.06)
    assert crash["fwd_1"] == pytest.approx(0.01)
    assert crash["fwd_5"] == pytest.approx(1.01 ** 5 - 1)
    assert crash["fwd_20"] == pytest.approx(1.01 ** 20 - 1)
    t = summarize(fr, n_boot=200)
    row = t[(t["sample"] == "all crash days") & (t["horizon"] == 1)].iloc[0]
    assert row["n_days"] == 1 and row["n_episodes"] == 1
