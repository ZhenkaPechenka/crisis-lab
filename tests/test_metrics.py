"""Hand-checkable examples; expected values are worked out in the comments."""
import numpy as np
import pandas as pd
import pytest

from crisislab import metrics as m


def s(values):
    return pd.Series(values, index=pd.date_range("2026-01-01", periods=len(values), freq="B"), dtype=float)


def test_simple_returns():
    # 100 -> 110 = +10 %, 110 -> 99 = -10 %
    r = m.simple_returns(s([100, 110, 99]))
    assert r.tolist() == pytest.approx([0.10, -0.10])


def test_forward_return():
    # from 100, 5 days later 120 -> +20 %; later points have no 5-day future -> NaN
    fr = m.forward_return(s([100, 101, 102, 103, 104, 120]), 5)
    assert fr.iloc[0] == pytest.approx(0.20)
    assert fr.iloc[1:].isna().all()


def test_max_drawdown():
    # peaks 120 then 130; worst trough 65 after 130 -> 65/130 - 1 = -0.5 (deeper than 90/120 - 1 = -0.25)
    p = s([100, 120, 90, 130, 65])
    assert m.max_drawdown(p) == pytest.approx(-0.5)
    assert m.drawdown_series(p).tolist() == pytest.approx([0, 0, -0.25, 0, -0.5])


def test_annualized_vol():
    # [+1 %, -1 %, +1 %, -1 %]: mean 0, sample variance = 4 * 0.0001 / 3
    r = pd.Series([0.01, -0.01, 0.01, -0.01])
    assert m.annualized_vol(r) == pytest.approx(np.sqrt(0.0004 / 3) * np.sqrt(252))


def test_concentration():
    w = pd.Series({"A": 5, "B": 3, "C": 2})  # normalized 0.5, 0.3, 0.2
    assert m.herfindahl(w) == pytest.approx(0.25 + 0.09 + 0.04)  # 0.38
    assert m.top_n_share(w, 2) == pytest.approx(0.8)
    assert m.herfindahl(pd.Series([1, 1, 1, 1])) == pytest.approx(0.25)  # 1/N


def test_concentration_rejects_shorts():
    with pytest.raises(ValueError):
        m.herfindahl(pd.Series([0.6, -0.1]))


def test_group_shares():
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    g = pd.Series({"A": "KR", "B": "TR", "C": "KR"})
    assert m.group_shares(w, g).to_dict() == pytest.approx({"KR": 0.7, "TR": 0.3})


def test_beta_exact_fit():
    # y = 0.001 + 2x exactly -> beta 2, alpha 0.001, R^2 1, n 4
    x = s([0.01, -0.02, 0.03, 0.0])
    est = m.estimate_betas(2 * x + 0.001, x.rename("mkt"))
    assert est["betas"]["mkt"] == pytest.approx(2.0)
    assert est["alpha"] == pytest.approx(0.001)
    assert est["r2"] == pytest.approx(1.0)
    assert est["n"] == 4


def test_beta_uses_only_overlapping_dates():
    x = s([0.01, -0.02, 0.03, 0.0, 0.02]).rename("mkt")
    y = 2 * x
    y.iloc[0] = np.nan
    assert m.estimate_betas(y, x)["n"] == 4


def test_beta_too_few_observations():
    x = s([0.01, 0.02]).rename("mkt")
    est = m.estimate_betas(x, x)
    assert np.isnan(est["r2"]) and est["n"] == 2
