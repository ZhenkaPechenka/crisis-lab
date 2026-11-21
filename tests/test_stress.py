import pandas as pd
import pytest

from crisislab.stress import linear_stress, portfolio_loss


def test_linear_stress_by_hand():
    # A: beta_mkt 1.0, beta_fx 0  -> -10 %           ; contribution 0.6 * -0.10 = -0.060
    # B: beta_mkt 0.5, beta_fx -1 -> -5 % - 2 % = -7 % ; contribution 0.4 * -0.07 = -0.028
    # total -0.088
    w = pd.Series({"A": 0.6, "B": 0.4})
    expo = pd.DataFrame({"mkt": [1.0, 0.5], "fx": [0.0, -1.0]}, index=["A", "B"])
    t = linear_stress(w, expo, {"mkt": -0.10, "fx": 0.02})
    assert t.loc["A", "contribution"] == pytest.approx(-0.060)
    assert t.loc["B", "scenario_return"] == pytest.approx(-0.07)
    assert portfolio_loss(t) == pytest.approx(-0.088)
    assert t.index[0] == "A"  # most vulnerable first


def test_position_without_exposure_counts_as_zero():
    w = pd.Series({"A": 0.5, "CASH": 0.5})
    expo = pd.DataFrame({"mkt": [1.0]}, index=["A"])
    assert portfolio_loss(linear_stress(w, expo, {"mkt": -0.2})) == pytest.approx(-0.10)


def test_unknown_factor_raises():
    with pytest.raises(KeyError):
        linear_stress(pd.Series({"A": 1.0}), pd.DataFrame({"mkt": [1.0]}, index=["A"]), {"chips": -0.3})
