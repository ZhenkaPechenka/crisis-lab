"""Linear factor stress test.

Position return under a scenario = sum_f beta[pos, f] * shock[f].
Portfolio return = sum_pos weight[pos] * position return.
This is a first-order approximation: it ignores non-linearity, correlation
breakdowns and liquidity, so it tends to understate tail losses.
"""
from __future__ import annotations

import pandas as pd


def linear_stress(weights: pd.Series, exposures: pd.DataFrame, shocks: dict[str, float]) -> pd.DataFrame:
    """Per-position scenario return and contribution to portfolio return.

    weights:   position -> portfolio weight (fractions, need not sum to 1 if cash is excluded)
    exposures: positions x factors matrix of betas (missing factor = 0 exposure)
    shocks:    factor -> shock as a fraction (e.g. -0.10 for -10 %)
    """
    unknown = set(shocks) - set(exposures.columns)
    if unknown:
        raise KeyError(f"shock factors not in exposures: {sorted(unknown)}")
    shock = pd.Series(shocks, dtype=float)
    expo = exposures.reindex(index=weights.index)[shock.index].fillna(0.0)
    pos_ret = expo @ shock
    contrib = weights.astype(float) * pos_ret
    out = pd.DataFrame({"weight": weights.astype(float), "scenario_return": pos_ret, "contribution": contrib})
    return out.sort_values("contribution")


def portfolio_loss(table: pd.DataFrame) -> float:
    """Total portfolio return under the scenario (negative = loss)."""
    return float(table["contribution"].sum())
