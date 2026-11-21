"""Small, testable risk metrics. Inputs are pandas objects indexed by date."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def simple_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """r_t = P_t / P_{t-1} - 1, first row dropped."""
    return prices.pct_change(fill_method=None).iloc[1:]


def forward_return(prices: pd.Series, horizon: int) -> pd.Series:
    """Return from close t to close t+horizon (NaN where the future is not observed)."""
    return prices.shift(-horizon) / prices - 1


def drawdown_series(prices: pd.Series) -> pd.Series:
    """P_t / max_{s<=t} P_s - 1  (0 at new highs, negative otherwise)."""
    return prices / prices.cummax() - 1


def max_drawdown(prices: pd.Series) -> float:
    return float(drawdown_series(prices).min())


def annualized_vol(returns: pd.Series, periods: int = TRADING_DAYS) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods))


def _normalize(weights: pd.Series) -> pd.Series:
    w = pd.Series(weights, dtype=float)
    if (w < 0).any():
        raise ValueError("concentration metrics expect long-only (non-negative) weights")
    total = w.sum()
    if total <= 0:
        raise ValueError("weights must sum to a positive number")
    return w / total


def herfindahl(weights: pd.Series) -> float:
    """HHI = sum(w_i^2) on normalized weights; 1/N for equal weights, 1 for a single name."""
    return float((_normalize(weights) ** 2).sum())


def top_n_share(weights: pd.Series, n: int = 5) -> float:
    return float(_normalize(weights).nlargest(n).sum())


def group_shares(weights: pd.Series, groups: pd.Series) -> pd.Series:
    """Share of the portfolio per group (country, currency...)."""
    return _normalize(weights).groupby(groups).sum().sort_values(ascending=False)


def estimate_betas(y: pd.Series, X: pd.DataFrame | pd.Series) -> dict:
    """OLS y = a + X b on dates where all series are observed.

    Returns {"alpha", "betas" (Series), "r2", "n"}; n is the number of overlapping observations.
    """
    X = X.to_frame() if isinstance(X, pd.Series) else X
    data = pd.concat([y.rename("__y"), X], axis=1, join="inner").dropna()
    n = len(data)
    k = X.shape[1]
    if n <= k + 1:
        return {"alpha": np.nan, "betas": pd.Series(np.nan, index=X.columns), "r2": np.nan, "n": n}
    A = np.column_stack([np.ones(n), data[X.columns].to_numpy()])
    yy = data["__y"].to_numpy()
    coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
    resid = yy - A @ coef
    ss_tot = ((yy - yy.mean()) ** 2).sum()
    r2 = 1 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else np.nan
    return {"alpha": float(coef[0]), "betas": pd.Series(coef[1:], index=X.columns),
            "r2": float(r2), "n": n}
