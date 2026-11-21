"""What did the index do 1 / 5 / 20 trading days after a crash day?

Replaces the planned investor-flow study (KRX investor-group data is unavailable: KRX blocked access,
and Yahoo has no investor breakdown). Same statistical framing:
  - conditional sample: forward returns after crash days;
  - baseline: forward returns after all days;
  - 95 % CIs by bootstrap. Crash days cluster inside episodes, so the conditional mean is resampled
    by EPISODE (cluster bootstrap); the baseline uses a moving-block bootstrap because consecutive
    multi-day forward returns overlap.
Nothing here implies causality or a trading rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 20)


def cluster_bootstrap_means(values: np.ndarray, clusters: np.ndarray, n_boot: int, rng) -> np.ndarray:
    """Resample whole clusters with replacement; return the bootstrap distribution of the pooled mean."""
    ids = np.unique(clusters)
    groups = [values[clusters == c] for c in ids]
    sums = np.array([g.sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    pick = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    return sums[pick].sum(axis=1) / counts[pick].sum(axis=1)


def block_bootstrap_means(values: np.ndarray, block: int, n_boot: int, rng) -> np.ndarray:
    """Moving-block bootstrap of the mean of a time-ordered series."""
    n = len(values)
    block = max(1, min(block, n))
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    return values[idx].mean(axis=1)


def summarize(fr: pd.DataFrame, n_boot: int = 10_000, seed: int = 7, block: int = 20) -> pd.DataFrame:
    """One row per country x sample x horizon with mean, median, hit rate and bootstrap CIs."""
    rng = np.random.default_rng(seed)
    fr = fr.assign(year=pd.to_datetime(fr["date"]).dt.year)
    rows = []
    for country, g in fr.groupby("country"):
        g = g.sort_values("date")
        samples = {
            "all crash days": g[g["is_crash_day"]],
            "crash days 2026": g[g["is_crash_day"] & (g["year"] == 2026)],
            "crash days 2019-2025": g[g["is_crash_day"] & (g["year"] < 2026)],
        }
        for h in HORIZONS:
            col = f"fwd_{h}"
            base = g[col].dropna().to_numpy()
            base_boot = block_bootstrap_means(base, block, n_boot, rng)
            rows.append(_row(country, "all days (baseline)", h, base, base_boot, None, None, n_clusters=None))
            for name, s in samples.items():
                s = s.dropna(subset=[col])
                if s.empty:
                    continue
                v = s[col].to_numpy()
                boot = cluster_bootstrap_means(v, s["ep_seq"].to_numpy(), n_boot, rng)
                rows.append(_row(country, name, h, v, boot, base_boot, base.mean(), n_clusters=s["ep_seq"].nunique()))
    return pd.DataFrame(rows)


def _row(country, sample, h, v, boot, base_boot, base_mean, n_clusters):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out = {"country": country, "sample": sample, "horizon": h, "n_days": len(v), "n_episodes": n_clusters,
           "mean": v.mean(), "median": float(np.median(v)), "share_positive": float((v > 0).mean()),
           "ci_low": lo, "ci_high": hi, "excess_vs_all": np.nan, "excess_ci_low": np.nan, "excess_ci_high": np.nan}
    if base_boot is not None:
        diff = boot - base_boot  # independent draws: CI of the difference in means
        out["excess_vs_all"] = v.mean() - base_mean
        out["excess_ci_low"], out["excess_ci_high"] = np.percentile(diff, [2.5, 97.5])
    return out
