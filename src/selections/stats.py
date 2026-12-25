# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Factor statistics used by every selection method.

All statistics here are computed on the **training period only** (README 6.1/6.3): a
factor's correlation, IC, stability and t statistic must never be estimated on data that
a later decision will be judged on.

`dual_ic_series` computes the rank IC and the plain IC in a single pass over the dates;
doing them separately doubles the cost of screening a 78-factor library for no gain.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import metrics as M


def dual_ic_series(factor: np.ndarray, label: np.ndarray, period: dict,
                   min_obs: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Per-date (pearson, spearman) IC in one pass."""
    rows, mask = period["rows"], period["mask"]
    sub = np.asarray(factor[rows])
    lab = np.asarray(label[rows])
    T = sub.shape[0]
    pear = np.full(T, np.nan)
    rank = np.full(T, np.nan)
    for t in range(T):
        m = mask[t] & np.isfinite(sub[t]) & np.isfinite(lab[t])
        n = int(m.sum())
        if n < min_obs:
            continue
        a = sub[t][m].astype(np.float64)
        b = lab[t][m].astype(np.float64)
        if np.unique(a).size < 2:
            continue
        ac = a - a.mean()
        bc = b - b.mean()
        den = np.sqrt((ac ** 2).sum() * (bc ** 2).sum())
        if den > 0:
            pear[t] = (ac * bc).sum() / den
        ra = rankdata(a) - rankdata(a).mean()
        rb = rankdata(b) - rankdata(b).mean()
        den_r = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
        if den_r > 0:
            rank[t] = (ra * rb).sum() / den_r
    return pear, rank


def factor_stats(factor: np.ndarray, label: np.ndarray, period: dict,
                 nw_lags: int = 5) -> dict:
    """RankIC / IC / ICIR / t / hit rate / coverage for one factor on one period."""
    pear, rank = dual_ic_series(factor, label, period)
    r = M.perf(rank, nw_lags=nw_lags)
    p = M.perf(pear, nw_lags=nw_lags)
    rows, mask = period["rows"], period["mask"]
    sub = np.asarray(factor[rows])
    coverage = float(np.isfinite(sub[mask]).mean()) if mask.any() else np.nan
    return {"rank_ic": r["ic"], "rank_icir": r["icir"], "t_nw": r["t_nw"],
            "hit": r["pos"], "n_dates": r["n"],
            "ic": p["ic"], "icir": p["icir"], "coverage": coverage}


def stability_from_series(rank_ic: np.ndarray, dates: pd.DatetimeIndex,
                          rows: np.ndarray, sign: float) -> float:
    """Share of calendar years in which the aligned RankIC keeps the expected sign."""
    s = pd.Series(rank_ic, index=dates[rows]).dropna()
    if s.empty:
        return np.nan
    by_year = s.groupby(s.index.year).mean()
    return float(np.mean(np.sign(by_year) == np.sign(sign)))


def stats_table(factors: dict[str, np.ndarray], label: np.ndarray,
                period: dict, dates: pd.DatetimeIndex,
                nw_lags: int = 5) -> pd.DataFrame:
    """
    Tidy table of training-period statistics for a whole library.

    The orientation of each factor is fixed from its own training-period RankIC and
    applied to the aligned columns, so "higher is better" holds throughout the table.
    """
    rows = []
    for name, f in factors.items():
        s = factor_stats(f, label, period, nw_lags)
        sign = 1.0 if (np.isfinite(s["rank_ic"]) and s["rank_ic"] >= 0) else -1.0
        pear, rank = dual_ic_series(f, label, period)
        s.update({"factor": name, "sign": sign,
                  "rank_ic_alg": sign * s["rank_ic"],
                  "rank_icir_alg": sign * s["rank_icir"],
                  "t_nw_alg": sign * s["t_nw"],
                  "stability": stability_from_series(rank, dates, period["rows"], sign)})
        rows.append(s)
    return pd.DataFrame(rows).set_index("factor").sort_values(
        "rank_icir_alg", ascending=False)


def cs_zscore_np(factor: np.ndarray, mask: np.ndarray,
                 lower: float = 0.01, upper: float = 0.99) -> np.ndarray:
    """
    Vectorised per-date winsorised cross-sectional z-score.

    Equivalent to `data.labels.zscore_cs` but stays in numpy: building a DataFrame per
    factor costs more than the whole selection experiment.
    """
    x = np.where(mask, np.asarray(factor, dtype=np.float64), np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        # percentiles by sorting instead of np.nanquantile: the latter is an order of
        # magnitude slower on a (dates x stocks) panel, and this function is called
        # once per factor.
        xs = np.sort(x, axis=1)
        cnt = np.sum(~np.isnan(x), axis=1)
        pos_lo = np.clip(np.floor(cnt * lower).astype(int), 0, np.maximum(cnt - 1, 0))
        pos_hi = np.clip(np.ceil(cnt * upper).astype(int) - 1, 0, np.maximum(cnt - 1, 0))
        rows = np.arange(x.shape[0])
        lo = xs[rows, pos_lo][:, None]
        hi = xs[rows, pos_hi][:, None]
        x = np.clip(x, lo, hi)
        mu = np.nanmean(x, axis=1, keepdims=True)
        sd = np.nanstd(x, axis=1, keepdims=True)
        z = (x - mu) / np.where(sd > 0, sd, np.nan)
    return np.nan_to_num(z, nan=0.0).astype(np.float32)


