# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""
Significance and stability filters (README Step 3, 6.3).

Three filters, all estimated on the training period:

    fdr          Benjamini-Hochberg on the Newey-West t statistics of the training
                 RankIC. Screening many factors at 5% each guarantees false
                 discoveries; BH controls the expected share of them.
    min_icir     a simple economic-size floor: a factor whose ICIR is tiny cannot
                 survive transaction costs even if it is statistically detectable.
    stability    the share of calendar years in which the factor keeps the expected
                 sign. A factor that only works in one regime is not stable.

`select` combines them and reports which rule removed which factor, so the
comparison table can attribute the loss of factors to a specific rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import norm


def bh_fdr(p_values: np.ndarray, q: float = 0.10) -> np.ndarray:
    """
    Benjamini-Hochberg step-up. Returns a boolean mask of survivors.

    Implemented directly (no statsmodels dependency): sort p ascending, find the
    largest k with p_(k) <= k/m * q, keep everything up to k.
    """
    p = np.asarray(p_values, dtype=float)
    ok = np.isfinite(p)
    out = np.zeros(len(p), dtype=bool)
    if ok.sum() == 0:
        return out
    idx = np.where(ok)[0]
    ps = p[idx]
    order = np.argsort(ps)
    m = len(ps)
    thresh = (np.arange(1, m + 1) / m) * q
    below = ps[order] <= thresh
    if not below.any():
        return out
    k = int(np.max(np.where(below)[0]))
    keep_sorted = order[:k + 1]
    out[idx[keep_sorted]] = True
    return out


def p_value_from_t(t: np.ndarray) -> np.ndarray:
    """Two-sided normal p-value from a t statistic (large-sample approximation)."""
    t = np.asarray(t, dtype=float)
    return 2.0 * (1.0 - norm.cdf(np.abs(t)))


def select(table: pd.DataFrame, q: float = 0.10, min_icir: float = 0.05,
           min_stability: float = 0.60) -> dict:
    """
    Apply the three rules to a training-period stats table.

    The table must contain `t_nw_alg`, `rank_icir_alg` and `stability` columns
    (aligned values); `stats.stats_table` plus the stability column provide them.
    """
    t = table["t_nw_alg"].values
    p = p_value_from_t(t)
    keep_fdr = bh_fdr(p, q)
    keep_size = table["rank_icir_alg"].abs().values >= min_icir
    keep_stab = table["stability"].fillna(0.0).values >= min_stability
    keep = keep_fdr & keep_size & keep_stab

    reasons = {}
    for i, name in enumerate(table.index):
        if keep[i]:
            continue
        why = []
        if not keep_fdr[i]:
            why.append("fdr")
        if not keep_size[i]:
            why.append("size")
        if not keep_stab[i]:
            why.append("stability")
        reasons[name] = ",".join(why)

    return {"kept": sorted(table.index[keep].tolist()),
            "dropped_reasons": reasons,
            "p_values": pd.Series(p, index=table.index),
            "rules": {"q": q, "min_icir": min_icir, "min_stability": min_stability},
            "counts": {"input": len(table), "kept": int(keep.sum()),
                       "dropped_fdr": int((~keep_fdr).sum()),
                       "dropped_size": int((~keep_size).sum()),
                       "dropped_stability": int((~keep_stab).sum())}}
