# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Composite factors and their evaluation.

A factor set (one factor, or many) is turned into a single cross-sectional score the
same way for every method, so the comparison table measures the *set*, not an
implementation detail:

    score_t = sum_k sign_k * z(factor_k, t) / n_factors

`z` is the per-date cross-sectional standardisation after 1%/99% winsorisation, and
`sign_k` comes from the training period, so a factor is never flipped using the data it
is evaluated on.

Also provides the long-short statistics that make a result readable in economic terms,
and a small numpy helper that rebuilds a learned weighted factor without needing torch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import metrics as M
from data.labels import winsorize_cs, zscore_cs


def weighted_sum(factor: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Mask-aware weighted sum of the last len(weights) lags, matching the learnable
    factor definition: sum w_j x_{t-j} / sum w_j m_{t-j}.

    Exists so the selection experiments can rebuild a learned factor in numpy, without
    pulling torch into the selection layer.
    """
    L = len(weights)
    T, N = factor.shape
    num = np.zeros((T, N), dtype=np.float64)
    den = np.zeros((T, N), dtype=np.float64)
    for j in range(L):
        xj = np.full((T, N), np.nan, dtype=np.float64)
        if j == 0:
            xj = factor.astype(np.float64)
        else:
            xj[j:] = factor[:-j].astype(np.float64)
        m = np.isfinite(xj)
        num[j:] += weights[j] * np.where(m[j:], xj[j:], 0.0)
        den[j:] += weights[j] * m[j:]
    with np.errstate(all="ignore"):
        out = num / np.where(den > 0, den, np.nan)
    return out.astype(np.float32)


def composite(factors: dict[str, np.ndarray], signs: dict[str, float],
              mask) -> np.ndarray:
    """
    Equal-weight signed z-score composite of a factor set.

    `mask` is the boolean sample mask (array or frame); it defines which stock-days
    enter the cross-sectional standardisation on each date.
    """
    mask = mask if isinstance(mask, pd.DataFrame) else pd.DataFrame(mask)
    total, count = None, 0
    for name, f in factors.items():
        s = signs.get(name, 1.0)
        if not np.isfinite(s):
            continue
        frame = pd.DataFrame(f)
        z = zscore_cs(frame, mask).fillna(0.0).values * s
        valid = np.isfinite(f).astype(np.float32)
        total = z * valid if total is None else total + z * valid
        count += 1
    if total is None or count == 0:
        raise ValueError("empty factor set")
    return (total / count).astype(np.float32)


def evaluate(score: np.ndarray, evaluator, label: np.ndarray) -> dict:
    """RankIC, Pearson IC and long-short statistics for a composite score."""
    out = evaluator.aligned_both(score)
    p = evaluator.periods["test"]
    q = M.quantile_returns(score[p["rows"]], label[p["rows"]], p["mask"],
                           n_groups=10)
    ls = M.long_short_stats(q, horizon=5)
    out.update({f"ls_{k}": v for k, v in ls.items()})
    return out

