"""
Label construction and cross-sectional transforms.

Every transform here is **per date**: it uses only the cross-section observed on
that date, so applying it to the whole panel cannot leak future information. This
is what makes it safe to pre-compute the target once and reuse it in training.

Conventions
    input/output are wide frames: index = trading date, columns = stock id
    NaN marks "not available" and is preserved, never filled
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

HORIZON = 5          # forward trading days, matching the project label


def forward_return(close: pd.DataFrame, open_: pd.DataFrame | None = None,
                   horizon: int = HORIZON, convention: str = "cc") -> pd.DataFrame:
    """
    Forward h-day return.

    convention="cc"  C_{t+h} / C_t - 1        prediction label
    convention="oc"  C_{t+h} / O_{t+1} - 1    executable label (t+1 open entry)
    """
    if convention == "cc":
        y = close.shift(-horizon) / close - 1.0
    elif convention == "oc":
        if open_ is None:
            raise ValueError("convention='oc' needs the open price")
        y = close.shift(-horizon) / open_.shift(-1) - 1.0
    else:
        raise ValueError("convention must be 'cc' or 'oc'")
    return y.replace([np.inf, -np.inf], np.nan)


def winsorize_cs(frame: pd.DataFrame, lower: float = 0.01, upper: float = 0.99,
                 mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """Clip each date's cross-section at its own quantiles."""
    x = frame.where(mask) if mask is not None else frame
    lo = x.quantile(lower, axis=1)
    hi = x.quantile(upper, axis=1)
    return x.clip(lower=lo, upper=hi, axis=0)


def zscore_cs(frame: pd.DataFrame, mask: pd.DataFrame | None = None,
              winsor: tuple[float, float] | None = (0.01, 0.99)) -> pd.DataFrame:
    """Cross-sectional standardisation, optionally winsorised first."""
    x = frame.where(mask) if mask is not None else frame
    if winsor is not None:
        x = winsorize_cs(x, winsor[0], winsor[1])
    mu = x.mean(axis=1)
    sd = x.std(axis=1).replace(0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0)


def rank_gaussian(frame: pd.DataFrame, mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Cross-sectional rank mapped to a standard normal quantile:

        u = (rank - 0.5) / n,  z = Phi^{-1}(u)

    Why: a regression on raw returns spends most of its capacity on the market
    move, which is common to all stocks and irrelevant to a cross-sectional
    ranking. Ranking first removes that common component, and the normal
    quantile keeps the target well-behaved for MSE/Huber-style objectives while
    staying strictly order-preserving, so it is aligned with the RankIC metric
    used for evaluation.
    """
    x = frame.where(mask) if mask is not None else frame
    n = x.notna().sum(axis=1)
    r = x.rank(axis=1, method="average")
    u = (r.sub(0.5, axis=0)).div(n.replace(0, np.nan), axis=0)
    z = pd.DataFrame(norm.ppf(u.values), index=frame.index, columns=frame.columns)
    return z.where(x.notna())


def demean_cs(frame: pd.DataFrame, mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """Subtract the date's cross-sectional mean (market neutralisation)."""
    x = frame.where(mask) if mask is not None else frame
    return x.sub(x.mean(axis=1), axis=0)
