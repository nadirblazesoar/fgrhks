# free signals: https://194-242-56-10.sslip.io/m/gh
"""
Unified evaluation metrics for the factor pipeline.

One module is used by every stage (parameter search, factor screening, portfolio
ranking, final evaluation) so that a number computed in one place means the same
thing in another.

Design notes
  * Arrays are (T, N): T dates x N stocks, aligned with the panel used by the
    factors and labels. A boolean `mask` marks the observations actually used, so
    a metric never silently mixes periods.
  * Rank IC is computed **date by date** and then averaged. Pooling all
    (date, stock) pairs into one correlation would mix cross-sectional and
    time-series variation and is not the metric used downstream.
  * Ties are handled by average ranks (scipy default), so a constant factor gives
    zero variance and NaN rather than a spurious correlation.
  * Labels with horizon h overlap h-1 days, so the IC series is autocorrelated.
    `perf` therefore reports both a plain t statistic and a Newey-West one.

Sections
    1. Rank IC            cross_sectional_ic, perf, aligned_perf, fix_sign
    2. Inference          newey_west_tstat, block_bootstrap_ci
    3. Portfolios         quantile_returns, long_short_stats, monotonicity
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr

DEFAULT_NW_LAGS = 5          # ~ label horizon, absorbs the overlap


# ---------------------------------------------------------------------------
# 1. Rank IC
# ---------------------------------------------------------------------------
def cross_sectional_ic(factor: np.ndarray, label: np.ndarray, mask: np.ndarray,
                       min_obs: int = 30, min_unique: int = 2,
                       method: str = "spearman") -> np.ndarray:
    """
    Spearman IC for each date.

    Parameters
    ----------
    factor, label : (T, N) float arrays
    mask          : (T, N) bool, the sample actually used
    min_obs       : minimum number of stocks on a date
    min_unique    : minimum number of distinct factor values on a date. Ties are
                    already handled correctly (average ranks), so this only
                    excludes the degenerate all-equal case while keeping
                    legitimately coarse factors.
    method        : "spearman" (rank IC, the project metric) or "pearson"
                    (plain IC). Both are reported for the stability study;
                    ranking decisions always use the rank version.

    Returns
    -------
    (T,) array with NaN on skipped dates.
    """
    T = factor.shape[0]
    out = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        m = mask[t] & np.isfinite(factor[t]) & np.isfinite(label[t])
        n = int(m.sum())
        if n < min_obs:
            continue
        a = factor[t][m]
        b = label[t][m]
        if np.unique(a).size < min_unique:
            continue
        if method == "pearson":
            ra = a - a.mean()
            rb = b - b.mean()
        else:
            ra = rankdata(a) - rankdata(a).mean()
            rb = rankdata(b) - rankdata(b).mean()
        den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
        if den > 0:
            out[t] = (ra * rb).sum() / den
    return out


def fix_sign(train_ic: np.ndarray | float) -> float:
    """
    Orientation implied by the training period: +1 if the mean IC is
    non-negative, -1 otherwise. Estimated once and reused, never re-estimated on
    validation or test data.
    """
    mean = float(np.nanmean(train_ic)) if isinstance(train_ic, np.ndarray) else float(train_ic)
    if not np.isfinite(mean):
        return np.nan
    return 1.0 if mean >= 0 else -1.0


def perf(ic: np.ndarray, nw_lags: int = DEFAULT_NW_LAGS) -> dict:
    """
    Summarise a per-date IC series.

    Returns
    -------
    n        number of dates with a valid IC
    ic       mean IC
    ic_std   cross-date standard deviation
    icir     mean / std
    t        plain t statistic of the mean
    t_nw     Newey-West t statistic (correct for the label overlap)
    pos      share of dates with a positive IC
    """
    x = ic[np.isfinite(ic)]
    n = x.size
    if n < 10:
        return {"n": int(n), "ic": np.nan, "ic_std": np.nan, "icir": np.nan,
                "t": np.nan, "t_nw": np.nan, "pos": np.nan}
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    icir = mean / sd if sd > 0 else np.nan
    return {
        "n": int(n),
        "ic": mean,
        "ic_std": sd,
        "icir": icir,
        "t": icir * np.sqrt(n) if np.isfinite(icir) else np.nan,
        "t_nw": newey_west_tstat(x, lags=nw_lags),
        "pos": float((x > 0).mean()),
    }


def aligned_perf(ic: np.ndarray, sign: float,
                 nw_lags: int = DEFAULT_NW_LAGS) -> dict:
    """
    Performance after flipping the factor so that its training-period IC is
    positive. `sign` must come from fix_sign on the training period.
    """
    out = perf(ic, nw_lags=nw_lags)
    if not np.isfinite(sign):
        return out
    for k in ("ic", "icir", "t", "t_nw"):
        if np.isfinite(out[k]):
            out[k] = sign * out[k]
    if np.isfinite(out["pos"]):
        out["pos"] = out["pos"] if sign > 0 else 1.0 - out["pos"]
    return out


# ---------------------------------------------------------------------------
# 2. Inference
# ---------------------------------------------------------------------------
def newey_west_tstat(x: np.ndarray, lags: int = DEFAULT_NW_LAGS) -> float:
    """
    t statistic of the mean with a Bartlett-kernel Newey-West variance.

    Needed because a h-day label makes consecutive daily ICs correlated up to
    lag h-1; the plain t statistic overstates significance by roughly sqrt(h).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < max(20, lags + 2):
        return np.nan
    e = x - x.mean()
    var = float((e ** 2).mean())
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1.0 - lag / (lags + 1.0)
        gamma = float((e[lag:] * e[:-lag]).mean())
        var += 2.0 * w * gamma
    if var <= 0:
        return np.nan
    return float(x.mean() / np.sqrt(var / n))


def block_bootstrap_ci(x: np.ndarray, n_boot: int = 2000, block: int = 10,
                       alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """
    Moving-block bootstrap confidence interval for the mean of a series.

    Blocks (not single observations) preserve the local dependence induced by the
    overlapping label. Returns (lower, upper) for the mean.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < block * 3:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


# ---------------------------------------------------------------------------
# 3. Portfolios
# ---------------------------------------------------------------------------
def quantile_returns(factor: np.ndarray, label: np.ndarray, mask: np.ndarray,
                     n_groups: int = 10, min_obs: int = 50,
                     winsor: tuple[float, float] | None = (0.01, 0.99)) -> np.ndarray:
    """
    Average forward return of each factor quantile, per date.

    **Labels are winsorised cross-sectionally before averaging.** A rank IC is
    insensitive to outliers, but a group *mean* is not: a handful of extreme
    five-day returns inside one quantile can reverse the whole pattern. With
    `winsor=None` the raw means are returned, which is useful for diagnostics but
    should not be used to judge monotonicity.

    Returns
    -------
    (T, n_groups) array; column 0 is the lowest factor quantile, column
    n_groups-1 the highest. Dates with too few stocks are all-NaN.
    """
    T = factor.shape[0]
    out = np.full((T, n_groups), np.nan, dtype=np.float64)
    for t in range(T):
        m = mask[t] & np.isfinite(factor[t]) & np.isfinite(label[t])
        n = int(m.sum())
        if n < max(min_obs, n_groups * 3):
            continue
        a = factor[t][m]
        b = label[t][m]
        if winsor is not None:
            lo, hi = np.quantile(b, winsor)
            b = np.clip(b, lo, hi)
        r = rankdata(a)
        grp = np.minimum(((r - 1) / n * n_groups).astype(int), n_groups - 1)
        for k in range(n_groups):
            sel = grp == k
            if sel.any():
                out[t, k] = b[sel].mean()
    return out


def monotonicity(qret: np.ndarray) -> dict:
    """
    Spearman correlation between the quantile index and the average return of
    that quantile: +1 for a perfectly monotone spread, ~0 for noise.
    """
    mean = np.nanmean(qret, axis=0)
    if not np.all(np.isfinite(mean)):
        return {"monotonic": np.nan, "top_minus_bottom_bp": np.nan}
    rho, _ = spearmanr(np.arange(len(mean)), mean)
    return {"monotonic": float(rho),
            "top_minus_bottom_bp": float((mean[-1] - mean[0]) * 1e4)}


def long_short_stats(qret: np.ndarray, horizon: int = 5,
                     cost_bps: float = 0.0, trading_days: int = 252) -> dict:
    """
    Long-short statistics for the top-minus-bottom quantile spread.

    `cost_bps` is charged on every rebalance; because an h-day label overlaps,
    the annualisation is approximate and is meant for ranking strategies, not for
    reporting a realisable return.

    Caveat worth keeping in mind when comparing this to a rank IC: the spread uses
    only the two extreme quantiles, so it is far noisier than the IC, which uses
    the whole cross-section. With a weak effect the two statistics can even carry
    opposite signs. Always read `t` (or `se_bp`) before interpreting the sign of
    the spread.
    """
    q = np.asarray(qret, dtype=float)
    ls = q[:, -1] - q[:, 0]
    ls = ls[np.isfinite(ls)]
    n = ls.size
    if n < 20:
        return {"n": int(n)}
    per_year = trading_days / horizon
    net = ls - cost_bps / 1e4
    mean, sd = float(net.mean()), float(net.std(ddof=1))
    se = sd / np.sqrt(n)
    cum = np.cumprod(1.0 + net)
    peak = np.maximum.accumulate(cum)
    return {
        "n": int(n),
        "mean_bp": mean * 1e4,
        "se_bp": se * 1e4,
        "t": mean / se if se > 0 else np.nan,
        "ann_return": mean * per_year,
        "ann_vol": sd * np.sqrt(per_year),
        "sharpe": (mean * per_year) / (sd * np.sqrt(per_year)) if sd > 0 else np.nan,
        "hit": float((net > 0).mean()),
        "max_dd": float(np.min(cum / peak - 1.0)),
    }


# ---------------------------------------------------------------------------
# Convenience wrapper used by the parameter searches
# ---------------------------------------------------------------------------
def evaluate_by_period(factor: np.ndarray, label: np.ndarray,
                       periods: dict, nw_lags: int = DEFAULT_NW_LAGS) -> dict:
    """
    IC statistics for several periods at once.

    `periods` maps a name to {"rows": int array, "mask": bool array}, as built by
    the search scripts. The orientation is taken from the period named "train"
    and applied unchanged to the others.
    """
    raw = {}
    for name, p in periods.items():
        sub = factor[p["rows"]]
        ic = cross_sectional_ic(sub, label[p["rows"]], p["mask"])
        raw[name] = ic
    sign = fix_sign(raw["train"]) if "train" in raw else 1.0
    out = {"sign": sign, "raw": raw}
    for name, ic in raw.items():
        out[name] = aligned_perf(ic, sign, nw_lags=nw_lags)
    return out



