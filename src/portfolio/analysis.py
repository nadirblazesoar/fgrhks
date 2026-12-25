"""
Ranking diagnostics and the bridge from a cross-sectional ranking to realised return.

Two questions, two instrument sets:

  1. *Do the weighting rules even rank stocks differently?*
     Per-date Spearman agreement between the score vectors, the share of names the
     top decile has in common, and the distribution of per-stock percentile shifts.

  2. *What does a ranking earn?*
     A decile profile calibrated on training rows gives the expected forward return of
     each rank bucket; the same buckets on the test period give the realised one. The
     gap between the two is the calibration error. The portfolio block then holds the
     top fraction for a 5-day rebalance and charges turnover, which is the only version
     of the number an investor could have earned.

Rebalances are spaced `step=5` trading days apart so the 5-day labels of consecutive
holds do not overlap: the period returns are then independent enough for a t-statistic
and a Sharpe ratio to mean what they say.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis import consistency as cons

TRADING_DAYS = 252.0


# ---------------------------------------------------------------------------
# Ranks
# ---------------------------------------------------------------------------
def percentile_ranks(score: np.ndarray, rows: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank in [0, 1] per date, NaN outside the sample."""
    s = np.asarray(score[rows], dtype=np.float64)
    m = np.asarray(mask, dtype=bool) & np.isfinite(s)
    out = np.full(s.shape, np.nan)
    for i in range(s.shape[0]):
        sel = m[i]
        n = int(sel.sum())
        if n < 10:
            continue
        v = s[i][sel]
        order = np.argsort(v, kind="mergesort")
        r = np.empty(n, dtype=np.float64)
        r[order] = np.arange(n, dtype=np.float64)
        out[i][sel] = r / (n - 1.0)
    return out


def _row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-date Pearson correlation of two arrays over the cells finite in both."""
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(axis=1).astype(float)
    aa, bb = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
    ma = aa.sum(1) / np.maximum(n, 1)
    mb = bb.sum(1) / np.maximum(n, 1)
    ac = (aa - ma[:, None]) * ok
    bc = (bb - mb[:, None]) * ok
    cov = (ac * bc).sum(1)
    sa = np.sqrt((ac ** 2).sum(1))
    sb = np.sqrt((bc ** 2).sum(1))
    with np.errstate(all="ignore"):
        out = cov / (sa * sb)
    return np.where(n >= 10, out, np.nan)


def agreement_table(ranks: dict[str, np.ndarray]) -> pd.DataFrame:
    """Pairwise per-date Spearman agreement and rank displacement between arms."""
    rows = []
    names = list(ranks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ra, rb = ranks[a], ranks[b]
            ok = np.isfinite(ra) & np.isfinite(rb)
            rho = _row_corr(ra, rb)
            shift = np.where(ok, np.abs(ra - rb), np.nan)
            rows.append({
                "a": a, "b": b,
                "mean_rank_corr": float(np.nanmean(rho)),
                "sd_rank_corr": float(np.nanstd(rho, ddof=1)),
                "share_corr_above_0.9": float(np.nanmean(rho > 0.9)),
                "mean_abs_shift_pct": float(np.nanmean(shift)),
                "share_shifted_20pct": float(np.nanmean(shift > 0.20)),
            })
    return pd.DataFrame(rows)


def top_overlap(a: np.ndarray, b: np.ndarray, frac: float = 0.10) -> dict:
    """Share of the top-fraction names that the two rankings agree on, per date."""
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(axis=1)
    cut = np.maximum((n * (1.0 - frac)).astype(int), 0)
    # rank matrices are uniform on [0, 1] inside the sample, so a threshold is enough
    ta = (a >= 1.0 - frac) & ok
    tb = (b >= 1.0 - frac) & ok
    inter = (ta & tb).sum(1)
    keep = n >= 10
    share = np.where(keep, inter / np.maximum(ta.sum(1), 1), np.nan)
    return {"mean_top_overlap": float(np.nanmean(share)),
            "min_top_overlap": float(np.nanmin(share)),
            "names_per_basket": int(np.nanmedian(n[keep] * frac))}


# ---------------------------------------------------------------------------
# Ranking -> expected return
# ---------------------------------------------------------------------------
def decile_profile(score: np.ndarray, label: np.ndarray, rows: np.ndarray,
                   mask: np.ndarray, n_groups: int = 10) -> np.ndarray:
    """Average forward return per score decile, in bp, decile 0 = lowest score."""
    q = cons.decile_means(np.asarray(score[rows]), np.asarray(label[rows]),
                          np.asarray(mask), n_groups)
    return np.nanmean(q, axis=0) * 1e4


def calibration(expected: np.ndarray, realised: np.ndarray) -> dict:
    """How well a training-calibrated decile profile predicts the test profile."""
    gap = realised - expected
    return {"mae_bp": float(np.mean(np.abs(gap))),
            "rank_corr": float(spearmanr(expected, realised).statistic),
            "expected_top_bp": float(expected[-1]),
            "realised_top_bp": float(realised[-1]),
            "expected_spread_bp": float(expected[-1] - expected[0]),
            "realised_spread_bp": float(realised[-1] - realised[0]),
            "gap_top_bp": float(realised[-1] - expected[-1])}


# ---------------------------------------------------------------------------
# Ranking -> money
# ---------------------------------------------------------------------------
def rebalance_indices(rows: np.ndarray, step: int = 5) -> np.ndarray:
    """Row positions of a non-overlapping 5-day rebalance schedule."""
    return np.arange(0, len(rows), step)


def basket_returns(score: np.ndarray, label: np.ndarray, rows: np.ndarray,
                   mask: np.ndarray, step: int = 5,
                   frac: float = 0.10, clip: float | None = None) -> pd.DataFrame:
    """
    Hold the top `frac` of the ranking for one 5-day label, equal weight.

    Returns one row per rebalance with the realised return of the basket, the
    equal-weight universe on the same dates (the benchmark), the bottom basket, the
    realised turnover against the previous basket, and the number of names held.

    `clip` caps each stock's contribution at +/-clip before averaging. It is a
    decomposition device, not a tradable rule: it answers "how much of the basket's
    return comes from moves larger than this", which is how one tells a ranking
    difference from a tail difference.
    """
    ranks = percentile_ranks(score, rows, mask)
    lab = np.asarray(label[rows], dtype=np.float64)
    if clip is not None:
        lab = np.clip(lab, -clip, clip)
    mk = np.asarray(mask, dtype=bool)
    out = []
    prev = None
    for i in rebalance_indices(rows, step):
        ok = mk[i] & np.isfinite(lab[i]) & np.isfinite(ranks[i])
        if ok.sum() < 50:
            continue
        top = ok & (ranks[i] >= 1.0 - frac)
        bottom = ok & (ranks[i] <= frac)
        held = np.where(top)[0]
        turnover = 1.0 if prev is None else 1.0 - np.intersect1d(held, prev).size / max(held.size, 1)
        out.append({
            "row": int(rows[i]),
            "top_bp": float(np.mean(lab[i][top]) * 1e4),
            "bottom_bp": float(np.mean(lab[i][bottom]) * 1e4),
            "universe_bp": float(np.mean(lab[i][ok]) * 1e4),
            "turnover": float(turnover),
            "n_held": int(top.sum()),
        })
        prev = held
    return pd.DataFrame(out)


def portfolio_stats(period_df: pd.DataFrame, cost_bps: float = 20.0,
                    step: int = 5) -> dict:
    """
    Gross and net statistics of a basket series, annualised at 252/step periods.

    Cost is charged on the realised turnover, so a rule that reshuffles its whole
    basket every rebalance pays the full round trip while a stable one pays little.
    """
    if period_df.empty:
        return {}
    per_year = TRADING_DAYS / step
    gross = period_df["top_bp"].to_numpy() / 1e4
    bench = period_df["universe_bp"].to_numpy() / 1e4
    bottom = period_df["bottom_bp"].to_numpy() / 1e4
    turn = period_df["turnover"].to_numpy()
    net = gross - turn * cost_bps / 1e4

    def _one(x: np.ndarray) -> dict:
        sd = float(np.std(x, ddof=1))
        return {"mean_bp": float(np.mean(x) * 1e4),
                "ann_return": float(np.mean(x) * per_year),
                "sharpe": float(np.mean(x) / sd * np.sqrt(per_year)) if sd > 0 else np.nan,
                "t": float(np.mean(x) / sd * np.sqrt(len(x))) if sd > 0 else np.nan,
                "vol_ann": float(sd * np.sqrt(per_year)),
                "max_dd": float(np.min(np.cumprod(1.0 + x) / np.maximum.accumulate(np.cumprod(1.0 + x)) - 1.0)),
                "win_rate": float(np.mean(x > 0)),
                "n_periods": int(len(x))}

    stats = {"gross_" + k: v for k, v in _one(gross).items()}
    stats.update({"net_" + k: v for k, v in _one(net).items()})
    stats.update({
        "bench_ann": float(np.mean(bench) * per_year),
        "excess_ann": float((np.mean(gross) - np.mean(bench)) * per_year),
        "excess_t": float((np.mean(gross) - np.mean(bench))
                          / max(np.std(gross - bench, ddof=1), 1e-12) * np.sqrt(len(gross))),
        "beat_bench_share": float(np.mean(gross > bench)),
        "mean_turnover": float(np.mean(turn)),
        "short_ann": float(np.mean(bottom) * per_year),
        "ls_ann": float((np.mean(gross) - np.mean(bottom)) * per_year),
        "cost_bps": cost_bps,
    })
    return stats


def rank_return_slope(score: np.ndarray, label: np.ndarray, rows: np.ndarray,
                      mask: np.ndarray, winsor: bool = False) -> dict:
    """
    Realised return per 10 percentage points of cross-sectional rank.

    This is the number a ranking actually promises: "moving a stock from the median to
    the top decile is worth X bp over the next five days". It is estimated within each
    date (both variables demeaned per date) and pooled, so the market level cancels and
    only the cross-sectional conversion is left.

    `winsor=True` clips the label at 1%/99% inside each date first. The two versions
    answer different questions and that is the point: the raw slope is what an
    equal-weight portfolio actually earns per unit of rank (dominated by whichever
    decile holds the lottery tickets), the winsorised one is the conversion of the
    *typical* stock, and therefore the version that should agree in sign with RankIC.
    """
    ranks = percentile_ranks(score, rows, mask)
    y = np.asarray(label[rows], dtype=np.float64)
    ok = np.isfinite(ranks) & np.isfinite(y) & np.asarray(mask, dtype=bool)
    if winsor:
        y = y.copy()
        for i in range(y.shape[0]):
            sel = ok[i]
            if sel.sum() < 50:
                continue
            lo, hi = np.quantile(y[i][sel], (0.01, 0.99))
            y[i][sel] = np.clip(y[i][sel], lo, hi)
    n = ok.sum(axis=1)
    x = np.where(ok, ranks, 0.0)
    yy = np.where(ok, y, 0.0)
    mx = x.sum(1) / np.maximum(n, 1)
    my = yy.sum(1) / np.maximum(n, 1)
    xc = (x - mx[:, None]) * ok
    yc = (yy - my[:, None]) * ok
    sxx = (xc ** 2).sum(1)
    sxy = (xc * yc).sum(1)
    with np.errstate(all="ignore"):
        per_date = np.where(sxx > 1e-12, sxy / sxx, np.nan)
    pooled = float(np.nansum(sxy) / np.nansum(sxx)) if np.nansum(sxx) > 0 else np.nan
    sd = np.nanstd(per_date, ddof=1)
    n_ok = int(np.isfinite(per_date).sum())
    return {"slope_bp_per_10pp": pooled * 1e4 * 0.10,
            "slope_t": float(np.nanmean(per_date) / sd * np.sqrt(n_ok)) if sd > 0 else np.nan,
            "slope_pos_share": float(np.nanmean(per_date > 0)),
            "slope_periods": n_ok}


def alpha_beta(period_df: pd.DataFrame, step: int = 5) -> dict:
    """
    Regress the basket's 5-day return on the equal-weight universe's.

    A ranking-driven basket can look profitable while being nothing but a leveraged
    exposure to the market: the beta says how much of that is happening, the alpha is
    what is left over, and the annualisation makes the two comparable with the returns
    reported elsewhere.
    """
    if period_df.empty:
        return {}
    per_year = TRADING_DAYS / step
    y = period_df["top_bp"].to_numpy() / 1e4
    x = period_df["universe_bp"].to_numpy() / 1e4
    xc = x - x.mean()
    beta = float((xc * (y - y.mean())).sum() / max((xc ** 2).sum(), 1e-18))
    alpha = float(y.mean() - beta * x.mean())
    resid = y - (alpha + beta * x)
    se = float(np.std(resid, ddof=2) / np.sqrt(len(y)))
    return {"beta": beta,
            "alpha_ann": alpha * per_year,
            "alpha_t": alpha / se if se > 0 else np.nan,
            "r2": float(1.0 - np.var(resid, ddof=1) / np.var(y, ddof=1)) if np.var(y, ddof=1) > 0 else np.nan}


def snapshot(scores: dict[str, np.ndarray], label: np.ndarray, rows: np.ndarray,
             mask: np.ndarray, stocks: list[str], row_positions: list[int],
             n: int = 10) -> pd.DataFrame:
    """Top-n names of every arm on chosen rebalance dates, with their realised return."""
    ranks = {k: percentile_ranks(v, rows, mask) for k, v in scores.items()}
    lab = np.asarray(label[rows], dtype=np.float64)
    mk = np.asarray(mask, dtype=bool)
    out = []
    for pos in row_positions:
        for arm, r in ranks.items():
            ok = mk[pos] & np.isfinite(r[pos]) & np.isfinite(lab[pos])
            idx = np.where(ok)[0]
            top = idx[np.argsort(-r[pos][idx])[:n]]
            for rank_i, j in enumerate(top, 1):
                out.append({"row": int(rows[pos]), "arm": arm, "position": rank_i,
                            "stock": stocks[j], "score_pct": float(r[pos][j]),
                            "realised_bp": float(lab[pos][j] * 1e4)})
    return pd.DataFrame(out)
