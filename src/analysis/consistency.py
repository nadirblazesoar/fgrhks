# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
RankIC vs long-short consistency (diagnostic for the selection experiment).

The problem
    In the selection experiment several factor sets improved their test-period RankIC
    while their long-short decile spread stayed negative. Both statistics come from the
    same score and the same labels, so the disagreement has to be explained rather than
    waved through: a report that shows only one of them can claim either success or
    failure from identical data.

What is measured, per set and per period
    1. **RankIC** with a Newey-West t statistic (labels overlap 5 days).
    2. **Raw spread** = mean forward return of the top decile minus the bottom decile,
       on per-date winsorised labels, with its own standard error.
    3. **Rank-space spread** = the same top-minus-bottom difference computed on the
       rank-Gaussian label. Tails cannot dominate it, so the comparison with (2)
       separates "the sign of the effect" from "which stocks carry the mean".
    4. **Monotonicity** = Spearman correlation between decile index and mean return,
       for both label spaces.
    5. **Daily sign concordance** between IC_t and spread_t, with a binomial test
       against the 50% null. High concordance means the two statistics carry the same
       information; near 50% means they are effectively independent, and then neither
       can be used as a proxy for the other.

Reading the output
    A set is *internally consistent* when (4) is positive, (5) is well above 50%, and
    the rank-space spread shares the sign of the RankIC. A set that fails (5) should be
    judged on the statistic that matches the intended use: IC for signal, spread for
    P&L, and the report must say which.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

import metrics as M

WINSOR = (0.01, 0.99)


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
def decile_means(score: np.ndarray, label: np.ndarray, mask: np.ndarray,
                 n_groups: int = 10, winsor=WINSOR) -> np.ndarray:
    """(T, n_groups) mean label per score decile, column 0 = lowest score."""
    return M.quantile_returns(score, label, mask, n_groups=n_groups, winsor=winsor)


def decile_stat(score: np.ndarray, label: np.ndarray, mask: np.ndarray,
                n_groups: int = 10, winsor=WINSOR, agg: str = "mean") -> np.ndarray:
    """
    Same table but with a choice of average.

    The median version is the decisive diagnostic when mean and rank statistics
    disagree: a monotone median pattern with an inverted mean pattern identifies a
    handful of large losses inside one decile as the cause.
    """
    from scipy.stats import rankdata
    T = score.shape[0]
    out = np.full((T, n_groups), np.nan)
    for t in range(T):
        m = mask[t] & np.isfinite(score[t]) & np.isfinite(label[t])
        n = int(m.sum())
        if n < max(50, n_groups * 3):
            continue
        a = score[t][m].astype(float)
        b = label[t][m].astype(float)
        if winsor is not None:
            lo, hi = np.quantile(b, winsor)
            b = np.clip(b, lo, hi)
        r = rankdata(a)
        grp = np.minimum(((r - 1) / n * n_groups).astype(int), n_groups - 1)
        for k in range(n_groups):
            sel = grp == k
            if sel.any():
                out[t, k] = b[sel].mean() if agg == "mean" else float(np.median(b[sel]))
    return out


def decile_tail_share(score: np.ndarray, label: np.ndarray, mask: np.ndarray,
                      n_groups: int = 10, thr: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    """
    Share of stocks inside each score decile whose forward return clears +thr / -thr.

    The mean of a decile is its median plus its tails. When the mean profile across
    deciles runs opposite to the median profile, this table says which side of the
    distribution is doing it: the decile that holds more +thr names wins on the mean
    even if its typical stock does worse.
    """
    from scipy.stats import rankdata
    T = score.shape[0]
    up = np.full((T, n_groups), np.nan)
    down = np.full((T, n_groups), np.nan)
    for t in range(T):
        m = mask[t] & np.isfinite(score[t]) & np.isfinite(label[t])
        n = int(m.sum())
        if n < max(50, n_groups * 3):
            continue
        r = rankdata(score[t][m])
        grp = np.minimum(((r - 1) / n * n_groups).astype(int), n_groups - 1)
        b = label[t][m].astype(float)
        for k in range(n_groups):
            sel = grp == k
            if sel.any():
                v = b[sel]
                up[t, k] = float((v > thr).mean())
                down[t, k] = float((v < -thr).mean())
    return up, down


def spread_series(score: np.ndarray, label: np.ndarray, mask: np.ndarray,
                  n_groups: int = 10, winsor=WINSOR) -> np.ndarray:
    """Per-date top-minus-bottom decile spread."""
    q = decile_means(score, label, mask, n_groups, winsor)
    return q[:, -1] - q[:, 0]


def monotonicity(q: np.ndarray) -> float:
    """Spearman correlation between decile index and its mean return."""
    mean = np.nanmean(q, axis=0)
    if not np.all(np.isfinite(mean)):
        return np.nan
    return float(spearmanr(np.arange(len(mean)), mean).statistic)


def spread_distribution(spread: np.ndarray, trim: float = 0.05) -> dict:
    """
    Location and shape of the per-date spread series.

    This is the direct test of the mean-versus-median divergence: a mean that is
    dragged below the median while the median keeps its sign is a tail problem, and
    the trimmed mean says how much of the average survives once the worst 5% of
    dates are removed.
    """
    s = spread[np.isfinite(spread)]
    if s.size < 20:
        return {}
    lo, hi = np.quantile(s, [trim, 1.0 - trim])
    core = s[(s >= lo) & (s <= hi)]
    return {
        "mean_bp": float(s.mean() * 1e4),
        "median_bp": float(np.median(s) * 1e4),
        "sd_bp": float(s.std(ddof=1) * 1e4),
        "skew": float(pd.Series(s).skew()),
        "kurt": float(pd.Series(s).kurt()),
        "q05_bp": float(lo * 1e4),
        "q95_bp": float(hi * 1e4),
        "min_bp": float(s.min() * 1e4),
        "neg_share": float((s < 0).mean()),
        "trimmed_mean_bp": float(core.mean() * 1e4),
    }


def sign_concordance(ic: np.ndarray, spread: np.ndarray) -> dict:
    """Share of dates on which IC and spread have the same sign, plus a binomial test."""
    m = np.isfinite(ic) & np.isfinite(spread) & (spread != 0) & (ic != 0)
    n = int(m.sum())
    if n < 20:
        return {"n": n, "agree": np.nan, "p_vs_half": np.nan, "corr": np.nan}
    agree = int((np.sign(ic[m]) == np.sign(spread[m])).sum())
    rho = float(spearmanr(ic[m], spread[m]).statistic)
    return {"n": n, "agree": agree / n,
            "p_vs_half": float(binomtest(agree, n, 0.5).pvalue), "corr": rho}


# ---------------------------------------------------------------------------
# One set, all periods
# ---------------------------------------------------------------------------
def set_report(score: np.ndarray, label: np.ndarray, label_z: np.ndarray,
               periods: dict, n_groups: int = 10) -> dict:
    """Full consistency block for one composite score."""
    out = {}
    for name, p in periods.items():
        rows, mask = p["rows"], p["mask"]
        s = np.asarray(score[rows])
        y = np.asarray(label[rows])
        yz = np.asarray(label_z[rows])

        ic = M.cross_sectional_ic(s, y, mask)
        ic_z = M.cross_sectional_ic(s, yz, mask)
        perf = M.perf(ic)

        q_raw = decile_means(s, y, mask, n_groups)
        q_z = decile_means(s, yz, mask, n_groups, winsor=None)
        sp_raw = q_raw[:, -1] - q_raw[:, 0]
        sp_z = q_z[:, -1] - q_z[:, 0]

        q_med = decile_stat(s, y, mask, n_groups, agg="median")
        sp_med = q_med[:, -1] - q_med[:, 0]

        raw_ok = sp_raw[np.isfinite(sp_raw)]
        z_ok = sp_z[np.isfinite(sp_z)]
        med_ok = sp_med[np.isfinite(sp_med)]
        conc = sign_concordance(ic, sp_raw)

        out[name] = {
            "n_dates": perf["n"],
            "rank_ic": perf["ic"], "rank_ic_t_nw": perf["t_nw"],
            "rank_ic_pos_share": perf["pos"],
            "spread_raw_bp": float(np.mean(raw_ok) * 1e4) if raw_ok.size else np.nan,
            "spread_raw_t": M.newey_west_tstat(raw_ok),
            "spread_rank_space": float(np.mean(z_ok)) if z_ok.size else np.nan,
            "spread_rank_t": M.newey_west_tstat(z_ok),
            "spread_median_bp": float(np.mean(med_ok) * 1e4) if med_ok.size else np.nan,
            "spread_median_t": M.newey_west_tstat(med_ok),
            "monotonicity_raw": monotonicity(q_raw),
            "monotonicity_median": monotonicity(q_med),
            "monotonicity_rank": monotonicity(q_z),
            "agree_share": conc["agree"], "agree_p": conc["p_vs_half"],
            "ic_spread_corr": conc["corr"],
            "ic_on_rank_label": float(np.nanmean(ic_z)),
        }
        for k, v in spread_distribution(sp_raw).items():
            out[name][f"dist_{k}"] = v
    return out


# ---------------------------------------------------------------------------
# Several sets side by side
# ---------------------------------------------------------------------------
def compare(pool, sets: dict[str, list[str]], label_z: np.ndarray,
            periods: dict, n_groups: int = 10) -> tuple[pd.DataFrame, dict]:
    """
    Build the composite of every factor set and tabulate the consistency metrics.

    Returns the long-format table and the raw per-set reports (for the decile detail).
    """
    label = pool.label
    rows, reports = [], {}
    for set_name, names in sets.items():
        if not names:
            continue
        score = np.mean([pool.z[n] for n in names], axis=0).astype(np.float32)
        rep = set_report(score, label, label_z, periods, n_groups)
        reports[set_name] = {"report": rep, "n_factors": len(names)}
        for period, vals in rep.items():
            rows.append({"set": set_name, "n_factors": len(names),
                         "period": period, **vals})
    return pd.DataFrame(rows), reports


def decile_table(pool, sets: dict[str, list[str]], period: dict,
                 label_z: np.ndarray, space: str = "raw",
                 n_groups: int = 10, agg: str = "mean") -> pd.DataFrame:
    """
    Decile mean (or median) returns per set, for the shape table.

    ``agg="median"`` is the cross-sectional counterpart of the per-date median:
    comparing it with ``agg="mean"`` shows whether a decile's average is carried by
    a minority of large moves inside that decile.
    """
    label = pool.label
    rows = {}
    for set_name, names in sets.items():
        if not names:
            continue
        score = np.mean([pool.z[n] for n in names], axis=0).astype(np.float32)
        target = label if space == "raw" else label_z
        winsor = WINSOR if space == "raw" else None
        if agg == "mean":
            q = decile_means(score[period["rows"]], target[period["rows"]],
                             period["mask"], n_groups, winsor)
        else:
            q = decile_stat(score[period["rows"]], target[period["rows"]],
                            period["mask"], n_groups, winsor, agg=agg)
        mean = np.nanmean(q, axis=0)
        rows[set_name] = mean * (1e4 if space == "raw" else 1.0)
    return pd.DataFrame(rows).T


def tail_table(pool, sets: dict[str, list[str]], period: dict,
               n_groups: int = 10, thr: float = 0.20) -> pd.DataFrame:
    """Mean share of +/-thr names per decile, one row per (set, side)."""
    label = pool.label
    rows = {}
    for set_name, names in sets.items():
        if not names:
            continue
        score = np.mean([pool.z[n] for n in names], axis=0).astype(np.float32)
        up, down = decile_tail_share(score[period["rows"]], label[period["rows"]],
                                     period["mask"], n_groups, thr)
        rows[(set_name, "up")] = np.nanmean(up, axis=0)
        rows[(set_name, "down")] = np.nanmean(down, axis=0)
    out = pd.DataFrame(rows).T
    out.index = pd.MultiIndex.from_tuples(out.index, names=["set", "side"])
    return out


def yearly(pool, sets: dict[str, list[str]], period: dict,
           n_groups: int = 10) -> pd.DataFrame:
    """Year-by-year IC and spread for every set, to expose regime dependence."""
    label = pool.label
    rows = []
    for set_name, names in sets.items():
        if not names:
            continue
        score = np.mean([pool.z[n] for n in names], axis=0).astype(np.float32)
        sub = score[period["rows"]]
        y = label[period["rows"]]
        mask = period["mask"]
        ic = M.cross_sectional_ic(sub, y, mask)
        sp = spread_series(sub, y, mask, n_groups)
        dates = pool.data.dates[period["rows"]]
        for year in sorted(set(dates.year)):
            m = dates.year == year
            rows.append({"set": set_name, "year": int(year),
                         "rank_ic": float(np.nanmean(ic[m])),
                         "spread_bp": float(np.nanmean(sp[m]) * 1e4),
                         "agree": float(np.nanmean(np.sign(ic[m]) == np.sign(sp[m])))})
    return pd.DataFrame(rows)
