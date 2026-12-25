# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Correlation-based de-duplication (README Step 3, 6.1).

Two factors that rank the cross-section almost identically carry almost the same
information; keeping both inflates the factor count without adding predictive power.
This module measures the redundancy and collapses it.

Method
  1. Each factor is **cross-sectionally ranked per date** inside the training period.
     Ranking first removes the time-series variation in scale, so the correlation
     measures "do these two factors sort stocks the same way", not "do they move
     together over the decade".
  2. Factors have different warm-up lengths, so ranking is restricted to the
     stock-days where **all** factors are available. Correlating two factors on
     different universes would make the matrix depend on coverage, not content.
  3. The pooled correlation matrix over (date, stock) observations gives one number
     per factor pair; `1 - |rho|` is the distance fed to average-linkage clustering.
  4. Each cluster keeps **one representative**: the member with the highest training
     ICIR (or another score supplied by the caller).

Everything is estimated on training data; the threshold and the representative choice
are decisions, so the caller must not re-tune them on the test period.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata


def pooled_ranked(factors: dict[str, np.ndarray], period: dict,
                  min_per_date: int = 30) -> tuple[list[str], np.ndarray]:
    """
    Per-date cross-sectional ranks of every factor on a common sample.

    Two details keep this cheap and correct:
      * the common sample is the intersection of *availability*, not of values, so it
        is computed from `isfinite` before any ranking;
      * ranking uses `DataFrame.rank(axis=1)` (implemented in C) rather than a Python
        loop over dates, and the pooled vector is taken with a single boolean mask in
        row-major order, which is identical for every factor.
    """
    rows, mask = period["rows"], period["mask"]
    names = list(factors)
    subs = {n: np.asarray(factors[n][rows]) for n in names}

    common = mask.copy()
    for s in subs.values():
        common &= np.isfinite(s)
    keep = common.sum(axis=1) >= min_per_date
    common = common[keep]

    pieces = []
    for n in names:
        s = subs[n][keep]
        ranked = pd.DataFrame(s).rank(axis=1, method="average").values
        pooled = ranked[common]
        pieces.append(np.asarray(pooled, dtype=np.float64))
    return names, np.vstack(pieces)

def correlation_matrix(factors: dict[str, np.ndarray], period: dict) -> pd.DataFrame:
    """Pairwise correlation of the ranked factors on the common training sample."""
    names, mat = pooled_ranked(factors, period)
    x = mat - mat.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    sd[sd == 0] = np.nan
    x = x / sd
    corr = np.corrcoef(np.nan_to_num(x))
    return pd.DataFrame(corr, index=names, columns=names)


def cluster(corr: pd.DataFrame, threshold: float = 0.85,
            linkage_method: str = "average") -> pd.Series:
    """
    Cluster factors so that anything above the threshold ends up together.

    Distance is `1 - |rho|`, so a factor and its mirror image count as redundant.
    """
    dist = 1.0 - corr.abs().values
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0
    z = linkage(squareform(dist, checks=False), method=linkage_method)
    labels = fcluster(z, t=1.0 - threshold, criterion="distance")
    return pd.Series(labels, index=corr.index, name="cluster")


def pick_representatives(clusters: pd.Series, score: pd.Series) -> dict[int, str]:
    """Highest-scoring member of each cluster (score is normally training ICIR)."""
    best = {}
    for cid, members in clusters.groupby(clusters).groups.items():
        s = score.reindex(list(members)).fillna(-np.inf)
        best[int(cid)] = str(s.idxmax())
    return best


def dedup(factors: dict[str, np.ndarray], period: dict, score: pd.Series,
          threshold: float = 0.85) -> dict:
    """
    Full de-duplication.

    Returns kept names, the cluster assignment, the correlation matrix, the
    representative map and the dropped names.
    """
    corr = correlation_matrix(factors, period)
    clusters = cluster(corr, threshold)
    reps = pick_representatives(clusters, score)
    kept = sorted(reps.values())
    return {"kept": kept, "clusters": clusters, "reps": reps, "corr": corr,
            "threshold": threshold,
            "dropped": [n for n in factors if n not in kept]}

