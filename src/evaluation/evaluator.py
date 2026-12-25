# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Evaluation interface shared by every model.

The evaluator is deliberately torch-free: models produce a (T, N) numpy array of
factor values and the evaluator turns it into the same numbers the grid and random
searches reported, so the three methods can be compared line by line.

It also owns two things that are easy to get wrong inside a training loop:
  * **orientation** — the sign is estimated on the training period once;
  * **early stopping** — the score is a real rank IC on the validation period,
    not the training loss, because the training loss is a differentiable proxy.
"""
from __future__ import annotations

import numpy as np

import metrics as M


class Evaluator:
    """RankIC-based evaluation on the three fixed periods."""

    def __init__(self, label: np.ndarray, periods: dict[str, dict],
                 nw_lags: int = 5, min_obs: int = 30):
        self.label = label
        self.periods = periods
        self.nw_lags = nw_lags
        self.min_obs = min_obs

    # ------------------------------------------------------------------ util
    def ic(self, factor: np.ndarray, period: str,
           method: str = "spearman") -> np.ndarray:
        """Per-date IC series for one period (rank IC by default)."""
        p = self.periods[period]
        return M.cross_sectional_ic(factor[p["rows"]], self.label[p["rows"]],
                                    p["mask"], min_obs=self.min_obs, method=method)

    def ic_both(self, factor: np.ndarray, period: str) -> dict:
        """Rank IC and plain IC for one period, as (ic, rank_ic) summaries."""
        return {"ic": M.perf(self.ic(factor, period, "pearson")),
                "rank_ic": M.perf(self.ic(factor, period, "spearman"))}

    def expand(self, rows: np.ndarray, values: np.ndarray,
               n_dates: int | None = None, n_stocks: int | None = None) -> np.ndarray:
        """Scatter a (len(rows), N) block into a full (T, N) array of NaN."""
        if n_dates is None:
            n_dates = int(np.max(self.periods["test"]["rows"])) + 1
        n_dates = max(n_dates, int(rows.max()) + 1)
        if n_stocks is None:
            n_stocks = values.shape[1]
        out = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)
        out[rows] = values
        return out

    def aligned_both(self, factor: np.ndarray, sign: float | None = None) -> dict:
        """
        Rank IC and plain IC for every period, aligned by one orientation.

        The orientation is taken from the training period (of this factor unless
        `sign` is supplied). Reporting both metrics is what lets us check that a
        factor ranks well and has a linear relation at the same time; aligning them
        with a single sign is what makes "higher is better" unambiguous.

        Returns {"sign": s, "rank_ic_<period>": ..., "ic_<period>": ...}
        """
        if sign is None:
            sign = M.fix_sign(self.ic(factor, "train"))
        out = {"sign": sign}
        for p in self.periods:
            rk = M.perf(self.ic(factor, p, "spearman"))
            pe = M.perf(self.ic(factor, p, "pearson"))
            out[f"rank_ic_{p}"] = sign * rk["ic"]
            out[f"ic_{p}"] = sign * pe["ic"]
            out[f"rank_icir_{p}"] = sign * rk["icir"]
        return out

    # ---------------------------------------------------------------- report
    def report(self, factor: np.ndarray, sign: float | None = None) -> dict:
        """
        IC statistics for every period.

        When `sign` is None the orientation is taken from the training period, so
        the same rule is applied no matter which model produced the factor.
        """
        ics = {p: self.ic(factor, p) for p in self.periods}
        if sign is None:
            sign = M.fix_sign(ics["train"])
        out = {"sign": sign}
        for p, ic in ics.items():
            out[p] = M.aligned_perf(ic, sign, nw_lags=self.nw_lags)
            out[f"ic_{p}"] = ic
        return out

    def score(self, factor: np.ndarray, period: str = "valid",
              sign: float | None = None) -> float:
        """
        Scalar used for early stopping and model selection: the mean IC of one
        period after applying the training-period orientation. NaN if the period
        has too few usable dates.
        """
        ic = self.ic(factor, period)
        if sign is None:
            sign = M.fix_sign(self.ic(factor, "train"))
        if not np.isfinite(sign):
            return float("nan")
        return float(sign * np.nanmean(ic))

    # ------------------------------------------------------------- tabulation
    @staticmethod
    def row(prefix: str, rep: dict) -> dict:
        """Flatten a per-period report into the column naming used by the searches."""
        row = {}
        for p in ("train", "valid", "test"):
            if p not in rep:
                continue
            for key in ("n", "ic", "icir", "t", "t_nw", "pos"):
                row[f"{prefix}{key}_{p}"] = rep[p].get(key, np.nan)
        return row


