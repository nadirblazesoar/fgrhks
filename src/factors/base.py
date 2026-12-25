# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Base series and low-level helpers shared by all factor modules.

Everything here is computed **stock by stock**: no statistic ever crosses two
stocks, so a missing or suspended day in one name cannot contaminate another.
Timing is strictly causal: rolling windows are right-aligned and every
threshold is shifted by one day, so the value at date t only uses data up to t.

Conventions
  * input/output are wide frames: index = trading date, columns = stock id
  * warm-up periods produce NaN; nothing is forward- or back-filled
  * division by zero and infinite values become NaN
"""
from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
PANEL = PROC / "panel_wide.pkl"

EPS = 1e-12
FRESH_DAYS = 5              # IPO window excluded from every factor
MIN_RATIO = 0.02            # drop series that collapse towards zero (see EDA)


# ---------------------------------------------------------------------------
# Panel loading
# ---------------------------------------------------------------------------
def load_panel() -> dict:
    """Load the frozen wide panel and drop degenerate back-adjusted series."""
    with open(PANEL, "rb") as f:
        panel = pickle.load(f)
    close = panel["close"]
    with np.errstate(all="ignore"):
        ratio = close.min() / close.median()
    bad = (close <= 0).any() | (ratio < MIN_RATIO)
    if bad.any():
        cols = list(close.columns[bad])
        panel = {k: v.drop(columns=cols) for k, v in panel.items()}
    return panel


def valid_price(panel: dict) -> pd.DataFrame:
    """True where all four prices are strictly positive."""
    return ((panel["open"] > 0) & (panel["high"] > 0)
            & (panel["low"] > 0) & (panel["close"] > 0))


def _f32(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan).astype(np.float32)


# ---------------------------------------------------------------------------
# Container for the base series
# ---------------------------------------------------------------------------
class Base:
    """
    Holds the primitive series every factor is built from.

    Attributes (all wide frames, float32 unless noted)
        open, high, low, close, volume   raw prices and volume
        valid                            bool, all prices positive
        not_fresh                        bool, outside the first FRESH_DAYS days
        ret        r_t   = C_t / C_{t-1} - 1
        gap        g_t   = O_t / C_{t-1} - 1
        intraday   i_t   = C_t / O_t - 1
        amp        a_t   = (H_t - L_t) / C_{t-1}
        body       |C_t - O_t| / (H_t - L_t)
        upper      (H_t - max(O_t, C_t)) / (H_t - L_t)
        lower      (min(O_t, C_t) - L_t) / (H_t - L_t)
        close_pos  (C_t - L_t) / (H_t - L_t)
        dlog_vol   log(1+V_t) - log(1+V_{t-1})
    """

    def __init__(self, panel: dict):
        self.panel = panel
        self.open = panel["open"]
        self.high = panel["high"]
        self.low = panel["low"]
        self.close = panel["close"]
        self.volume = panel["volume"]
        o, h, l, c, v = (self.open, self.high, self.low,
                         self.close, self.volume)

        self.valid = valid_price(panel)
        self.not_fresh = self.close.notna().cumsum() > FRESH_DAYS

        cp = c.shift(1).where(c.shift(1) > 0)
        rng = (h - l).where((h - l) > 0)
        with np.errstate(all="ignore"):
            self.ret = _f32(c / cp - 1.0)
            self.gap = _f32(o / cp - 1.0)
            self.intraday = _f32(c / o - 1.0)
            self.amp = _f32((h - l) / cp)
            self.body = _f32((c - o).abs() / rng)
            self.upper = _f32((h - np.fmax(o, c)) / rng)
            self.lower = _f32((np.fmin(o, c) - l) / rng)
            self.close_pos = _f32((c - l) / rng)
            self.dlog_vol = _f32(np.log1p(v) - np.log1p(v.shift(1)))

        # keep every derived series NaN outside valid prices
        for name in ("ret", "gap", "intraday", "amp", "body",
                     "upper", "lower", "close_pos", "dlog_vol"):
            setattr(self, name, getattr(self, name).where(self.valid))

        self._relvol: dict[int, pd.DataFrame] = {}
        self._mask: pd.DataFrame | None = None

    # -- lazy helpers -------------------------------------------------------
    def rel_vol(self, window: int) -> pd.DataFrame:
        """
        Relative volume V_t / mean(V over the previous `window` days).

        The mean is computed on the window ending at t (inclusive), so the
        factor still uses only information available at t.
        """
        if window not in self._relvol:
            base = self.volume.rolling(window, min_periods=max(2, window // 2)).mean()
            with np.errstate(all="ignore"):
                self._relvol[window] = _f32(self.volume / base.where(base > 0))
        return self._relvol[window]

    @property
    def mask(self) -> pd.DataFrame:
        """Standard usable-observation mask: valid price and outside the IPO window."""
        if self._mask is None:
            self._mask = (self.valid & self.not_fresh).fillna(False)
        return self._mask


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------
def safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """a / b with zeros and infinities mapped to NaN."""
    with np.errstate(all="ignore"):
        return _f32(a / b.where(b.abs() > EPS))


def roc(x: pd.DataFrame, window: int) -> pd.DataFrame:
    """Rolling rate of change over `window` days (backward looking)."""
    return _f32(x / x.shift(window).where(x.shift(window).abs() > EPS) - 1.0)


def streak(cond: pd.DataFrame, cap: int | None = None,
           reset_on_nan: bool = True) -> pd.DataFrame:
    """
    Length of the current run of True values, restarting at every False.

    cond must be boolean-like with NaN for missing observations. A NaN breaks
    the run and returns NaN for that date (unless reset_on_nan is False, in
    which case it merely breaks the run).
    """
    nan = cond.isna().values
    arr = cond.fillna(False).values.astype(bool)
    arr = np.where(nan, False, arr)

    out = np.zeros(arr.shape, dtype=np.float32)
    run = np.zeros(arr.shape[1], dtype=np.float32)
    for i in range(arr.shape[0]):
        run = np.where(arr[i], run + 1.0, 0.0)
        out[i] = run
    res = pd.DataFrame(out, index=cond.index, columns=cond.columns)
    if cap is not None:
        res = res.clip(upper=cap)
    if reset_on_nan:
        res = res.where(~nan)
    return _f32(res)


def switch_count(cond: pd.DataFrame, window: int) -> pd.DataFrame:
    """Number of state changes of `cond` inside a rolling window."""
    c = cond.fillna(False).astype(np.int8)
    chg = c.diff().fillna(0) != 0
    chg = chg.astype(np.float32).where(~cond.isna())
    return _f32(chg.rolling(window, min_periods=max(3, window // 2)).sum())


def rolling_rank_last(x: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    Percentile rank of the most recent observation inside its own trailing
    window, i.e. share of the window that is <= x_t. In [0, 1].
    """
    x = x.where(np.isfinite(x))
    num = pd.DataFrame(0.0, index=x.index, columns=x.columns)
    cnt = pd.DataFrame(0.0, index=x.index, columns=x.columns)
    for k in range(window):
        past = x.shift(k)
        valid = past.notna() & x.notna()
        num = num + (past <= x).where(valid, 0.0)
        cnt = cnt + valid.astype(np.float32)
    with np.errstate(all="ignore"):
        out = num / cnt.where(cnt >= max(3, window // 2))
    return _f32(out)


def roll_quantile_lagged(x: pd.DataFrame, window: int, q: float) -> pd.DataFrame:
    """
    Rolling quantile of x shifted by one day.

    Shifting is what makes the threshold causal: the cutoff used at date t is
    built from data up to t-1 only.
    """
    return x.rolling(window, min_periods=max(5, window // 2)).quantile(q).shift(1)


def roll_mean_lagged(x: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(window, min_periods=max(2, window // 2)).mean().shift(1)


def rolling_corr(x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
    """Rolling Pearson correlation between two same-shaped frames."""
    return _f32(x.rolling(window, min_periods=max(5, window // 2)).corr(y))


def time_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Same shape as `frame`, value = 0,1,2,... per column (for trend slopes)."""
    t = np.arange(len(frame), dtype=np.float32)[:, None]
    return pd.DataFrame(np.repeat(t, frame.shape[1], axis=1),
                        index=frame.index, columns=frame.columns)


def decay_sum(x: pd.DataFrame, window: int, decay: float) -> pd.DataFrame:
    """
    Exponentially weighted sum over the last `window` days.

        F_t = sum_{j=0}^{window-1} w_j x_{t-j},   w_j = decay^j / sum_k decay^k

    Weights are normalised, so factors built with different (window, decay)
    are on the same scale and directly comparable (README 4.2.E).
    """
    if not 0 < decay <= 1:
        raise ValueError("decay must be in (0, 1]")
    num = pd.DataFrame(0.0, index=x.index, columns=x.columns)
    den = 0.0
    for j in range(window):
        w = decay ** j
        num = num + w * x.shift(j).fillna(0.0)
        den += w
    return _f32(num / den)

