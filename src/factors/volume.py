from __future__ import annotations

import numpy as np
import pandas as pd

from . import factor
from .base import (Base, _f32, roll_quantile_lagged, rolling_corr, safe_div,
                   streak, switch_count, time_index)

THR_W = 120
STREAK_CAP = 15
ABNORMAL_HIGH = 1.5      # initial candidate, to be re-selected on the training set
ABNORMAL_LOW = 0.7


# ---------------------------------------------------------------------------
# Relative volume level
# ---------------------------------------------------------------------------
@factor("C", formula="V_t / mean(V over the previous 5 days)", inputs="volume",
        params={"window": 5}, direction="-",
        note="Short-run volume surge. In A shares high turnover predicts lower "
             "future returns, so the expected sign is negative (README C).")
def rel_vol_5(b: Base) -> pd.DataFrame:
    return b.rel_vol(5)


@factor("C", formula="V_t / mean(V over the previous 20 days)", inputs="volume",
        params={"window": 20}, direction="-",
        note="One-month relative volume; smoother than the 5-day version.")
def rel_vol_20(b: Base) -> pd.DataFrame:
    return b.rel_vol(20)


@factor("C", formula="log(1+V_t) - log(1+V_{t-1})", inputs="volume", params={},
        direction="-",
        note="Daily change in log volume. Scale-free and robust to the level.")
def dlog_vol(b: Base) -> pd.DataFrame:
    return b.dlog_vol


# ---------------------------------------------------------------------------
# Volume state persistence
# ---------------------------------------------------------------------------
def _high_volume_state(b: Base) -> pd.DataFrame:
    vr = b.rel_vol(5)
    thr = roll_quantile_lagged(vr, THR_W, 0.70)
    return (vr > thr).where(vr.notna() & thr.notna())


@factor("C", formula="run length of rel_vol_5 > lagged 70% quantile",
        inputs="volume", params={"threshold_window": THR_W, "quantile": 0.70,
                                 "cap": STREAK_CAP}, direction="-",
        note="Days of sustained abnormal volume. Level of volume pressure "
             "rather than a single spike.")
def relvol_expand_streak(b: Base) -> pd.DataFrame:
    return streak(_high_volume_state(b), cap=STREAK_CAP)


@factor("C", formula="run length of rel_vol_5 < lagged 30% quantile",
        inputs="volume", params={"threshold_window": THR_W, "quantile": 0.30,
                                 "cap": STREAK_CAP}, direction="?",
        note="Days of sustained drying-up in volume, often a precursor of "
             "breakouts or of illiquidity.")
def relvol_shrink_streak(b: Base) -> pd.DataFrame:
    vr = b.rel_vol(5)
    thr = roll_quantile_lagged(vr, THR_W, 0.30)
    return streak((vr < thr).where(vr.notna() & thr.notna()), cap=STREAK_CAP)


@factor("C", formula="run length of dlog_vol > 0", inputs="volume", params={},
        direction="-", note="Consecutive days of increasing volume.")
def volume_grow_streak(b: Base) -> pd.DataFrame:
    d = b.dlog_vol
    return streak((d > 0).where(d.notna()), cap=STREAK_CAP)


@factor("C", formula="run length of dlog_vol < 0", inputs="volume", params={},
        direction="?", note="Consecutive days of decreasing volume.")
def volume_fall_streak(b: Base) -> pd.DataFrame:
    d = b.dlog_vol
    return streak((d < 0).where(d.notna()), cap=STREAK_CAP)


@factor("C", formula="share of days with rel_vol_5 > 1.5 in the last 10 days",
        inputs="volume", params={"window": 10, "threshold": ABNORMAL_HIGH},
        direction="-",
        note="Frequency of abnormal volume days. The fixed cutoff 1.5 is an "
             "initial candidate and must be re-selected on the training period.")
def abnormal_vol_freq_10(b: Base) -> pd.DataFrame:
    hit = (b.rel_vol(5) > ABNORMAL_HIGH).astype(np.float32).where(
        b.rel_vol(5).notna())
    return _f32(hit.rolling(10, min_periods=5).mean())


@factor("C", formula="number of high/low volume state switches in 10 days",
        inputs="volume", params={"window": 10}, direction="?",
        note="Volume regime churn.")
def volume_state_switch_10(b: Base) -> pd.DataFrame:
    return switch_count(_high_volume_state(b), 10)


# ---------------------------------------------------------------------------
# Volume distribution within the stock
# ---------------------------------------------------------------------------
@factor("C", formula="std(V over 20 days) / mean(V over 20 days)",
        inputs="volume", params={"window": 20}, direction="?",
        note="Coefficient of variation of volume: lumpiness of trading.")
def volume_cv_20(b: Base) -> pd.DataFrame:
    v = b.volume
    return safe_div(v.rolling(20, min_periods=10).std(),
                    v.rolling(20, min_periods=10).mean())


@factor("C", formula="corr(log V_{t-j}, j) over 20 days", inputs="volume",
        params={"window": 20}, direction="?",
        note="Monotone volume trend: +1 for steadily rising volume, -1 for "
             "steadily falling.")
def log_vol_trend_20(b: Base) -> pd.DataFrame:
    lv = np.log1p(b.volume)
    return rolling_corr(lv, time_index(lv), 20)


@factor("C", formula="(log V_t - rolling mean 20) / rolling std 20",
        inputs="volume", params={"window": 20}, direction="-",
        note="Within-stock standardised log volume. Comparable across stocks "
             "because both the mean and the scale come from the same stock.")
def log_vol_z_20(b: Base) -> pd.DataFrame:
    lv = np.log1p(b.volume)
    mu = lv.rolling(20, min_periods=10).mean()
    sd = lv.rolling(20, min_periods=10).std()
    return safe_div(lv - mu, sd)


@factor("C", formula="corr(r, dlogV) over 20 days", inputs="ret, volume",
        params={"window": 20}, direction="-",
        note="Price-volume co-movement. Positive values mean volume rises on "
             "up days; in A shares this often precedes reversal.")
def pv_corr_20(b: Base) -> pd.DataFrame:
    return rolling_corr(b.ret, b.dlog_vol, 20)


@factor("C", formula="mean(rel_vol_5) over 20 days", inputs="volume",
        params={"window": 20}, direction="-",
        note="Average relative volume over a month: a smoothed turnover proxy "
             "that does not need shares outstanding.")
def rel_vol_mean_20(b: Base) -> pd.DataFrame:
    vr = b.rel_vol(5)
    return _f32(vr.rolling(20, min_periods=10).mean())


@factor("C", formula="rel_vol_5 - rel_vol_20", inputs="volume", params={},
        direction="-",
        note="Short- versus long-run volume: positive when trading has just "
             "picked up relative to the monthly norm.")
def rel_vol_spread(b: Base) -> pd.DataFrame:
    return _f32(b.rel_vol(5) - b.rel_vol(20))

