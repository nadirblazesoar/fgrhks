# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Category D — candlestick structure persistence (README 4.2.D).

A daily candle decomposes the day into four parts: the real body (open to
close), and the two shadows. The factors below measure how often, and how
persistently, a given shape appears.

Caveat that must be repeated in any write-up: daily OHLC cannot recover the
intraday path, so a long upper shadow does not identify who sold. These factors
describe shapes, not trader behaviour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import factor
from .base import (Base, _f32, roll_quantile_lagged, rolling_corr, safe_div,
                   streak, time_index)

THR_W = 120
STREAK_CAP = 10


# ---------------------------------------------------------------------------
# Rolling means of the candle parts
# ---------------------------------------------------------------------------
def _roll_mean(x: pd.DataFrame, w: int) -> pd.DataFrame:
    return _f32(x.rolling(w, min_periods=max(3, w // 2)).mean())


@factor("D", formula="mean(body) over 5 days", inputs="open, close, high, low",
        params={"window": 5}, direction="?",
        note="Average real-body share. High values mean the session closed far "
             "from its open, i.e. directional rather than indecisive trading.")
def body_mean_5(b: Base) -> pd.DataFrame:
    return _roll_mean(b.body, 5)


@factor("D", formula="std(body) over 10 days", inputs="open, close, high, low",
        params={"window": 10}, direction="?",
        note="Variability of the body share: how inconsistent the candle "
             "structure has been.")
def body_std_10(b: Base) -> pd.DataFrame:
    return _f32(b.body.rolling(10, min_periods=5).std())


@factor("D", formula="mean(upper) over 5 days", inputs="high, open, close",
        params={"window": 5}, direction="-",
        note="Average upper-shadow share. Persistent upper shadows mean sellers "
             "repeatedly push the price back down within the day.")
def upper_mean_5(b: Base) -> pd.DataFrame:
    return _roll_mean(b.upper, 5)


@factor("D", formula="mean(lower) over 5 days", inputs="low, open, close",
        params={"window": 5}, direction="+",
        note="Average lower-shadow share: repeated intraday buying support.")
def lower_mean_5(b: Base) -> pd.DataFrame:
    return _roll_mean(b.lower, 5)


@factor("D", formula="(mean upper - mean lower) / (mean upper + mean lower)",
        inputs="high, low, open, close", params={"window": 5}, direction="-",
        note="Shadow asymmetry in [-1, 1]. Positive means upper shadows "
             "dominate, i.e. selling pressure inside the day.")
def shadow_asym_5(b: Base) -> pd.DataFrame:
    u = b.upper.rolling(5, min_periods=3).mean()
    d = b.lower.rolling(5, min_periods=3).mean()
    return safe_div(u - d, u + d)


@factor("D", formula="mean close_pos over 5 days", inputs="high, low, close",
        params={"window": 5}, direction="+",
        note="Average position of the close inside the daily range. Near one "
             "means closes cluster at the high of the day.")
def close_pos_mean_5(b: Base) -> pd.DataFrame:
    return _roll_mean(b.close_pos, 5)


@factor("D", formula="corr(close_pos_{t-j}, j) over 10 days",
        inputs="high, low, close", params={"window": 10}, direction="+",
        note="Trend in intraday strength: is the close moving towards the high "
             "of the range, day after day?")
def close_pos_trend_10(b: Base) -> pd.DataFrame:
    return rolling_corr(b.close_pos, time_index(b.close_pos), 10)


# ---------------------------------------------------------------------------
# Persistence of a candle shape
# ---------------------------------------------------------------------------
def _shape_streak(x: pd.DataFrame, q: float, above: bool) -> pd.DataFrame:
    thr = roll_quantile_lagged(x, THR_W, q)
    cond = (x > thr) if above else (x < thr)
    return streak(cond.where(x.notna() & thr.notna()), cap=STREAK_CAP)


@factor("D", formula="run length of upper > lagged 70% quantile", inputs="high",
        params={"quantile": 0.70, "cap": STREAK_CAP}, direction="-",
        note="Persistently long upper shadows.")
def long_upper_streak(b: Base) -> pd.DataFrame:
    return _shape_streak(b.upper, 0.70, above=True)


@factor("D", formula="run length of lower > lagged 70% quantile", inputs="low",
        params={"quantile": 0.70, "cap": STREAK_CAP}, direction="+",
        note="Persistently long lower shadows (intraday support).")
def long_lower_streak(b: Base) -> pd.DataFrame:
    return _shape_streak(b.lower, 0.70, above=True)


@factor("D", formula="run length of body > lagged 70% quantile",
        inputs="open, close, high, low", params={"quantile": 0.70,
                                                 "cap": STREAK_CAP},
        direction="?", note="Persistently large real bodies (decisive sessions).")
def big_body_streak(b: Base) -> pd.DataFrame:
    return _shape_streak(b.body, 0.70, above=True)


@factor("D", formula="run length of body < lagged 30% quantile",
        inputs="open, close, high, low", params={"quantile": 0.30,
                                                 "cap": STREAK_CAP},
        direction="?", note="Persistently small bodies (indecision, doji-like).")
def small_body_streak(b: Base) -> pd.DataFrame:
    return _shape_streak(b.body, 0.30, above=False)


# ---------------------------------------------------------------------------
# Frequency of a candle shape
# ---------------------------------------------------------------------------
def _shape_freq(x: pd.DataFrame, thr: float, w: int) -> pd.DataFrame:
    hit = (x > thr).astype(np.float32).where(x.notna())
    return _f32(hit.rolling(w, min_periods=max(3, w // 2)).mean())


@factor("D", formula="share of days with upper > 0.3 in the last 10 days",
        inputs="high, open, close", params={"threshold": 0.3, "window": 10},
        direction="-",
        note="Frequency of upper shadows covering more than 30% of the range. "
             "The cutoff is an initial candidate, to be re-selected on training.")
def upper_freq_10(b: Base) -> pd.DataFrame:
    return _shape_freq(b.upper, 0.3, 10)


@factor("D", formula="share of days with lower > 0.3 in the last 10 days",
        inputs="low, open, close", params={"threshold": 0.3, "window": 10},
        direction="+",
        note="Frequency of lower shadows above 30% of the range.")
def lower_freq_10(b: Base) -> pd.DataFrame:
    return _shape_freq(b.lower, 0.3, 10)


@factor("D", formula="share of days with body < 0.1 in the last 10 days",
        inputs="open, close, high, low", params={"threshold": 0.1,
                                                 "window": 10},
        direction="?", note="Frequency of doji-like sessions with a tiny body.")
def doji_freq_10(b: Base) -> pd.DataFrame:
    hit = (b.body < 0.1).astype(np.float32).where(b.body.notna())
    return _f32(hit.rolling(10, min_periods=5).mean())


@factor("D", formula="mean gap over 5 days", inputs="open, close",
        params={"window": 5}, direction="-",
        note="Average overnight gap. Separate from the intraday return, so it "
             "captures information arriving outside the continuous session.")
def gap_mean_5(b: Base) -> pd.DataFrame:
    return _roll_mean(b.gap, 5)


@factor("D", formula="mean intraday return over 5 days", inputs="open, close",
        params={"window": 5}, direction="-",
        note="Average open-to-close return, i.e. the continuous-session part.")
def intraday_mean_5(b: Base) -> pd.DataFrame:
    return _roll_mean(b.intraday, 5)
