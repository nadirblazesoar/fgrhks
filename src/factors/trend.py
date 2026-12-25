# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Category A — price direction and trend persistence (README 4.2.A).

All factors here describe *how long* a directional state has lasted, rather than
how large a move was. Consecutive-run factors are capped: an unbounded run is
dominated by a handful of extreme names and its cross-sectional distribution
becomes almost degenerate.

Timing: a factor observable at the close of day t uses returns up to t, and the
label is the return from t+1 to t+5. No overlap between them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import factor
from .base import (Base, _f32, rolling_corr, safe_div, streak, switch_count,
                   time_index)

STREAK_CAP = 10


# ---------------------------------------------------------------------------
# Consecutive runs
# ---------------------------------------------------------------------------
@factor("A", formula="length of the current run of r_t > 0, capped at 10",
        inputs="ret", params={"cap": STREAK_CAP}, direction="-",
        note="Consecutive up days. Under short-horizon reversal a long run of "
             "gains predicts weaker future returns, hence a negative IC.")
def up_streak(b: Base) -> pd.DataFrame:
    return streak(b.ret > 0, cap=STREAK_CAP)


@factor("A", formula="length of the current run of r_t < 0, capped at 10",
        inputs="ret", params={"cap": STREAK_CAP}, direction="+",
        note="Mirror image of up_streak; a run of losses is expected to reverse.")
def down_streak(b: Base) -> pd.DataFrame:
    return streak(b.ret < 0, cap=STREAK_CAP)


@factor("A", formula="length of the current run of C_t > O_t, capped at 10",
        inputs="open, close", params={"cap": STREAK_CAP}, direction="-",
        note="Consecutive bullish candles. Uses the candle body only, so it "
             "differs from up_streak when the open gaps down.")
def yang_streak(b: Base) -> pd.DataFrame:
    cond = (b.close > b.open).where(b.valid)
    return streak(cond, cap=STREAK_CAP)


@factor("A", formula="length of the current run of C_t < O_t, capped at 10",
        inputs="open, close", params={"cap": STREAK_CAP}, direction="+",
        note="Consecutive bearish candles.")
def yin_streak(b: Base) -> pd.DataFrame:
    cond = (b.close < b.open).where(b.valid)
    return streak(cond, cap=STREAK_CAP)


@factor("A", formula="up_streak - down_streak", inputs="ret", params={},
        direction="-",
        note="Net run length: positive when the current streak is upward. "
             "Combines the two runs into one signed duration measure.")
def streak_net(b: Base) -> pd.DataFrame:
    return _f32(streak(b.ret > 0, cap=STREAK_CAP)
                - streak(b.ret < 0, cap=STREAK_CAP))


@factor("A", formula="length of the current run of C_t >= max(C_{t-L+1..t}), capped",
        inputs="close", params={"window": 20, "cap": STREAK_CAP}, direction="+",
        note="Consecutive new L-day highs. A breakout-persistence measure; the "
             "rolling maximum includes today, so the information set is still "
             "restricted to t and earlier.")
def new_high_streak_20(b: Base) -> pd.DataFrame:
    roll_max = b.close.rolling(20, min_periods=5).max()
    cond = (b.close >= roll_max).where(b.valid)
    return streak(cond, cap=STREAK_CAP)


@factor("A", formula="length of the current run of C_t <= min(C_{t-L+1..t}), capped",
        inputs="close", params={"window": 20, "cap": STREAK_CAP}, direction="-",
        note="Consecutive new L-day lows.")
def new_low_streak_20(b: Base) -> pd.DataFrame:
    roll_min = b.close.rolling(20, min_periods=5).min()
    cond = (b.close <= roll_min).where(b.valid)
    return streak(cond, cap=STREAK_CAP)


# ---------------------------------------------------------------------------
# Frequency of up days
# ---------------------------------------------------------------------------
def _up_ratio(b: Base, window: int) -> pd.DataFrame:
    pos = (b.ret > 0).astype(np.float32).where(b.ret.notna())
    return _f32(pos.rolling(window, min_periods=max(3, window // 2)).mean())


@factor("A", formula="mean(1[r_t > 0]) over the last 5 days", inputs="ret",
        params={"window": 5}, direction="-",
        note="Share of up days, a bounded analogue of momentum. Reversal "
             "argument gives a negative expected sign.")
def up_ratio_5(b: Base) -> pd.DataFrame:
    return _up_ratio(b, 5)


@factor("A", formula="mean(1[r_t > 0]) over the last 10 days", inputs="ret",
        params={"window": 10}, direction="-",
        note="Same as up_ratio_5 at a longer horizon.")
def up_ratio_10(b: Base) -> pd.DataFrame:
    return _up_ratio(b, 10)


@factor("A", formula="mean(1[r_t > 0]) over the last 20 days", inputs="ret",
        params={"window": 20}, direction="-",
        note="Same as up_ratio_5 at a one-month horizon.")
def up_ratio_20(b: Base) -> pd.DataFrame:
    return _up_ratio(b, 20)


# ---------------------------------------------------------------------------
# Direction consistency
# ---------------------------------------------------------------------------
def _consistency(b: Base, window: int) -> pd.DataFrame:
    """|sum of returns| / sum of absolute returns: 1 = one-way, 0 = choppy."""
    num = b.ret.rolling(window, min_periods=max(3, window // 2)).sum().abs()
    den = b.ret.abs().rolling(window, min_periods=max(3, window // 2)).sum()
    return safe_div(num, den)


@factor("A", formula="|sum_{j<5} r_{t-j}| / sum_{j<5} |r_{t-j}|", inputs="ret",
        params={"window": 5}, direction="-",
        note="Direction efficiency over one week. High values mean the move "
             "was one-directional rather than noisy.")
def dir_consistency_5(b: Base) -> pd.DataFrame:
    return _consistency(b, 5)


@factor("A", formula="|sum_{j<10} r_{t-j}| / sum_{j<10} |r_{t-j}|", inputs="ret",
        params={"window": 10}, direction="-",
        note="Direction efficiency over two weeks.")
def dir_consistency_10(b: Base) -> pd.DataFrame:
    return _consistency(b, 10)


@factor("A", formula="|sum_{j<20} r_{t-j}| / sum_{j<20} |r_{t-j}|", inputs="ret",
        params={"window": 20}, direction="-",
        note="Direction efficiency over one month.")
def dir_consistency_20(b: Base) -> pd.DataFrame:
    return _consistency(b, 20)


# ---------------------------------------------------------------------------
# Switching frequency
# ---------------------------------------------------------------------------
@factor("A", formula="number of sign changes of r_t within the last 10 days",
        inputs="ret", params={"window": 10}, direction="?",
        note="Rapid switching indicates choppy, news-driven trading. The sign "
             "is not fixed ex ante; it is expected to interact with volatility.")
def sign_switch_10(b: Base) -> pd.DataFrame:
    cond = (b.ret > 0).where(b.ret.notna())
    return switch_count(cond, 10)


@factor("A", formula="number of sign changes of r_t within the last 20 days",
        inputs="ret", params={"window": 20}, direction="?",
        note="Same as sign_switch_10 at a longer horizon.")
def sign_switch_20(b: Base) -> pd.DataFrame:
    cond = (b.ret > 0).where(b.ret.notna())
    return switch_count(cond, 20)


# ---------------------------------------------------------------------------
# Trend slope of the close
# ---------------------------------------------------------------------------
def _close_trend(b: Base, window: int) -> pd.DataFrame:
    """
    Correlation between log close and a linear time counter.

    A scale-free slope: +1 for a perfectly monotone rise, -1 for a monotone
    fall, around 0 for a sawtooth. Correlation is used instead of an OLS slope
    so the factor does not inherit the price level.
    """
    logp = np.log(b.close.where(b.valid))
    ti = time_index(logp)
    return rolling_corr(logp, ti, window)


@factor("A", formula="corr(log C_{t-j}, j) over the last 10 days",
        inputs="close", params={"window": 10}, direction="-",
        note="Monotonicity of the price path over two weeks.")
def close_trend_10(b: Base) -> pd.DataFrame:
    return _close_trend(b, 10)


@factor("A", formula="corr(log C_{t-j}, j) over the last 20 days",
        inputs="close", params={"window": 20}, direction="-",
        note="Monotonicity of the price path over one month.")
def close_trend_20(b: Base) -> pd.DataFrame:
    return _close_trend(b, 20)
