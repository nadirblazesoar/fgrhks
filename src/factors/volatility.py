# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
from __future__ import annotations

import numpy as np
import pandas as pd

from . import factor
from .base import (Base, _f32, roll_mean_lagged, roll_quantile_lagged,
                   rolling_rank_last, safe_div, streak, switch_count)

VOL_W, THR_W = 20, 120          # volatility window, threshold estimation window
STREAK_CAP = 15


def _vol(b: Base, window: int) -> pd.DataFrame:
    return _f32(b.ret.rolling(window, min_periods=max(3, window // 2)).std())


# ---------------------------------------------------------------------------
# Volatility level
# ---------------------------------------------------------------------------
@factor("B", formula="std(r_{t-j}, j<5)", inputs="ret", params={"window": 5},
        direction="?", note="One-week realised volatility. Level factors are "
        "typically weak on their own but useful as conditioning variables.")
def vol_5(b: Base) -> pd.DataFrame:
    return _vol(b, 5)


@factor("B", formula="std(r_{t-j}, j<10)", inputs="ret", params={"window": 10},
        direction="?", note="Two-week realised volatility.")
def vol_10(b: Base) -> pd.DataFrame:
    return _vol(b, 10)


@factor("B", formula="std(r_{t-j}, j<20)", inputs="ret", params={"window": 20},
        direction="?", note="One-month realised volatility.")
def vol_20(b: Base) -> pd.DataFrame:
    return _vol(b, 20)


@factor("B", formula="std(min(r_t, 0)) over 20 days", inputs="ret",
        params={"window": 20}, direction="-",
        note="Downside semi-deviation. Under loss aversion, downside risk "
             "commands a premium, so high downside vol predicts lower returns.")
def downside_vol_20(b: Base) -> pd.DataFrame:
    neg = b.ret.clip(upper=0.0)
    return _f32(neg.rolling(20, min_periods=10).std())


@factor("B", formula="std(max(r_t, 0)) over 20 days", inputs="ret",
        params={"window": 20}, direction="?", note="Upside semi-deviation.")
def upside_vol_20(b: Base) -> pd.DataFrame:
    pos = b.ret.clip(lower=0.0)
    return _f32(pos.rolling(20, min_periods=10).std())


@factor("B", formula="downside_vol / upside_vol over 20 days", inputs="ret",
        params={"window": 20}, direction="-",
        note="Volatility asymmetry. Above one means losses are more volatile "
             "than gains, a negative-skew signal.")
def vol_asymmetry_20(b: Base) -> pd.DataFrame:
    dn = b.ret.clip(upper=0.0).rolling(20, min_periods=10).std()
    up = b.ret.clip(lower=0.0).rolling(20, min_periods=10).std()
    return safe_div(dn, up)


@factor("B", formula="std(r, 5 weeks) / std(r, 20 days)", inputs="ret",
        params={"short": 5, "long": 20}, direction="?",
        note="Volatility term structure. Above one means short-run risk is "
             "rising relative to the recent norm.")
def vol_ratio_5_20(b: Base) -> pd.DataFrame:
    return safe_div(_vol(b, 5), _vol(b, 20))


@factor("B", formula="std(vol_20 over 20 days) / mean(vol_20 over 20 days)",
        inputs="ret", params={"window": 20}, direction="?",
        note="Volatility of volatility: how unstable the risk level itself is.")
def vol_of_vol_20(b: Base) -> pd.DataFrame:
    v = _vol(b, 20)
    sd = v.rolling(20, min_periods=10).std()
    mu = v.rolling(20, min_periods=10).mean()
    return safe_div(sd, mu)


# ---------------------------------------------------------------------------
# Volatility state persistence
# ---------------------------------------------------------------------------
def _high_vol_state(b: Base) -> pd.DataFrame:
    """True when vol_20 sits above its own lagged 70% quantile."""
    v = _vol(b, VOL_W)
    thr = roll_quantile_lagged(v, THR_W, 0.70)
    return (v > thr).where(v.notna() & thr.notna())


def _low_vol_state(b: Base) -> pd.DataFrame:
    v = _vol(b, VOL_W)
    thr = roll_quantile_lagged(v, THR_W, 0.30)
    return (v < thr).where(v.notna() & thr.notna())


@factor("B", formula="run length of vol_20 > lagged 70% quantile (120 days)",
        inputs="ret", params={"vol_window": VOL_W, "threshold_window": THR_W,
                              "quantile": 0.70, "cap": STREAK_CAP},
        direction="?",
        note="Days spent in a high-volatility regime. The threshold is lagged, "
             "so no future observation enters the state definition.")
def high_vol_streak(b: Base) -> pd.DataFrame:
    return streak(_high_vol_state(b), cap=STREAK_CAP)


@factor("B", formula="run length of vol_20 < lagged 30% quantile (120 days)",
        inputs="ret", params={"vol_window": VOL_W, "threshold_window": THR_W,
                              "quantile": 0.30, "cap": STREAK_CAP},
        direction="?", note="Days spent in a low-volatility regime.")
def low_vol_streak(b: Base) -> pd.DataFrame:
    return streak(_low_vol_state(b), cap=STREAK_CAP)


@factor("B", formula="run length of amp_t > lagged 70% quantile (120 days)",
        inputs="amp", params={"threshold_window": THR_W, "quantile": 0.70,
                              "cap": STREAK_CAP}, direction="-",
        note="Persistently wide intraday ranges. Amplitude is a within-day risk "
             "measure that does not use the close, so it adds information "
             "beyond close-to-close volatility.")
def high_amp_streak(b: Base) -> pd.DataFrame:
    thr = roll_quantile_lagged(b.amp, THR_W, 0.70)
    return streak((b.amp > thr).where(b.amp.notna() & thr.notna()), cap=STREAK_CAP)


@factor("B", formula="run length of d vol_20 / dt > 0", inputs="ret",
        params={"window": VOL_W, "cap": STREAK_CAP}, direction="?",
        note="Consecutive days of rising volatility (risk expansion).")
def vol_expand_streak(b: Base) -> pd.DataFrame:
    d = _vol(b, VOL_W).diff()
    return streak((d > 0).where(d.notna()), cap=STREAK_CAP)


@factor("B", formula="run length of d vol_20 / dt < 0", inputs="ret",
        params={"window": VOL_W, "cap": STREAK_CAP}, direction="?",
        note="Consecutive days of falling volatility (risk compression).")
def vol_contract_streak(b: Base) -> pd.DataFrame:
    d = _vol(b, VOL_W).diff()
    return streak((d < 0).where(d.notna()), cap=STREAK_CAP)


@factor("B", formula="number of high/low volatility switches in 20 days",
        inputs="ret", params={"window": 20}, direction="?",
        note="Regime churn. Frequent switching means the risk state is "
             "unstable, which is itself a signal.")
def vol_state_switch_20(b: Base) -> pd.DataFrame:
    return switch_count(_high_vol_state(b), 20)


@factor("B", formula="rolling percentile of vol_20 within its own 60-day window",
        inputs="ret", params={"window": 60}, direction="?",
        note="Where today's volatility sits in the stock's recent range, in "
             "[0, 1]. Scale-free version of the volatility level.")
def vol_position_60(b: Base) -> pd.DataFrame:
    return rolling_rank_last(_vol(b, VOL_W), 60)


@factor("B", formula="vol_20 / mean(vol_20 over the previous 120 days)",
        inputs="ret", params={"window": VOL_W, "baseline": THR_W}, direction="?",
        note="Volatility relative to its own long-run level. The baseline mean "
             "is lagged by one day.")
def vol_rel_120(b: Base) -> pd.DataFrame:
    v = _vol(b, VOL_W)
    base = roll_mean_lagged(v, THR_W)
    return safe_div(v, base)
