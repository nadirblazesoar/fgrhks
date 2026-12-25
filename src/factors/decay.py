# free signals: https://194-242-56-10.sslip.io/m/gh
"""
Category E — multi-scale time-decay factors (README 4.2.E).

    F_t(window, decay) = sum_{j=0}^{window-1} w_j x_{t-j},
                         w_j = decay^j / sum_k decay^k

Weights are normalised, so factors built with different (window, decay) live on
the same scale and are directly comparable. A small decay (0.7) makes the factor
essentially a 3-4 day average, a large decay (0.9-1.0) approaches a plain mean:
the pair (window, decay) is therefore the parameter the deep-learning step is
supposed to optimise in Step 2 of the pipeline, and this module provides both the
human-chosen values and the structure to learn them.

Half-lives: decay 0.7 -> ~1.9 days, 0.8 -> ~3.1, 0.9 -> ~6.6, 0.95 -> ~13.5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import factor
from .base import Base, _f32, decay_sum

W_SHORT, W_LONG = 20, 60


# ---------------------------------------------------------------------------
# Return decay
# ---------------------------------------------------------------------------
@factor("E", formula="sum w_j r_{t-j}, w_j ~ 0.9^j, j < 20", inputs="ret",
        params={"window": W_SHORT, "decay": 0.9}, direction="-",
        note="Fast-decaying momentum: weight halves about every 6.6 days, so "
             "roughly a two-week view with a soft cut.")
def decay_ret_20_d90(b: Base) -> pd.DataFrame:
    return decay_sum(b.ret, W_SHORT, 0.9)


@factor("E", formula="sum w_j r_{t-j}, w_j ~ 0.7^j, j < 20", inputs="ret",
        params={"window": W_SHORT, "decay": 0.7}, direction="-",
        note="Very fast decay (half-life ~1.9 days): dominated by the last two "
             "sessions, a smoothed reversal signal.")
def decay_ret_20_d70(b: Base) -> pd.DataFrame:
    return decay_sum(b.ret, W_SHORT, 0.7)


@factor("E", formula="sum w_j r_{t-j}, w_j ~ 0.9^j, j < 60", inputs="ret",
        params={"window": W_LONG, "decay": 0.9}, direction="-",
        note="Same decay as decay_ret_20_d90 but a three-month window, so the "
             "tail beyond 20 days still contributes. Comparing the two is a "
             "cheap test of whether the long tail matters.")
def decay_ret_60_d90(b: Base) -> pd.DataFrame:
    return decay_sum(b.ret, W_LONG, 0.9)


@factor("E", formula="sum w_j r_{t-j}, w_j ~ 0.99^j, j < 20", inputs="ret",
        params={"window": W_SHORT, "decay": 0.99}, direction="-",
        note="Almost unweighted 20-day mean: the decay parameter is nearly "
             "switched off, a useful boundary case for the optimisation step.")
def decay_ret_20_d99(b: Base) -> pd.DataFrame:
    return decay_sum(b.ret, W_SHORT, 0.99)


# ---------------------------------------------------------------------------
# Magnitude decay
# ---------------------------------------------------------------------------
@factor("E", formula="sum w_j |r_{t-j}|, w_j ~ 0.9^j, j < 20", inputs="ret",
        params={"window": W_SHORT, "decay": 0.9}, direction="?",
        note="Decayed absolute return: a volatility measure that responds to "
             "recent shocks more than vol_20 does.")
def decay_absret_20_d90(b: Base) -> pd.DataFrame:
    return decay_sum(b.ret.abs(), W_SHORT, 0.9)


@factor("E", formula="sum w_j amp_{t-j}, w_j ~ 0.9^j, j < 20", inputs="amp",
        params={"window": W_SHORT, "decay": 0.9}, direction="-",
        note="Decayed amplitude. Distinct from decayed absolute return because "
             "amplitude uses the intraday range, not the close-to-close move.")
def decay_amp_20_d90(b: Base) -> pd.DataFrame:
    return decay_sum(b.amp, W_SHORT, 0.9)


@factor("E", formula="sum w_j body_{t-j}, w_j ~ 0.8^j, j < 10",
        inputs="open, close, high, low", params={"window": 10, "decay": 0.8},
        direction="?", note="Decayed real-body share: recent candle decisiveness.")
def decay_body_10_d80(b: Base) -> pd.DataFrame:
    return decay_sum(b.body, 10, 0.8)


@factor("E", formula="sum w_j close_pos_{t-j}, w_j ~ 0.8^j, j < 10",
        inputs="high, low, close", params={"window": 10, "decay": 0.8},
        direction="+", note="Decayed close position: recent intraday strength.")
def decay_close_pos_10_d80(b: Base) -> pd.DataFrame:
    return decay_sum(b.close_pos, 10, 0.8)


@factor("E", formula="sum w_j dlogV_{t-j}, w_j ~ 0.9^j, j < 20",
        inputs="volume", params={"window": W_SHORT, "decay": 0.9},
        direction="-", note="Decayed volume change.")
def decay_dlogvol_20_d90(b: Base) -> pd.DataFrame:
    return decay_sum(b.dlog_vol, W_SHORT, 0.9)


@factor("E", formula="sum w_j gap_{t-j}, w_j ~ 0.9^j, j < 20",
        inputs="open, close", params={"window": W_SHORT, "decay": 0.9},
        direction="-", note="Decayed overnight gap: information that arrives "
        "between sessions rather than inside them.")
def decay_gap_20_d90(b: Base) -> pd.DataFrame:
    return decay_sum(b.gap, W_SHORT, 0.9)


# ---------------------------------------------------------------------------
# EWMA pairs (span parameterisation of the same idea)
# ---------------------------------------------------------------------------
@factor("E", formula="EWMA(r, span=3)", inputs="ret", params={"span": 3},
        direction="-",
        note="Exponentially weighted return with a very short span "
             "(half-life ~1 day). Provided as an alternative parameterisation of "
             "the decay family, so the optimiser can be tested on both.")
def ewma_ret_fast(b: Base) -> pd.DataFrame:
    return _f32(b.ret.ewm(span=3, min_periods=3).mean())


@factor("E", formula="EWMA(r, span=10)", inputs="ret", params={"span": 10},
        direction="-", note="EWMA return, half-life ~3.5 days.")
def ewma_ret_slow(b: Base) -> pd.DataFrame:
    return _f32(b.ret.ewm(span=10, min_periods=10).mean())


@factor("E", formula="EWMA(r, 3) - EWMA(r, 10)", inputs="ret",
        params={"fast": 3, "slow": 10}, direction="-",
        note="Fast-minus-slow EWMA: a scale-free momentum acceleration. "
             "Positive when the short-term average is above the longer one.")
def ewma_diff(b: Base) -> pd.DataFrame:
    fast = b.ret.ewm(span=3, min_periods=3).mean()
    slow = b.ret.ewm(span=10, min_periods=10).mean()
    return _f32(fast - slow)


@factor("E", formula="EWMA(|r|, span=10)", inputs="ret", params={"span": 10},
        direction="-",
        note="EWMA absolute return: a smoothly updating volatility level, "
             "cheaper to differentiate than rolling std.")
def ewma_absret(b: Base) -> pd.DataFrame:
    return _f32(b.ret.abs().ewm(span=10, min_periods=10).mean())
