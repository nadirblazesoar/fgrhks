"""
Parameterised factor families for the grid search (README Step 2).

A *family* is one economic factor with its free parameters exposed. The
hand-chosen parameters reported in the factor library are the family's
`baseline`; the grid enumerates alternatives around and beyond them.

Guarantees
  * every family recomputes its baseline exactly the same way as the
    corresponding registered factor, so the "before" numbers are consistent with
    data/processed/factors.npz (checked by grid_search.py --check);
  * thresholds are always rolling quantiles of the stock's own past, shifted one
    day, so no parameter setting can leak future information;
  * a family only touches the base series, never the label.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Callable

import numpy as np
import pandas as pd

from factors.base import (Base, _f32, decay_sum, roll_quantile_lagged,
                          rolling_corr, rolling_rank_last, safe_div, streak,
                          switch_count, time_index)


# ---------------------------------------------------------------------------
# Local building blocks (kept identical to the registered factors)
# ---------------------------------------------------------------------------
def _mean(x: pd.DataFrame, w: int) -> pd.DataFrame:
    return _f32(x.rolling(w, min_periods=max(3, w // 2)).mean())


def _std(x: pd.DataFrame, w: int) -> pd.DataFrame:
    return _f32(x.rolling(w, min_periods=max(3, w // 2)).std())


def _state_streak(x: pd.DataFrame, thr_window: int, q: float, above: bool,
                  cap: int | None) -> pd.DataFrame:
    thr = roll_quantile_lagged(x, thr_window, q)
    cond = (x > thr) if above else (x < thr)
    return streak(cond.where(x.notna() & thr.notna()), cap=cap)


def _freq_above(x: pd.DataFrame, thr: float, w: int) -> pd.DataFrame:
    """Share of days in the window with x > thr."""
    hit = (x > thr).astype(np.float32).where(x.notna())
    return _f32(hit.rolling(w, min_periods=max(3, w // 2)).mean())


def _freq_below(x: pd.DataFrame, thr: float, w: int) -> pd.DataFrame:
    """Share of days in the window with x < thr (doji-type conditions)."""
    hit = (x < thr).astype(np.float32).where(x.notna())
    return _f32(hit.rolling(w, min_periods=max(3, w // 2)).mean())


# ---------------------------------------------------------------------------
# Family specification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Family:
    name: str
    category: str
    grid: dict[str, tuple]
    baseline: dict[str, Any]
    func: Callable[..., pd.DataFrame]
    registered: str | None = None      # matching factor in factors.npz

    @property
    def n_combos(self) -> int:
        n = 1
        for v in self.grid.values():
            n *= len(v)
        return n

    def combos(self):
        keys = list(self.grid)
        for values in product(*(self.grid[k] for k in keys)):
            yield dict(zip(keys, values))

    def compute(self, base: Base, params: dict) -> pd.DataFrame:
        return self.func(base, **params)


def _vol(b: Base, window: int) -> pd.DataFrame:
    return _std(b.ret, window)


FAMILIES: list[Family] = [
    # ---------------- A: direction and trend persistence ----------------
    Family("up_streak", "A", {"cap": (3, 5, 8, 10, 15, 20)}, {"cap": 10},
           lambda b, cap: streak(b.ret > 0, cap=cap), "up_streak"),
    Family("down_streak", "A", {"cap": (3, 5, 8, 10, 15, 20)}, {"cap": 10},
           lambda b, cap: streak(b.ret < 0, cap=cap), "down_streak"),
    Family("yang_streak", "A", {"cap": (3, 5, 8, 10, 15, 20)}, {"cap": 10},
           lambda b, cap: streak((b.close > b.open).where(b.valid), cap=cap),
           "yang_streak"),
    Family("yin_streak", "A", {"cap": (3, 5, 8, 10, 15, 20)}, {"cap": 10},
           lambda b, cap: streak((b.close < b.open).where(b.valid), cap=cap),
           "yin_streak"),
    Family("up_ratio", "A", {"window": (3, 5, 10, 20, 60)}, {"window": 5},
           lambda b, window: _mean((b.ret > 0).astype(np.float32).where(b.ret.notna()), window),
           "up_ratio_5"),
    Family("dir_consistency", "A", {"window": (3, 5, 10, 20, 60)}, {"window": 5},
           lambda b, window: safe_div(
               b.ret.rolling(window, min_periods=max(3, window // 2)).sum().abs(),
               b.ret.abs().rolling(window, min_periods=max(3, window // 2)).sum()),
           "dir_consistency_5"),
    Family("sign_switch", "A", {"window": (5, 10, 20, 40)}, {"window": 10},
           lambda b, window: switch_count((b.ret > 0).where(b.ret.notna()), window),
           "sign_switch_10"),
    Family("close_trend", "A", {"window": (5, 10, 20, 40, 60)}, {"window": 10},
           lambda b, window: rolling_corr(np.log(b.close.where(b.valid)),
                                          time_index(b.close), window),
           "close_trend_10"),
    Family("new_high_streak", "A", {"window": (10, 20, 60), "cap": (5, 10, 15)},
           {"window": 20, "cap": 10},
           lambda b, window, cap: streak(
               (b.close >= b.close.rolling(window, min_periods=5).max()).where(b.valid),
               cap=cap), "new_high_streak_20"),

    # ---------------- B: volatility persistence ----------------
    Family("vol", "B", {"window": (5, 10, 20, 60)}, {"window": 20},
           lambda b, window: _vol(b, window), "vol_20"),
    Family("high_vol_streak", "B",
           {"vol_window": (10, 20), "thr_window": (60, 120, 250), "q": (0.6, 0.7, 0.8)},
           {"vol_window": 20, "thr_window": 120, "q": 0.7},
           lambda b, vol_window, thr_window, q: _state_streak(
               _vol(b, vol_window), thr_window, q, True, 15), "high_vol_streak"),
    Family("low_vol_streak", "B",
           {"vol_window": (10, 20), "thr_window": (60, 120, 250), "q": (0.2, 0.3, 0.4)},
           {"vol_window": 20, "thr_window": 120, "q": 0.3},
           lambda b, vol_window, thr_window, q: _state_streak(
               _vol(b, vol_window), thr_window, q, False, 15), "low_vol_streak"),
    Family("high_amp_streak", "B",
           {"thr_window": (60, 120, 250), "q": (0.6, 0.7, 0.8)},
           {"thr_window": 120, "q": 0.7},
           lambda b, thr_window, q: _state_streak(b.amp, thr_window, q, True, 15),
           "high_amp_streak"),
    Family("vol_expand_streak", "B", {"window": (5, 10, 20), "cap": (5, 10, 15)},
           {"window": 20, "cap": 15},
           lambda b, window, cap: streak(
               (_vol(b, window).diff() > 0).where(_vol(b, window).diff().notna()), cap=cap),
           "vol_expand_streak"),
    Family("vol_contract_streak", "B", {"window": (5, 10, 20), "cap": (5, 10, 15)},
           {"window": 20, "cap": 15},
           lambda b, window, cap: streak(
               (_vol(b, window).diff() < 0).where(_vol(b, window).diff().notna()), cap=cap),
           "vol_contract_streak"),
    Family("vol_ratio", "B", {"short": (3, 5, 10), "long": (20, 60)},
           {"short": 5, "long": 20},
           lambda b, short, long: safe_div(_vol(b, short), _vol(b, long)),
           "vol_ratio_5_20"),
    Family("vol_of_vol", "B", {"window": (20, 60)}, {"window": 20},
           lambda b, window: safe_div(_vol(b, 20).rolling(window, min_periods=10).std(),
                                      _vol(b, 20).rolling(window, min_periods=10).mean()),
           "vol_of_vol_20"),
    Family("downside_vol", "B", {"window": (10, 20, 60)}, {"window": 20},
           lambda b, window: _std(b.ret.clip(upper=0.0), window), "downside_vol_20"),
    Family("upside_vol", "B", {"window": (10, 20, 60)}, {"window": 20},
           lambda b, window: _std(b.ret.clip(lower=0.0), window), "upside_vol_20"),
    Family("vol_asymmetry", "B", {"window": (10, 20, 60)}, {"window": 20},
           lambda b, window: safe_div(_std(b.ret.clip(upper=0.0), window),
                                      _std(b.ret.clip(lower=0.0), window)),
           "vol_asymmetry_20"),
    Family("vol_position", "B", {"window": (20, 60, 120)}, {"window": 60},
           lambda b, window: rolling_rank_last(_vol(b, 20), window), "vol_position_60"),

    # ---------------- C: volume persistence ----------------
    Family("rel_vol", "C", {"window": (3, 5, 10, 20, 60)}, {"window": 5},
           lambda b, window: b.rel_vol(window), "rel_vol_5"),
    Family("relvol_expand_streak", "C",
           {"thr_window": (60, 120, 250), "q": (0.6, 0.7, 0.8)},
           {"thr_window": 120, "q": 0.7},
           lambda b, thr_window, q: _state_streak(b.rel_vol(5), thr_window, q, True, 15),
           "relvol_expand_streak"),
    Family("relvol_shrink_streak", "C",
           {"thr_window": (60, 120, 250), "q": (0.2, 0.3, 0.4)},
           {"thr_window": 120, "q": 0.3},
           lambda b, thr_window, q: _state_streak(b.rel_vol(5), thr_window, q, False, 15),
           "relvol_shrink_streak"),
    Family("volume_grow_streak", "C", {"cap": (5, 10, 15)}, {"cap": 15},
           lambda b, cap: streak((b.dlog_vol > 0).where(b.dlog_vol.notna()), cap=cap),
           "volume_grow_streak"),
    Family("volume_fall_streak", "C", {"cap": (5, 10, 15)}, {"cap": 15},
           lambda b, cap: streak((b.dlog_vol < 0).where(b.dlog_vol.notna()), cap=cap),
           "volume_fall_streak"),
    Family("abnormal_vol_freq", "C",
           {"window": (5, 10, 20), "threshold": (1.2, 1.5, 2.0)},
           {"window": 10, "threshold": 1.5},
           lambda b, window, threshold: _freq_above(b.rel_vol(5), threshold, window),
           "abnormal_vol_freq_10"),
    Family("volume_cv", "C", {"window": (10, 20, 60)}, {"window": 20},
           lambda b, window: safe_div(b.volume.rolling(window, min_periods=10).std(),
                                      b.volume.rolling(window, min_periods=10).mean()),
           "volume_cv_20"),
    Family("log_vol_trend", "C", {"window": (10, 20, 60)}, {"window": 20},
           lambda b, window: rolling_corr(np.log1p(b.volume),
                                          time_index(b.volume), window),
           "log_vol_trend_20"),
    Family("log_vol_z", "C", {"window": (10, 20, 60)}, {"window": 20},
           lambda b, window: safe_div(
               np.log1p(b.volume) - np.log1p(b.volume).rolling(window, min_periods=10).mean(),
               np.log1p(b.volume).rolling(window, min_periods=10).std()),
           "log_vol_z_20"),
    Family("pv_corr", "C", {"window": (10, 20, 60)}, {"window": 20},
           lambda b, window: rolling_corr(b.ret, b.dlog_vol, window), "pv_corr_20"),
    Family("rel_vol_mean", "C", {"window": (5, 10, 20, 60)}, {"window": 20},
           lambda b, window: _mean(b.rel_vol(5), window), "rel_vol_mean_20"),

    # ---------------- D: candlestick structure ----------------
    Family("body_mean", "D", {"window": (3, 5, 10, 20)}, {"window": 5},
           lambda b, window: _mean(b.body, window), "body_mean_5"),
    Family("body_std", "D", {"window": (5, 10, 20, 60)}, {"window": 10},
           lambda b, window: _std(b.body, window), "body_std_10"),
    Family("upper_mean", "D", {"window": (3, 5, 10, 20)}, {"window": 5},
           lambda b, window: _mean(b.upper, window), "upper_mean_5"),
    Family("lower_mean", "D", {"window": (3, 5, 10, 20)}, {"window": 5},
           lambda b, window: _mean(b.lower, window), "lower_mean_5"),
    Family("shadow_asym", "D", {"window": (3, 5, 10, 20)}, {"window": 5},
           lambda b, window: safe_div(
               b.upper.rolling(window, min_periods=3).mean()
               - b.lower.rolling(window, min_periods=3).mean(),
               b.upper.rolling(window, min_periods=3).mean()
               + b.lower.rolling(window, min_periods=3).mean()),
           "shadow_asym_5"),
    Family("close_pos_mean", "D", {"window": (3, 5, 10, 20)}, {"window": 5},
           lambda b, window: _mean(b.close_pos, window), "close_pos_mean_5"),
    Family("close_pos_trend", "D", {"window": (5, 10, 20, 40)}, {"window": 10},
           lambda b, window: rolling_corr(b.close_pos, time_index(b.close_pos), window),
           "close_pos_trend_10"),
    Family("long_upper_streak", "D",
           {"thr_window": (60, 120, 250), "q": (0.6, 0.7, 0.8)},
           {"thr_window": 120, "q": 0.7},
           lambda b, thr_window, q: _state_streak(b.upper, thr_window, q, True, 10),
           "long_upper_streak"),
    Family("long_lower_streak", "D",
           {"thr_window": (60, 120, 250), "q": (0.6, 0.7, 0.8)},
           {"thr_window": 120, "q": 0.7},
           lambda b, thr_window, q: _state_streak(b.lower, thr_window, q, True, 10),
           "long_lower_streak"),
    Family("big_body_streak", "D",
           {"thr_window": (60, 120, 250), "q": (0.6, 0.7, 0.8)},
           {"thr_window": 120, "q": 0.7},
           lambda b, thr_window, q: _state_streak(b.body, thr_window, q, True, 10),
           "big_body_streak"),
    Family("small_body_streak", "D",
           {"thr_window": (60, 120, 250), "q": (0.2, 0.3, 0.4)},
           {"thr_window": 120, "q": 0.3},
           lambda b, thr_window, q: _state_streak(b.body, thr_window, q, False, 10),
           "small_body_streak"),
    Family("upper_freq", "D", {"window": (5, 10, 20), "threshold": (0.2, 0.3, 0.4)},
           {"window": 10, "threshold": 0.3},
           lambda b, window, threshold: _freq_above(b.upper, threshold, window),
           "upper_freq_10"),
    Family("lower_freq", "D", {"window": (5, 10, 20), "threshold": (0.2, 0.3, 0.4)},
           {"window": 10, "threshold": 0.3},
           lambda b, window, threshold: _freq_above(b.lower, threshold, window),
           "lower_freq_10"),
    Family("doji_freq", "D", {"window": (5, 10, 20), "threshold": (0.05, 0.1, 0.2)},
           {"window": 10, "threshold": 0.1},
           lambda b, window, threshold: _freq_below(b.body, threshold, window),
           "doji_freq_10"),
    Family("gap_mean", "D", {"window": (3, 5, 10, 20)}, {"window": 5},
           lambda b, window: _mean(b.gap, window), "gap_mean_5"),
    Family("intraday_mean", "D", {"window": (3, 5, 10, 20)}, {"window": 5},
           lambda b, window: _mean(b.intraday, window), "intraday_mean_5"),

    # ---------------- E: time-decay factors ----------------
    Family("decay_ret", "E", {"window": (10, 20, 60),
                              "decay": (0.7, 0.8, 0.9, 0.95, 0.99)},
           {"window": 20, "decay": 0.9},
           lambda b, window, decay: decay_sum(b.ret, window, decay),
           "decay_ret_20_d90"),
    Family("decay_absret", "E", {"window": (10, 20, 60), "decay": (0.8, 0.9, 0.95)},
           {"window": 20, "decay": 0.9},
           lambda b, window, decay: decay_sum(b.ret.abs(), window, decay),
           "decay_absret_20_d90"),
    Family("decay_amp", "E", {"window": (10, 20, 60), "decay": (0.8, 0.9, 0.95)},
           {"window": 20, "decay": 0.9},
           lambda b, window, decay: decay_sum(b.amp, window, decay),
           "decay_amp_20_d90"),
    Family("decay_body", "E", {"window": (5, 10, 20), "decay": (0.7, 0.8, 0.9)},
           {"window": 10, "decay": 0.8},
           lambda b, window, decay: decay_sum(b.body, window, decay),
           "decay_body_10_d80"),
    Family("decay_close_pos", "E", {"window": (5, 10, 20), "decay": (0.7, 0.8, 0.9)},
           {"window": 10, "decay": 0.8},
           lambda b, window, decay: decay_sum(b.close_pos, window, decay),
           "decay_close_pos_10_d80"),
    Family("decay_dlogvol", "E", {"window": (10, 20, 60), "decay": (0.8, 0.9, 0.95)},
           {"window": 20, "decay": 0.9},
           lambda b, window, decay: decay_sum(b.dlog_vol, window, decay),
           "decay_dlogvol_20_d90"),
    Family("decay_gap", "E", {"window": (10, 20, 60), "decay": (0.8, 0.9, 0.95)},
           {"window": 20, "decay": 0.9},
           lambda b, window, decay: decay_sum(b.gap, window, decay),
           "decay_gap_20_d90"),
    Family("ewma_ret", "E", {"span": (3, 5, 10, 20, 60)}, {"span": 3},
           lambda b, span: _f32(b.ret.ewm(span=span, min_periods=span).mean()),
           "ewma_ret_fast"),
    Family("ewma_absret", "E", {"span": (5, 10, 20, 60)}, {"span": 10},
           lambda b, span: _f32(b.ret.abs().ewm(span=span, min_periods=span).mean()),
           "ewma_absret"),
]


def by_name(name: str) -> Family:
    for f in FAMILIES:
        if f.name == name:
            return f
    raise KeyError(name)


def total_combos(families: list[Family] | None = None) -> int:
    return sum(f.n_combos for f in (families or FAMILIES))

