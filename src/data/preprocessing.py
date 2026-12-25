"""
Preprocessing and time-series splitting -> model-ready samples.

Produces a single file, data/processed/model_data.pkl, holding:
  features  dict[str, DataFrame]  float32, date x stock   (raw base series)
  labels    dict[str, DataFrame]  float32, date x stock   (forward 5-day returns)
  masks     dict[str, DataFrame]  bool,    date x stock
  split     dict[str, DataFrame]  bool,    date x stock   (train / valid / test)
  meta      dict                                          (config and counts)

Design notes
  * No cross-sectional transformation is stored: standardisation, winsorisation
    and ranking depend on the model and are applied per date with cs_zscore().
  * Every mask is a date x stock boolean frame, so "usable samples" are simply
    masks["sample_ok"] & split[name] -- no long table needs to be materialised.
  * Labels use two conventions (README 2.3): close-to-close and open-to-close.
    The first is a prediction label, the second is the executable one.
  * A purge gap of LABEL_HORIZON trading days is removed at the end of the train
    and validation periods, because a label starting at t spans t .. t+5 and
    would otherwise overlap the next period.

Usage
  python experiments/run_preprocess.py  # build and save
  from data.loader import PanelData
  d = load_model_data()
"""
from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]   # src/data/preprocessing.py -> project root
PROC = ROOT / "data" / "processed"
PANEL = PROC / "panel_wide.pkl"
OUT = PROC / "model_data.pkl"

LABEL_HORIZON = 5                  # forward trading days
LIMIT_TOL = 0.95                   # fraction of the price limit treated as a hit
FRESH_DAYS = 5                     # IPO window excluded from features/labels
REL_VOL_WINDOWS = (5, 20)          # windows for the relative-volume feature

# Walk-forward split; the test period is never used for selection.
SPLIT_DEF = {
    "train": ("2016-01-01", "2020-12-31"),
    "valid": ("2021-01-01", "2022-12-31"),
    "test":  ("2023-01-01", "2025-12-31"),
}
PURGE_ON = ("train", "valid")      # periods whose tail is purged

LIMIT_RATIO = {"MAIN": 0.10, "GEM": 0.20, "STAR": 0.20, "BSE": 0.30}
EPS = 1e-12


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def board_of(sid: str) -> str:
    s = str(sid).lower()
    if s.startswith("sh688"):
        return "STAR"
    if s.startswith("sz30"):
        return "GEM"
    if s.startswith("bj"):
        return "BSE"
    return "MAIN"


def _drop_degenerate(panel: dict, min_ratio: float = 0.02) -> tuple[dict, list]:
    """Back-adjusted series that collapse towards zero are unusable (see EDA)."""
    close = panel["close"]
    with np.errstate(all="ignore"):
        ratio = close.min() / close.median()
    bad = (close <= 0).any() | (ratio < min_ratio)
    dropped = list(close.columns[bad])
    if dropped:
        panel = {k: v.drop(columns=dropped) for k, v in panel.items()}
    return panel, dropped


# ----------------------------------------------------------------------------
# Blocks
# ----------------------------------------------------------------------------
def build_features(panel: dict, valid: pd.DataFrame) -> dict:
    """
    Raw base series (README 4.1 and derived intraday series). All are
    dimensionless and computed stock-by-stock, never across stocks.
    """
    o, h, l, c = panel["open"], panel["high"], panel["low"], panel["close"]
    v = panel["volume"]
    cp = c.shift(1)                                  # previous close
    rng = (h - l).replace(0, np.nan)                 # intraday range
    lvl = cp.where(cp > 0)                           # lagged price, positive only

    f = {}
    f["ret"] = c / cp - 1.0                          # close-to-close return
    f["gap"] = o / cp - 1.0                          # overnight gap
    f["intraday"] = c / o - 1.0                      # open-to-close return
    f["amp"] = (h - l) / lvl                         # amplitude, scaled by prev close
    f["body"] = (c - o).abs() / rng                  # real-body share
    f["upper"] = (h - np.fmax(o, c)) / rng           # upper shadow share
    f["lower"] = (np.fmin(o, c) - l) / rng           # lower shadow share
    f["close_pos"] = (c - l) / rng                   # close position in the range
    for w in REL_VOL_WINDOWS:
        base = v.rolling(w, min_periods=max(2, w // 2)).mean()
        f[f"rel_vol_{w}"] = v / base.replace(0, np.nan)
    f["dlog_vol"] = np.log1p(v) - np.log1p(v.shift(1))

    # keep only observations with a valid price, as float32
    out = {}
    for k, df in f.items():
        arr = df.replace([np.inf, -np.inf], np.nan).where(valid).astype(np.float32)
        out[k] = arr
    return out


def build_labels(panel: dict, valid: pd.DataFrame) -> dict:
    """
    y_cc : close_{t+h} / close_t - 1        (prediction label)
    y_oc : close_{t+h} / open_{t+1} - 1     (executable label)
    Both require every price along the path to be valid.
    """
    c, o = panel["close"], panel["open"]
    h = LABEL_HORIZON
    fut_valid = valid.copy()
    for k in range(1, h + 1):
        fut_valid &= valid.shift(-k).fillna(False).astype(bool)

    y_cc = (c.shift(-h) / c - 1.0)
    y_oc = (c.shift(-h) / o.shift(-1) - 1.0)
    out = {}
    for k, y in (("y_cc", y_cc), ("y_oc", y_oc)):
        out[k] = y.replace([np.inf, -np.inf], np.nan).where(fut_valid & valid).astype(np.float32)
    return out


def build_masks(panel: dict, valid: pd.DataFrame) -> dict:
    c, v = panel["close"], panel["volume"]
    h = LABEL_HORIZON
    rank = c.notna().cumsum()
    fresh = rank <= FRESH_DAYS
    ret = (c / c.shift(1) - 1.0).where(valid & valid.shift(1).fillna(False))

    lim = pd.Series({s: LIMIT_RATIO[board_of(s)] for s in c.columns})
    hit_up = (ret >= lim.values[None, :] * LIMIT_TOL) & (~fresh)
    hit_down = (ret <= -lim.values[None, :] * LIMIT_TOL) & (~fresh)
    limit_hit = (hit_up | hit_down).fillna(False) & valid

    fut_ok = valid.copy()
    for k in range(1, h + 1):
        fut_ok &= valid.shift(-k).fillna(False).astype(bool)

    masks = {
        "tradable": valid & c.notna(),          # price exists and is positive
        "limit_hit": limit_hit,                 # cannot be traded at the close
        "not_fresh": ~fresh,                    # outside the IPO window
        "label_ok": fut_ok & valid,             # full forward window is valid
        "has_volume": (v > 0).fillna(False),
    }
    masks["sample_ok"] = (masks["tradable"] & masks["not_fresh"]
                          & masks["label_ok"] & masks["has_volume"])
    return {k: v_.astype(bool) for k, v_ in masks.items()}


def assign_split(dates: pd.DatetimeIndex, masks: dict) -> dict:
    """
    Boolean date x stock frames per period. The tail of train/valid is purged so
    that no label straddles a period boundary.
    """
    idx_all = dates
    out = {}
    for name, (start, end) in SPLIT_DEF.items():
        m = (idx_all >= pd.Timestamp(start)) & (idx_all <= pd.Timestamp(end))
        if name in PURGE_ON:
            period_dates = idx_all[m]
            if len(period_dates) > LABEL_HORIZON:
                cut = period_dates[-LABEL_HORIZON - 1]
                m = m & (idx_all <= cut)
        frame = pd.DataFrame(np.repeat(m[:, None], masks["sample_ok"].shape[1], axis=1),
                             index=idx_all, columns=masks["sample_ok"].columns)
        out[name] = frame
    return out


# ----------------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------------
def build(verbose: bool = True) -> dict:
    with open(PANEL, "rb") as f:
        panel = pickle.load(f)
    panel, dropped = _drop_degenerate(panel)

    close = panel["close"]
    valid = ((panel["open"] > 0) & (panel["high"] > 0)
             & (panel["low"] > 0) & (close > 0))

    features = build_features(panel, valid)
    labels = build_labels(panel, valid)
    masks = build_masks(panel, valid)
    split = assign_split(close.index, masks)

    meta = {
        "n_stocks": int(close.shape[1]),
        "n_dates": int(close.shape[0]),
        "start": str(close.index.min().date()),
        "end": str(close.index.max().date()),
        "dropped_stocks": dropped,
        "label_horizon": LABEL_HORIZON,
        "feature_names": list(features),
        "label_names": list(labels),
        "mask_names": list(masks),
        "split_def": SPLIT_DEF,
        "purge_days": LABEL_HORIZON,
        "limit_ratio": LIMIT_RATIO,
        "limit_tol": LIMIT_TOL,
        "config": {"fresh_days": FRESH_DAYS, "rel_vol_windows": REL_VOL_WINDOWS},
        "counts": {},
    }

    for name in SPLIT_DEF:
        ok = (masks["sample_ok"] & split[name]).values
        execu = (masks["sample_ok"] & split[name] & ~masks["limit_hit"]).values
        per_date = ok.sum(1)
        per_date = per_date[per_date > 0]
        rows = split[name].values.any(1)
        meta["counts"][name] = {
            "first_date": str(split[name].index[rows][0].date()),
            "last_date": str(split[name].index[rows][-1].date()),
            "dates": int(len(per_date)),
            "samples": int(ok.sum()),
            "samples_executable": int(execu.sum()),
            "stocks_median_per_date": int(np.median(per_date)) if len(per_date) else 0,
        }

    data = {"features": features, "labels": labels, "masks": masks,
            "split": split, "meta": meta}
    with open(OUT, "wb") as f:
        pickle.dump(data, f)

    if verbose:
        mb = OUT.stat().st_size / 1024 ** 2
        print(f"saved {OUT.relative_to(ROOT)}  ({mb:.1f} MB)")
        print(f"panel: {close.shape[1]} stocks x {close.shape[0]} dates "
              f"({meta['start']} .. {meta['end']}), dropped {dropped}")
        print(f"features ({len(features)}): {', '.join(features)}")
        print(f"labels   ({len(labels)}): {', '.join(labels)}")
        print(f"masks    ({len(masks)}): {', '.join(masks)}")
        print("\nperiod   from        to          dates   samples  executable  stocks/date")
        for name in SPLIT_DEF:
            c = meta["counts"][name]
            print(f"{name:<7}  {c['first_date']}  {c['last_date']}  "
                  f"{c['dates']:>5}  {c['samples']:>8,}  "
                  f"{c['samples_executable']:>10,}  {c['stocks_median_per_date']:>11}")
        # a quick sanity check on label scale, printed only
        m = (masks["sample_ok"] & split["train"]).values
        y = labels["y_cc"].values[m]
        y = y[np.isfinite(y)]
        print(f"\ntrain y_cc: mean {np.mean(y)*1e4:.1f} bp, std {np.std(y)*1e4:.0f} bp, "
              f"skew {pd.Series(y).skew():.2f}, kurt {pd.Series(y).kurt():.1f}")
    return data


# ----------------------------------------------------------------------------
# Access helpers
# ----------------------------------------------------------------------------
def load_model_data() -> dict:
    if not OUT.exists():
        raise FileNotFoundError(f"{OUT} not found; run experiments/run_preprocess.py first")
    with open(OUT, "rb") as f:
        return pickle.load(f)


def cs_zscore(df: pd.DataFrame, mask: pd.DataFrame,
              lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    """
    Per-date cross-sectional winsorisation followed by standardisation.

    Uses only same-day information, so it is safe to apply inside any period.
    """
    x = df.where(mask)
    lo = x.quantile(lower, axis=1)
    hi = x.quantile(upper, axis=1)
    x = x.clip(lower=lo, upper=hi, axis=0)
    mu = x.mean(axis=1)
    sd = x.std(axis=1).replace(0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0).astype(np.float32)


def get_period(data: dict, period: str, features=None, labels=None,
               executable_only: bool = False):
    """
    Return (X, y, mask) for one period.

    X : dict[str, ndarray]  float32, shape (n_dates, n_stocks)
    y : dict[str, ndarray]  float32, shape (n_dates, n_stocks)
    mask : ndarray[bool]    shape (n_dates, n_stocks)

    Standardisation is deliberately left to the caller, e.g.
    X = {k: cs_zscore(pd.DataFrame(v), mask_df) for k, v in X.items()}.
    """
    features = features or list(data["features"])
    labels = labels or ["y_cc"]
    mask = data["masks"]["sample_ok"] & data["split"][period]
    if executable_only:
        mask = mask & ~data["masks"]["limit_hit"]
    X = {k: data["features"][k].values for k in features}
    y = {k: data["labels"][k].values for k in labels}
    return X, y, mask.values


def to_long(data: dict, period: str, features=None, labels=None,
            executable_only: bool = False) -> pd.DataFrame:
    """
    Materialise one period as a long table (date, stock_id, features..., labels...).

    Convenient for sklearn-style models; the stored file stays wide because a
    full long table of all periods would be roughly 20x larger. NaNs are kept.

    Example
        df = to_long(load_model_data(), "train", ["ret", "amp"], ["y_cc"])
    """
    features = features or list(data["features"])
    labels = labels or ["y_cc"]
    mask = (data["masks"]["sample_ok"] & data["split"][period])
    if executable_only:
        mask = mask & ~data["masks"]["limit_hit"]

    # index the mask directly: pandas >= 2.1 stack() keeps NaN, so .stack() would
    # return the full date x stock grid instead of the sampled rows.
    ii, jj = np.where(mask.values)
    out = pd.DataFrame({
        "date": mask.index.values[ii],
        "stock_id": mask.columns.values[jj],
    })
    for k in features:
        out[k] = data["features"][k].values[ii, jj]
    for k in labels:
        out[k] = data["labels"][k].values[ii, jj]
    return out

if __name__ == "__main__":
    build()




