# free signals: https://194-242-56-10.sslip.io/m/gh
"""
Build the hand-crafted factor library.

Reads   data/processed/panel_wide.pkl
Writes  data/processed/factors.npz       float32 array (F, T, N) + names/dates/stocks
        data/processed/factors_meta.csv  one row per factor: formula, inputs, params, note
        results/factors/factors_meta.csv copy for reporting

The library follows the five categories of README 4.2:
    A  price direction and trend persistence
    B  volatility state persistence
    C  volume persistence
    D  candlestick structure persistence
    E  multi-scale time-decay factors

Usage (prefer the experiment entry point)
    python experiments/run_build_factors.py
    python -m factors.build --ic          # from src/ on the PYTHONPATH
"""
from __future__ import annotations

import argparse
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import FACTORS, load_modules, metadata
from .base import Base, load_panel

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "factors"

OUT_NPZ = PROC / "factors.npz"
# uncompressed mirror: lets the selection layer memory-map the array instead of
# loading 573 MB into RAM, which is what allows a 78-factor library to be screened
OUT_NPY = PROC / "factors.npy"
OUT_META = PROC / "factors_meta.csv"
META_COPY = RESULTS / "factors_meta.csv"
MODEL_DATA = PROC / "model_data.pkl"


def rank_ic(factor: np.ndarray, label: np.ndarray, mask: np.ndarray) -> float:
    """Mean cross-sectional Spearman IC over the dates where the mask has data."""
    from scipy.stats import rankdata
    ics = []
    for t in range(factor.shape[0]):
        m = mask[t] & np.isfinite(factor[t]) & np.isfinite(label[t])
        if m.sum() < 30:
            continue
        a = factor[t][m]
        b = label[t][m]
        if np.unique(a).size < 2:
            continue
        ra, rb = rankdata(a), rankdata(b)
        ra -= ra.mean()
        rb -= rb.mean()
        den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
        if den > 0:
            ics.append(float((ra * rb).sum() / den))
    return float(np.mean(ics)) if ics else np.nan


def build(categories: list[str] | None = None, save: bool = True,
          verbose: bool = True) -> tuple[np.ndarray, list[str], dict]:
    """
    Compute every registered factor into one array.

    Returns (X, names, issues) where X has shape (n_factors, n_dates, n_stocks).
    Set save=False to run without touching the artifacts on disk.
    """
    t0 = time.time()
    load_modules()

    panel = load_panel()
    base = Base(panel)
    dates = base.close.index
    stocks = list(base.close.columns)
    # order by (category, name) so the first axis matches factors_meta.csv exactly
    names = [n for n, s in sorted(FACTORS.items(),
                                  key=lambda kv: (kv[1]["category"], kv[0]))
             if not categories or s["category"] in categories]

    X = np.full((len(names), len(dates), len(stocks)), np.nan, dtype=np.float32)
    if verbose:
        print(f"building {len(names)} factors over {len(dates)} dates x {len(stocks)} stocks")
        print(f"output array: {X.nbytes / 1024**2:.0f} MB float32\n")

    issues = {}
    for i, name in enumerate(names):
        spec = FACTORS[name]
        t1 = time.time()
        f = spec["func"](base)
        if not isinstance(f, pd.DataFrame):
            raise TypeError(f"{name}: expected DataFrame, got {type(f)}")
        if list(f.index) != list(dates) or list(f.columns) != stocks:
            raise ValueError(f"{name}: index/columns mismatch")
        vals = f.where(base.mask).values.astype(np.float32)
        X[i] = vals

        nan_rate = float(np.isnan(vals).mean())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cs_std = float(np.nanmean(np.nanstd(vals, axis=1)))
        dead_days = float(np.mean(np.nansum(np.isfinite(vals), axis=1) < 30))
        issues[name] = {"nan_rate": nan_rate, "cs_std": cs_std, "dead_days": dead_days}
        if verbose:
            flag = ""
            if nan_rate > 0.5:
                flag += " NaN>50%"
            if not np.isfinite(cs_std) or cs_std == 0:
                flag += " ZERO-STD"
            if dead_days > 0.5:
                flag += " FEW-STOCKS"
            print(f"  [{i + 1:2d}/{len(names)}] {spec['category']} {name:<24s} "
                  f"nan={nan_rate:5.1%} cs_std={cs_std:8.5f} "
                  f"{time.time() - t1:4.1f}s{flag}")

    meta = metadata()
    meta["nan_rate"] = meta["name"].map(lambda n: issues[n]["nan_rate"]).round(4)
    meta["cs_std"] = meta["name"].map(lambda n: issues[n]["cs_std"]).round(6)
    meta["dead_days"] = meta["name"].map(lambda n: issues[n]["dead_days"]).round(4)

    if save:
        PROC.mkdir(parents=True, exist_ok=True)
        RESULTS.mkdir(parents=True, exist_ok=True)
        # The metadata file is human-facing only; if another process (an editor or
        # a preview pane) holds it open, keep going instead of losing the array.
        for target in (OUT_META, META_COPY):
            try:
                meta.to_csv(target, index=False, encoding="utf-8-sig")
            except PermissionError:
                print(f"[warn] {target.relative_to(ROOT)} is locked by another "
                      f"process; metadata not rewritten (array unaffected)")
        np.save(OUT_NPY, X, allow_pickle=False)
        np.savez_compressed(
            OUT_NPZ,
            X=X,
            names=np.array(names),
            dates=dates.values.astype("datetime64[D]"),
            stocks=np.array(stocks),
            category=np.array([FACTORS[n]["category"] for n in names]),
        )
        if verbose:
            print(f"\nsaved {OUT_NPZ.relative_to(ROOT)} "
                  f"({OUT_NPZ.stat().st_size / 1024**2:.0f} MB)"
                  f" and {OUT_NPY.name} ({OUT_NPY.stat().st_size / 1024**2:.0f} MB, "
                  f"memory-mappable)")
            print(f"metadata targets: {OUT_META.relative_to(ROOT)}, "
                  f"{META_COPY.relative_to(ROOT)}")
    if verbose:
        print(f"total {time.time() - t0:.0f}s")
    return X, names, issues


def screen(X: np.ndarray, names: list[str], verbose: bool = True) -> pd.DataFrame:
    """RankIC screen on the training period (printed and returned, not saved)."""
    if not MODEL_DATA.exists():
        if verbose:
            print("model_data.pkl not found; run experiments/run_preprocess.py first")
        return pd.DataFrame()
    with open(MODEL_DATA, "rb") as f:
        d = pickle.load(f)
    mask = (d["masks"]["sample_ok"] & d["split"]["train"]).values
    y = d["labels"]["y_cc"].values

    rows = [{"name": n, "category": FACTORS[n]["category"],
             "direction": FACTORS[n]["direction"],
             "train_rank_ic": rank_ic(X[i], y, mask)}
            for i, n in enumerate(names)]
    df = pd.DataFrame(rows)
    df["abs_ic"] = df["train_rank_ic"].abs()
    df = df.sort_values("abs_ic", ascending=False)
    if verbose:
        print("\nRankIC screen, training period (y_cc, top 20 by |IC|)")
        print(df.head(20).to_string(index=False))
        print(f"\n|IC| summary: mean {df['abs_ic'].mean():.4f}  "
              f"median {df['abs_ic'].median():.4f}  max {df['abs_ic'].max():.4f}")
        print(f"factors with |IC| > 0.02: {(df['abs_ic'] > 0.02).sum()} / {len(df)}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic", action="store_true", help="print a RankIC screen")
    ap.add_argument("--only", nargs="*", default=None,
                    help="categories to build, e.g. --only A E")
    args = ap.parse_args()
    X, names, _ = build(args.only)
    if args.ic:
        screen(X, names)


if __name__ == "__main__":
    main()


