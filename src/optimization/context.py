# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Shared context and metric plumbing for every parameter search.

The three search methods (grid, random, learnable) must agree on four things, and
this module is where they are fixed once:

  1. **which rows belong to which period** — taken from model_data, not rebuilt;
  2. **how a factor is scored** — `describe_factor` is the single code path, so a
     number produced by the grid search means exactly the same thing in the random
     and learnable searches;
  3. **how the orientation is chosen** — from the training period only;
  4. **which period may be used for decisions** — validation; test is reported.

Everything is torch-free so the searches stay usable without the model stack.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from metrics import aligned_perf, cross_sectional_ic, perf       # noqa: E402
from optimization import param_families as pf                    # noqa: E402

PERIODS = ("train", "valid", "test")
MODEL_DATA = PROC / "model_data.pkl"
FACTORS_NPZ = PROC / "factors.npz"


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------
def load_context(model_data: Path | str | None = None) -> dict:
    """
    Load the label, the panel and the per-period row/mask slices.

    Returns a dict with the shared arrays plus, for each period, the date indices
    and the boolean sample mask restricted to those dates.
    """
    path = Path(model_data) if model_data else MODEL_DATA
    with open(path, "rb") as f:
        d = pickle.load(f)

    from factors.base import Base, load_panel
    base = Base(load_panel())
    dates = base.close.index
    stocks = list(base.close.columns)
    if list(d["split"]["train"].index) != list(dates):
        raise ValueError("model_data dates do not match the panel")
    if list(d["split"]["train"].columns) != stocks:
        raise ValueError("model_data stocks do not match the panel")

    ctx = {"base": base, "label": d["labels"]["y_cc"].values,
           "dates": dates, "stocks": stocks, "raw": d}
    ok = d["masks"]["sample_ok"]
    for p in PERIODS:
        frame = ok & d["split"][p]
        rows = np.where(frame.values.any(axis=1))[0]
        ctx[p] = {"rows": rows, "mask": frame.values[rows]}
    return ctx


def resolve_families(names: list[str] | None = None) -> list[pf.Family]:
    """All families, or the named subset (raises on an unknown name)."""
    return pf.FAMILIES if not names else [pf.by_name(n) for n in names]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def evaluate(factor: np.ndarray, ctx: dict) -> dict:
    """Per-period IC series and summary for one factor array."""
    out = {}
    for p in PERIODS:
        sub = factor[ctx[p]["rows"]]
        ic = cross_sectional_ic(sub, ctx["label"][ctx[p]["rows"]], ctx[p]["mask"])
        out[p] = perf(ic)
        out[f"ic_{p}"] = ic
    return out


def describe_factor(factor: np.ndarray, ctx: dict,
                    objective: str = "icir") -> dict | None:
    """
    Flat metric row for one factor: orientation plus per-period statistics.

    Returns None when the factor is degenerate (no finite IC on the training
    period), which is how a broken parameter combination is filtered out.
    """
    ev = evaluate(factor, ctx)
    train_ic = ev["ic_train"]
    if not np.isfinite(train_ic).any():
        return None
    sign = 1.0 if np.nanmean(train_ic) >= 0 else -1.0
    row = {"sign": sign}
    for p in PERIODS:
        ap = aligned_perf(ev[f"ic_{p}"], sign)
        for key in ("n", "ic", "icir", "t", "t_nw", "pos"):
            row[f"{key}_{p}"] = ap[key]
    row["objective"] = row[f"{objective}_valid"]
    return row


def summarise_pair(base_row: dict, best_row: dict) -> dict:
    """Base-vs-selected deltas shared by all three searches."""
    rec = {}
    for p in PERIODS:
        for m in ("n", "ic", "icir", "t", "t_nw", "pos"):
            rec[f"base_{m}_{p}"] = base_row.get(f"{m}_{p}", np.nan)
            rec[f"best_{m}_{p}"] = best_row.get(f"{m}_{p}", np.nan)
        for m in ("ic", "icir", "t"):
            rec[f"delta_{m}_{p}"] = rec[f"best_{m}_{p}"] - rec[f"base_{m}_{p}"]
    rec["sign_changed"] = bool(np.sign(base_row["sign"]) != np.sign(best_row["sign"])) \
        if np.isfinite(base_row["sign"]) and np.isfinite(best_row["sign"]) else False
    return rec


# ---------------------------------------------------------------------------
# Result paths
# ---------------------------------------------------------------------------
def result_dir(kind: str, create: bool = True) -> Path:
    """results/optimization/<kind>/ — the only place a search may write."""
    path = RESULTS / "optimization" / kind
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path
