# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Single entry point for the data used by models.

`PanelData` assembles the three things every model needs and guarantees they are
aligned: the base series (from the frozen panel), the label, and the boolean
masks that define which stock-days are usable in each period.

Nothing here imports torch, so the loader is usable from numpy/pandas code as
well; the training code wraps the arrays into tensors itself.

Guarantees
    * dates and stocks are identical for every array returned
    * the base series are computed by factors.base.Base, i.e. exactly the same
      code that produced the factor library, so a learned factor and a
      hand-written factor are directly comparable
    * masks come from data/processed/model_data.pkl, i.e. the same split that the
      grid and random searches used
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from data import labels as L
from factors.base import Base, load_panel

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
MODEL_DATA = PROC / "model_data.pkl"

PERIODS = ("train", "valid", "test")

# names that can be served as a (T, N) base series
BASE_SERIES = ("ret", "gap", "intraday", "amp", "body", "upper", "lower",
               "close_pos", "dlog_vol")


class PanelData:
    """Aligned panel, label, masks and split."""

    def __init__(self, model_data_path: Path | str | None = None,
                 verbose: bool = False):
        self.panel = load_panel()
        self.base = Base(self.panel)
        self.dates: pd.DatetimeIndex = self.base.close.index
        self.stocks: list[str] = list(self.base.close.columns)

        path = Path(model_data_path) if model_data_path else MODEL_DATA
        with open(path, "rb") as f:
            d = pickle.load(f)
        self._d = d

        # alignment is a hard requirement, not an assumption
        if list(d["split"]["train"].index) != list(self.dates):
            raise ValueError("model_data dates do not match the panel")
        if list(d["split"]["train"].columns) != self.stocks:
            raise ValueError("model_data stocks do not match the panel")

        self.masks = d["masks"]
        self.splits = d["split"]
        self._labels = {k: v for k, v in d["labels"].items()}
        self._features = d["features"]
        self._cache: dict[str, np.ndarray] = {}

        if verbose:
            print(f"panel {len(self.dates)} dates x {len(self.stocks)} stocks")
            for p in PERIODS:
                print(f"  {p}: {len(self.period(p)['rows'])} usable dates")

    # ------------------------------------------------------------------ series
    def series(self, name: str) -> np.ndarray:
        """
        A base series as a (T, N) float32 array.

        Accepts the intraday series of factors.base.Base as well as the relative
        volume series stored in model_data.
        """
        if name in self._cache:
            return self._cache[name]

        if name in BASE_SERIES:
            arr = getattr(self.base, name).values
        elif name == "pos_ret":
            arr = (self.base.ret > 0).astype(np.float32).where(
                self.base.ret.notna()).values
        elif name.startswith("rel_vol"):
            window = int(name.split("_")[-1])
            arr = self.base.rel_vol(window).values
        elif name.startswith("absret"):
            arr = self.base.ret.abs().values
        elif name.startswith("ret2"):
            arr = (self.base.ret ** 2).values
        elif name in self._features:
            arr = self._features[name].values
        else:
            raise KeyError(f"unknown series {name!r}")
        arr = np.asarray(arr, dtype=np.float32)
        self._cache[name] = arr
        return arr

    def series_frame(self, name: str) -> pd.DataFrame:
        """
        Same series as `series()` but as a wide frame.

        Used where the pandas-based factor helpers (decay_sum, rolling windows) are
        reused directly, so the stability study computes weights exactly the way the
        factor library does.
        """
        base = self.base
        if name in BASE_SERIES:
            return getattr(base, name)
        if name == "pos_ret":
            return (base.ret > 0).astype(np.float32).where(base.ret.notna())
        if name.startswith("rel_vol"):
            return base.rel_vol(int(name.split("_")[-1]))
        if name.startswith("absret"):
            return base.ret.abs()
        if name in self._features:
            return self._features[name]
        raise KeyError(f"unknown series {name!r}")

    # ------------------------------------------------------------------ labels
    def label(self, name: str = "y_cc") -> np.ndarray:
        """Raw forward return, (T, N) float32."""
        return np.asarray(self._labels[name].values, dtype=np.float32)

    def label_z(self, name: str = "y_cc") -> np.ndarray:
        """
        Cross-sectional rank-Gaussian version of the label, (T, N) float32.

        This is the differentiable training target; evaluation always uses the
        raw label and a proper rank IC.
        """
        key = f"{name}_z"
        if key not in self._cache:
            frame = pd.DataFrame(self._labels[name])
            z = L.rank_gaussian(frame, mask=self.masks["sample_ok"])
            self._cache[key] = np.asarray(z.values, dtype=np.float32)
        return self._cache[key]

    # ----------------------------------------------------------------- periods
    def period(self, name: str) -> dict:
        """
        Rows (date indices) and the stock mask for one period.

        `rows` only keeps dates that contain at least one usable observation, so
        a training loop never iterates over empty cross-sections.
        """
        if name not in self.splits:
            raise KeyError(f"unknown period {name!r}")
        frame = self.masks["sample_ok"] & self.splits[name]
        rows = np.where(frame.values.any(axis=1))[0]
        return {"rows": rows, "mask": frame.values[rows], "name": name}

    def periods(self) -> dict[str, dict]:
        return {p: self.period(p) for p in PERIODS}

    def dates_of(self, name: str) -> pd.DatetimeIndex:
        return self.dates[self.period(name)["rows"]]

    # -------------------------------------------------------------------- misc
    def close(self) -> pd.DataFrame:
        return self.base.close

    def summary(self) -> pd.DataFrame:
        rows = []
        for p in PERIODS:
            info = self.period(p)
            rows.append({"period": p,
                         "dates": len(info["rows"]),
                         "observations": int(info["mask"].sum()),
                         "first": self.dates[info["rows"][0]].date(),
                         "last": self.dates[info["rows"][-1]].date()})
        return pd.DataFrame(rows)


def load_panel_data(verbose: bool = False) -> PanelData:
    """Convenience constructor."""
    return PanelData(verbose=verbose)

