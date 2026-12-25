"""
Factor registry.

Every factor is a function of a `Base` instance returning a wide float32 frame.
Registering it through @factor stores the metadata the README requires each
factor to carry: category, formula, inputs, parameters, expected sign and a
short economic note.

Usage
    from factors import FACTORS, build_all
    import factors.trend, factors.volatility, ...   # triggers registration

The expected sign ('+' / '-' / '?') is the *hypothesised* direction of the
factor's rank IC against future returns, recorded before any estimation. It is
used later to align factor directions using the training period only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

FACTORS: dict[str, dict] = {}


@dataclass
class FactorSpec:
    name: str
    category: str
    func: Callable
    formula: str
    inputs: str
    params: dict = field(default_factory=dict)
    direction: str = "?"
    note: str = ""
    version: str = "v1"


def factor(category: str, formula: str, inputs: str, params: dict | None = None,
           direction: str = "?", note: str = "", version: str = "v1"):
    """
    Decorator registering one factor.

    Parameters
    ----------
    category : one of A/B/C/D/E, matching README 4.2
    formula  : the mathematical definition, written as plain text
    inputs   : which base series are used
    params   : parameter values, e.g. {"window": 20}
    direction: expected sign of the rank IC ('+', '-', '?')
    note     : economic intuition and caveats
    """
    def deco(fn: Callable) -> Callable:
        name = fn.__name__
        if name in FACTORS:
            raise ValueError(f"duplicate factor name: {name}")
        FACTORS[name] = {
            "name": name,
            "category": category,
            "func": fn,
            "formula": formula,
            "inputs": inputs,
            "params": params or {},
            "direction": direction,
            "note": note,
            "version": version,
        }
        return fn
    return deco


def load_modules() -> None:
    """Import every category module so the decorators run."""
    from . import trend, volatility, volume, candle, decay  # noqa: F401


def metadata() -> pd.DataFrame:
    """One row per registered factor, all metadata columns."""
    load_modules()
    rows = []
    for spec in FACTORS.values():
        rows.append({
            "name": spec["name"],
            "category": spec["category"],
            "formula": spec["formula"],
            "inputs": spec["inputs"],
            "params": str(spec["params"]),
            "direction": spec["direction"],
            "note": spec["note"],
            "version": spec["version"],
        })
    return pd.DataFrame(rows).sort_values(["category", "name"]).reset_index(drop=True)


def build_all(base, categories: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """
    Compute every registered factor.

    Returns
    -------
    dict name -> DataFrame (float32), NaN outside the valid/warm-up region.
    """
    load_modules()
    out = {}
    for name, spec in FACTORS.items():
        if categories and spec["category"] not in categories:
            continue
        f = spec["func"](base)
        if not isinstance(f, pd.DataFrame):
            raise TypeError(f"{name} did not return a DataFrame")
        if list(f.index) != list(base.close.index):
            raise ValueError(f"{name}: index mismatch")
        if list(f.columns) != list(base.close.columns):
            raise ValueError(f"{name}: column mismatch")
        out[name] = f.astype("float32").where(base.mask)
    return out
