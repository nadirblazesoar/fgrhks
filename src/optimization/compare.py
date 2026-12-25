"""
Cross-method comparison (README Step 2, E1-E6 matrix).

Pure functions over the summaries written under results/optimization/: no search
is re-run, so a comparison can be refreshed instantly after any experiment.

Two views matter:
  * **all families** available per method — overall coverage, unequal sample;
  * **equal footing** — only families covered by every method, which is the
    comparison a reader will trust.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from optimization.context import RESULTS

SOURCE_DIRS = {"grid": "grid", "random": "random"}
KEEP = ["family", "method",
        "base_ic_valid", "best_ic_valid", "delta_ic_valid",
        "base_ic_test", "best_ic_test", "delta_ic_test",
        "base_icir_valid", "best_icir_valid", "delta_icir_valid",
        "base_icir_test", "best_icir_test", "delta_icir_test",
        "sign_changed"]


def _load(path: Path, method: str) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "method" not in df.columns:
        df["method"] = method
    if "sign_changed" not in df.columns:
        df["sign_changed"] = False
    keep = [c for c in KEEP if c in df.columns]
    out = df[keep].copy()
    out["method"] = df["method"]
    return out


def load_summaries(results_root: Path | None = None) -> pd.DataFrame:
    """Concatenate every available summary, tagged by method."""
    root = (results_root or RESULTS) / "optimization"
    frames = []
    for kind, sub in SOURCE_DIRS.items():
        df = _load(root / sub / "summary.csv", kind)
        if df is not None:
            frames.append(df)
    learn = root / "learnable" / "summary.csv"
    if learn.exists():
        lr = pd.read_csv(learn)
        for m in sorted(lr["method"].unique()):
            sub = lr[lr["method"] == m].copy()
            sub["method"] = str(m)
            if "sign_changed" not in sub.columns:
                sub["sign_changed"] = False
            keep = [c for c in KEEP if c in sub.columns]
            frames.append(sub[keep].copy())
    if not frames:
        raise SystemExit("no summaries found under results/optimization/; run a search first")
    df = pd.concat(frames, ignore_index=True)
    df["sign_changed"] = df["sign_changed"].fillna(False).astype(bool)
    return df


def _aggregate(df: pd.DataFrame, title: str) -> tuple[pd.DataFrame, str]:
    rows = []
    for method, g in df.groupby("method"):
        dv, dt = g["delta_ic_valid"], g["delta_ic_test"]
        rows.append({
            "method": method,
            "families": len(g),
            "improved_valid": int((dv > 0).sum()),
            "median_delta_valid": float(dv.median()),
            "improved_test": int((dt > 0).sum()),
            "median_delta_test": float(dt.median()),
            "transfer_ratio": (float(dt.median() / dv.median())
                               if dv.median() else np.nan),
            "sign_flips": int(g["sign_changed"].sum()),
        })
    out = pd.DataFrame(rows).sort_values("median_delta_test", ascending=False)
    text = f"\n=== {title} ===\n" + out.round(4).to_string(index=False)
    return out, text


def compare(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Build the comparison table and a text report.

    Returns (rows, text): `rows` is the per-(family, method) table that
    experiments/run_compare.py stores under results/optimization/compare/.
    """
    text = f"methods: {sorted(df['method'].unique())}\nfamilies: {df['family'].nunique()}"
    text += _aggregate(df, "all families available per method")[1]

    n_methods = df["method"].nunique()
    coverage = df.groupby("family")["method"].nunique()
    shared = list(coverage[coverage >= n_methods].index)
    if shared:
        sub = df[df["family"].isin(shared)]
        text += _aggregate(sub, f"equal footing ({len(shared)} families, every method)")[1]

        piv = sub.pivot_table(index="family", columns="method",
                              values="delta_ic_test", aggfunc="mean")
        cols = [c for c in piv.columns if c != "original"]
        if len(cols) >= 2:
            piv = piv.assign(winner=piv[cols].idxmax(axis=1))
            text += ("\n\n=== head to head on the test period (delta IC) ===\n"
                     + piv.round(4).to_string())
            text += "\n\nwins per method:\n" + piv["winner"].value_counts().to_string()

        base = sub.drop_duplicates("family")[["family", "base_ic_valid", "base_ic_test"]]
        text += ("\n\n=== baseline level of the shared families (test period) ===\n"
                 + base.sort_values("base_ic_test", ascending=False).head(10)
                 .round(4).to_string(index=False))
    else:
        text += "\n\nno family is covered by every method; skipping the equal-footing view"
    return df.sort_values(["method", "delta_ic_test"], ascending=[True, False]), text


def grid_vs_random(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Two-way view of the two traditional searches, on their shared families."""
    need = {"grid", "random"}
    if not need.issubset(set(df["method"])):
        return pd.DataFrame(), "\ngrid-vs-random view unavailable (missing a search)"
    sub = df[df["method"].isin(need)]
    piv = sub.pivot_table(index="family", columns="method",
                          values=["delta_icir_test", "delta_icir_valid",
                                  "base_icir_test"], aggfunc="mean")
    if piv.empty:
        return pd.DataFrame(), "\ngrid-vs-random view empty"
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.dropna(subset=[c for c in piv.columns if c.endswith(("_grid", "_random"))],
                     how="all")
    piv["winner_test"] = np.where(
        piv["delta_icir_test_grid"] > piv["delta_icir_test_random"], "grid",
        np.where(piv["delta_icir_test_random"] > piv["delta_icir_test_grid"],
                 "random", "tie"))
    text = ("\n\n=== grid vs random on test-period ICIR ===\n"
            + piv["winner_test"].value_counts().to_string())
    return piv.reset_index(), text

