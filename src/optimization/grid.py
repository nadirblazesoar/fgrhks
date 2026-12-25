"""
Grid-search engine (README Step 2, method B).

Pure computation: it returns data frames and never touches the file system, so the
caller (experiments/run_grid.py) decides where results go.

Contract shared with the other searches
    * parameters are chosen on the **validation** period;
    * the orientation comes from the **training** period;
    * the original parameters are always evaluated in the same grid, so "before"
      and "after" come from identical code;
    * the resulting summary has the same columns as the random and learnable
      ones, which is what makes results/optimization/compare meaningful.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from optimization.context import PERIODS, describe_factor, summarise_pair
from optimization.param_families import Family


def search_family(fam: Family, ctx: dict, objective: str = "icir") -> pd.DataFrame:
    """Evaluate every parameter combination of one family."""
    rows = []
    for params in fam.combos():
        try:
            factor = fam.compute(ctx["base"], params).values.astype(np.float32)
        except Exception as exc:                      # a parameter may blow up
            warnings.warn(f"{fam.name} {params}: {exc}")
            continue
        desc = describe_factor(factor, ctx, objective)
        if desc is None:
            continue
        row = {"family": fam.name, "category": fam.category,
               "params": json.dumps(params, ensure_ascii=False)}
        row.update(desc)
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    key = f"{objective}_valid"
    df = df[np.isfinite(df[key])].copy()
    df["is_baseline"] = df["params"].map(lambda s: json.loads(s) == fam.baseline)
    df["rank_valid"] = df[key].rank(ascending=False, method="min")
    df["pct_valid"] = 1.0 - (df["rank_valid"] - 1) / max(len(df) - 1, 1)
    return df


def summarise(fam: Family, cand: pd.DataFrame, objective: str) -> dict:
    """Base-vs-selected row for one family."""
    key = f"{objective}_valid"
    base_rows = cand[cand["is_baseline"]]
    best = cand.sort_values(key, ascending=False).iloc[0]

    rec = {"family": fam.name, "category": fam.category, "method": "grid",
           "n_combos": len(cand),
           "baseline_params": json.dumps(fam.baseline, ensure_ascii=False),
           "selected_params": best["params"], "sign": float(best["sign"])}
    if base_rows.empty:
        rec["baseline_missing"] = True
        for p in PERIODS:
            for m in ("n", "ic", "icir", "t", "t_nw", "pos"):
                rec[f"base_{m}_{p}"] = np.nan
                rec[f"best_{m}_{p}"] = best[f"{m}_{p}"]
        return rec

    base = base_rows.iloc[0]
    rec["baseline_missing"] = False
    rec["baseline_pct_valid"] = float(base["pct_valid"])
    rec["baseline_rank_valid"] = int(base["rank_valid"])
    rec.update(summarise_pair(base.to_dict(), best.to_dict()))
    return rec


def run(ctx: dict, families: list[Family], objective: str = "icir",
        verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Run the grid search over `families`.

    Returns
        candidates  one row per (family, parameter combination)
        summary     one row per family, original vs selected
        selected    {family: {params, sign, icir_valid, icir_test}}
    """
    all_cand, summary = [], []
    n = len(families)
    for i, fam in enumerate(families, 1):
        cand = search_family(fam, ctx, objective)
        if cand.empty:
            if verbose:
                print(f"  [{i:2d}/{n}] {fam.name:<24s} no valid combination")
            continue
        all_cand.append(cand)
        rec = summarise(fam, cand, objective)
        summary.append(rec)
        if verbose:
            print(f"  [{i:2d}/{n}] {fam.name:<24s} grid={len(cand):3d} "
                  f"valid {rec['base_icir_valid']:+.4f} -> {rec['best_icir_valid']:+.4f} "
                  f"| test {rec['base_icir_test']:+.4f} -> {rec['best_icir_test']:+.4f}")

    cand_df = pd.concat(all_cand, ignore_index=True) if all_cand else pd.DataFrame()
    summ_df = pd.DataFrame(summary)
    if not summ_df.empty:
        summ_df = summ_df.sort_values("delta_icir_valid", ascending=False)
    selected = {
        r["family"]: {"params": json.loads(r["selected_params"]),
                      "sign": r["sign"],
                      "icir_valid": r["best_icir_valid"],
                      "icir_test": r["best_icir_test"]}
        for _, r in summ_df.iterrows()
    } if not summ_df.empty else {}
    return cand_df, summ_df, selected
