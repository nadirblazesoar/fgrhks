# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Diagnostics for a search run (README Step 2 / 5.5).

Answers the questions a referee will ask about a parameter search:
  1. was the whole grid / budget actually evaluated?
  2. does a validation gain survive to the test period?
  3. how often does the search reverse the factor's economic orientation?
  4. are the selected parameters identified, or merely pushed to a grid edge?
  5. how good were the hand-chosen parameters to begin with?

Engine only: returns a report string; the caller decides where to store it.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from optimization import param_families as pf
from optimization.context import RESULTS


def _load(kind: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    root = RESULTS / "optimization" / kind
    summ = pd.read_csv(root / "summary.csv") if (root / "summary.csv").exists() else None
    cand = (pd.read_csv(root / "all_candidates.csv")
            if (root / "all_candidates.csv").exists() else None)
    return summ, cand


def diagnose(kind: str = "grid", top: int = 12) -> str:
    """Human-readable diagnostic report for one search directory."""
    summ, cand = _load(kind)
    if summ is None:
        return f"no summary found under results/optimization/{kind}/"

    lines = [f"diagnostics: {kind}", "=" * 60]
    if cand is not None:
        lines.append(f"families {summ['family'].nunique()} | "
                     f"evaluated combinations {len(cand)}")
    else:
        lines.append(f"families {summ['family'].nunique()}")

    # ---- 1. coverage (grid only: every combination should be present)
    if cand is not None and kind == "grid":
        missing = []
        for fam in pf.FAMILIES:
            got = int((cand["family"] == fam.name).sum())
            if got != fam.n_combos:
                missing.append((fam.name, fam.n_combos, got))
        lines.append("\n[1] grid coverage")
        if missing:
            for name, want, got in missing:
                lines.append(f"    {name:22s} attempted {want} evaluated {got}")
        else:
            lines.append("    every family evaluated its full grid")

    # ---- 2. validation gain vs test gain
    if {"delta_icir_valid", "delta_icir_test"}.issubset(summ.columns):
        dv, dt = summ["delta_icir_valid"], summ["delta_icir_test"]
        r, p = spearmanr(dv, dt)
        lines += ["\n[2] does a validation gain survive out of sample?",
                  f"    improved on validation : {(dv > 0).sum():2d} / {len(summ)}",
                  f"    improved on test       : {(dt > 0).sum():2d} / {len(summ)}",
                  f"    improved on both       : {((dv > 0) & (dt > 0)).sum():2d} / {len(summ)}",
                  f"    median delta ICIR      : validation {dv.median():+.4f} | "
                  f"test {dt.median():+.4f}",
                  f"    Spearman(delta valid, delta test) = {r:+.3f} (p={p:.4f})"]

    # ---- 3. orientation flips
    if "sign_changed" in summ.columns:
        flips = summ[summ["sign_changed"].fillna(False).astype(bool)]
        lines.append(f"\n[3] families whose parameters reverse the orientation: "
                     f"{len(flips)} / {len(summ)}")
        for _, row in flips.iterrows():
            lines.append(f"    {row['family']:22s} "
                         f"valid {row.get('delta_icir_valid', np.nan):+.4f} | "
                         f"test {row.get('delta_icir_test', np.nan):+.4f}")

    # ---- 4. degradation cases
    if {"delta_icir_valid", "delta_icir_test"}.issubset(summ.columns):
        bad = summ[(summ["delta_icir_valid"] > 0.05) & (summ["delta_icir_test"] < -0.02)]
        lines.append(f"\n[4] gained on validation, lost on test: {len(bad)} families")
        for _, row in bad.iterrows():
            lines.append(f"    {row['family']:22s} "
                         f"valid {row['base_icir_valid']:+.4f} -> "
                         f"{row.get('best_icir_valid', np.nan):+.4f}"
                         f" | test {row['base_icir_test']:+.4f} -> "
                         f"{row['best_icir_test']:+.4f}")

    # ---- 5. quality of the human parameters
    if "baseline_pct_valid" in summ.columns:
        pct = summ["baseline_pct_valid"].dropna()
        if len(pct):
            lines += ["\n[5] rank of the hand-chosen parameters inside their own grid "
                      "(validation)",
                      f"    median percentile {pct.median():.2f} | already best "
                      f"{int((pct >= 0.999).sum())} | top decile {int((pct >= 0.9).sum())} "
                      f"| bottom quartile {int((pct <= 0.25).sum())}"]
            already = summ.loc[summ["baseline_pct_valid"] >= 0.999, "family"].tolist()
            if already:
                lines.append("    hand parameters already optimal: " + ", ".join(already))

    # ---- 6. boundary hits
    if kind == "grid" and "selected_params" in summ.columns:
        rows = []
        for _, row in summ.iterrows():
            try:
                fam = pf.by_name(row["family"])
            except KeyError:
                continue
            params = json.loads(row["selected_params"])
            edge = []
            for k, v in params.items():
                g = fam.grid[k]
                if len(g) > 1 and v in (min(g), max(g)):
                    edge.append(f"{k}={v}{'+' if v == max(g) else '-'}")
            if edge:
                rows.append({"family": row["family"],
                             "delta_valid": row.get("delta_icir_valid", np.nan),
                             "delta_test": row.get("delta_icir_test", np.nan),
                             "edge": ", ".join(edge)})
        lines.append(f"\n[6] selected values sitting on a grid edge: {len(rows)} / {len(summ)}")
        if rows:
            n_max = sum(r["edge"].count("+") for r in rows)
            n_min = sum(r["edge"].count("-") for r in rows)
            lines.append(f"    at the maximum: {n_max} | at the minimum: {n_min}")
            for r in sorted(rows, key=lambda x: -(x["delta_valid"]
                                                  if np.isfinite(x["delta_valid"]) else 0))[:top]:
                lines.append(f"    {r['family']:22s} d_valid {r['delta_valid']:+.4f} "
                             f"d_test {r['delta_test']:+.4f}  {r['edge']}")

    # ---- 7. best and worst out of sample
    cols = [c for c in ("family", "base_icir_test", "best_icir_test",
                        "delta_icir_test", "delta_icir_valid") if c in summ.columns]
    if len(cols) >= 3:
        lines.append("\n[7] top 8 by test improvement")
        lines.append(summ.sort_values("delta_icir_test", ascending=False)[cols]
                     .head(8).round(4).to_string(index=False))
        lines.append("\n    bottom 5")
        lines.append(summ.sort_values("delta_icir_test")[cols]
                     .head(5).round(4).to_string(index=False))

    return "\n".join(lines)
