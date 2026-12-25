"""
Random-search engine (README Step 2, method C).

Engine only: returns data frames, writes nothing.

Two sampling modes
    discrete    draw from the same candidate values as the grid, so random search
                is a subsample of it at equal budget and isolates the effect of
                the search strategy;
    continuous  draw uniformly inside the same bounds, including values the grid
                never evaluates — the stronger test of a hand-built grid.

Repeated `reps` times because a single random draw is noisy; the summary averages
over repetitions and also stores the rep-level dispersion.
"""
from __future__ import annotations

import json
import random
import warnings

import numpy as np
import pandas as pd

from optimization.context import PERIODS, describe_factor, summarise_pair
from optimization.param_families import Family


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def _is_int_grid(values: tuple) -> bool:
    return all(isinstance(v, (int, np.integer)) for v in values)


def sample_params(fam: Family, mode: str, rng: random.Random) -> dict:
    out = {}
    for k, values in fam.grid.items():
        if mode == "discrete":
            out[k] = rng.choice(list(values))
        else:
            lo, hi = min(values), max(values)
            if lo == hi:
                out[k] = lo
            elif _is_int_grid(values):
                out[k] = rng.randint(int(lo), int(hi))
            else:
                out[k] = round(rng.uniform(float(lo), float(hi)), 4)
    return out


def draw_budget(fam: Family, mode: str, budget: int, rng: random.Random) -> list[dict]:
    """Draw up to `budget` distinct parameter dictionaries."""
    seen, out, attempts = set(), [], 0
    while len(out) < budget and attempts < budget * 20:
        attempts += 1
        p = sample_params(fam, mode, rng)
        key = json.dumps(p, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def eval_family(fam: Family, params: dict, ctx: dict, objective: str) -> dict | None:
    try:
        factor = fam.compute(ctx["base"], params).values.astype(np.float32)
    except Exception as exc:
        warnings.warn(f"{fam.name} {params}: {exc}")
        return None
    desc = describe_factor(factor, ctx, objective)
    if desc is None:
        return None
    row = {"family": fam.name, "category": fam.category,
           "params": json.dumps(params, ensure_ascii=False)}
    row.update(desc)
    return row


def run(ctx: dict, families: list[Family], mode: str = "continuous",
        budget: str | int = "same", reps: int = 3, objective: str = "icir",
        seed: int = 0, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (candidates, summary, selected)."""
    cand_rows, summary = [], []
    n = len(families)
    for i, fam in enumerate(families, 1):
        rng = random.Random(seed * 10_000 + i)
        baseline = eval_family(fam, fam.baseline, ctx, objective)
        if baseline is None:
            if verbose:
                print(f"  [{i:2d}/{n}] {fam.name:<24s} baseline invalid")
            continue

        b = int(fam.n_combos if budget == "same" else budget)
        per_rep = []
        for rep in range(reps):
            recs = []
            for params in draw_budget(fam, mode, b, rng):
                r = eval_family(fam, params, ctx, objective)
                if r is None or not np.isfinite(r["objective"]):
                    continue
                r["rep"] = rep
                recs.append(r)
            if recs:
                cand_rows.extend(recs)
                per_rep.append(max(recs, key=lambda x: x["objective"]))
        if not per_rep:
            if verbose:
                print(f"  [{i:2d}/{n}] {fam.name:<24s} no valid draw")
            continue

        best = max(per_rep, key=lambda x: x["objective"])
        rec = {"family": fam.name, "category": fam.category, "method": "random",
               "mode": mode, "grid_size": fam.n_combos, "budget": b,
               "reps": len(per_rep),
               "baseline_params": json.dumps(fam.baseline, ensure_ascii=False),
               "selected_params": best["params"], "sign": best["sign"]}
        base_pair = summarise_pair(baseline, best)
        for k, v in base_pair.items():
            if k.startswith("delta_"):
                continue
            rec[k] = v
        # summary keeps the mean over repetitions, not just the best draw
        for p in PERIODS:
            for m in ("ic", "icir", "t"):
                vals = [r[f"{m}_{p}"] for r in per_rep]
                rec[f"best_{m}_{p}"] = float(np.mean(vals))
                rec[f"delta_{m}_{p}"] = rec[f"best_{m}_{p}"] - rec[f"base_{m}_{p}"]
                if m in ("ic", "icir"):
                    rec[f"best_{m}_{p}_std"] = (float(np.std(vals, ddof=1))
                                                if len(vals) > 1 else 0.0)
        rec["sign_changed"] = bool(np.sign(baseline["sign"]) != np.sign(best["sign"]))
        rec["test_improved_reps"] = int(sum(r["icir_test"] > baseline["icir_test"]
                                            for r in per_rep))
        summary.append(rec)
        if verbose:
            print(f"  [{i:2d}/{n}] {fam.name:<24s} draws={len(per_rep)}x{b} "
                  f"valid {rec['base_icir_valid']:+.4f} -> {rec['best_icir_valid']:+.4f} "
                  f"| test {rec['base_icir_test']:+.4f} -> {rec['best_icir_test']:+.4f}")

    cand_df = pd.DataFrame(cand_rows)
    summ_df = pd.DataFrame(summary)
    if not summ_df.empty:
        summ_df = summ_df.sort_values("delta_icir_valid", ascending=False)
    selected = {
        r["family"]: {"params": json.loads(r["selected_params"]), "sign": r["sign"],
                      "icir_valid": r["best_icir_valid"],
                      "icir_test": r["best_icir_test"]}
        for _, r in summ_df.iterrows()
    } if not summ_df.empty else {}
    return cand_df, summ_df, selected
