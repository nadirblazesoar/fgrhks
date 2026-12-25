"""
Greedy forward selection by incremental composite IC (README Step 3, 6.3).

The ablation question is: *given what I already hold, does adding this factor improve
the combined score?* Correlation-based de-duplication only answers "are these two
similar", which is a different question — two moderately correlated factors can still
both add value, and two uncorrelated factors can both be useless.

Procedure
    * candidates are pre-ranked and sign-aligned z-scores from the training period;
    * at each step, try adding every remaining candidate and keep the one that
      maximises the **validation** composite RankIC;
    * stop when no candidate improves it by more than `eps`, or at `max_steps`.

Validation is the decision period, never the test period, so the resulting set is
comparable with a parameter search that also selects on validation.
"""
from __future__ import annotations

import numpy as np

import metrics as M


def zscore_pool(scores: dict[str, np.ndarray], period: dict) -> dict[str, np.ndarray]:
    """
    Restrict the aligned z-scores to the period's rows and zero out unusable cells.

    Pre-slicing keeps the inner loop of the greedy search to pure array arithmetic.
    """
    rows, mask = period["rows"], period["mask"]
    out = {}
    for name, z in scores.items():
        sub = np.where(mask, z[rows], 0.0).astype(np.float32)
        out[name] = sub
    return out


def _composite_ic(selected: list[str], pool: dict[str, np.ndarray],
                  label: np.ndarray, period: dict) -> float:
    if not selected:
        return np.nan
    stacked = np.mean([pool[s] for s in selected], axis=0)
    ic = M.cross_sectional_ic(stacked, label[period["rows"]], period["mask"])
    return float(np.nanmean(ic)) if np.isfinite(ic).any() else np.nan


def greedy(scores_valid: dict[str, np.ndarray], label: np.ndarray,
           period: dict, max_steps: int = 20, eps: float = 1e-4,
           verbose: bool = True) -> dict:
    """
    Forward selection on one period.

    Returns the selected order, the IC after each step, and the full path so the
    marginal contribution of every added factor is recoverable.
    """
    pool = zscore_pool(scores_valid, period)
    remaining = list(pool)
    selected: list[str] = []
    path: list[dict] = []
    best_ic = np.nan

    for step in range(1, max_steps + 1):
        trial = []
        for name in remaining:
            ic = _composite_ic(selected + [name], pool, label, period)
            trial.append((name, ic))
        trial = [(n, ic) for n, ic in trial if np.isfinite(ic)]
        if not trial:
            break
        trial.sort(key=lambda t: -t[1])
        name, ic = trial[0]
        gain = ic - best_ic if np.isfinite(best_ic) else ic
        if np.isfinite(best_ic) and gain <= eps:
            if verbose:
                print(f"    stop at step {step}: best gain {gain:+.5f} <= {eps}")
            break
        selected.append(name)
        remaining.remove(name)
        best_ic = ic
        path.append({"step": step, "factor": name, "composite_ic": ic,
                     "marginal": gain})
        if verbose:
            print(f"    step {step:2d}: +{name:<28s} IC {ic:+.4f} "
                  f"(marginal {gain:+.4f})")

    return {"selected": selected, "path": path, "final_ic": best_ic,
            "n_steps": len(selected)}
