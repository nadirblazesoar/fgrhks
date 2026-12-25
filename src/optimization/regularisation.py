# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Regularisation audit and strength sweep (third follow-up experiment).

The question being answered
    In the learnable-parameter experiment the unregularised `free` layer was worse
    than the hand prior, while `free_reg` was stable but improved almost nothing.
    One explanation is that the penalty term and the correlation term are not on the
    same scale, i.e. the "regularisation strength" is not a strength at all but an
    arbitrary number that happens to dominate (or be negligible).

What this module measures
  1. **Audit** — at the fitted solution, the magnitude of the correlation term versus
     the penalty term. If the penalty is orders of magnitude larger, the model is
     effectively frozen at the prior and the tiny gains are not a finding about
     flexibility, they are a unit problem.
  2. **Sweep** — train the free layer for a grid of penalty strengths and record
     validation and test IC. If the validation optimum sits at the largest value of
     the grid, the grid is truncated; if it sits at zero, regularisation only hurts;
     an interior optimum is the only case in which "we found the right amount" is a
     defensible statement.
  3. **Scale-free view** — report every lambda also as a multiple of the penalty
     evaluated at the prior, so strengths are comparable across families whose
     weights live on different scales.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.evaluator import Evaluator
from models.factor_layer import LearnableFactor, effective_window, weight_entropy
from models.weight_layers import build_weight_layer
from optimization import param_families as pf
from optimization.learnable import METHODS, specs
from training.trainer import Trainer

REG_GRID = (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def _train(data, ev, family: str, spec: dict, reg: float, smooth: float,
           epochs: int, seed: int, lr: float = 0.01):
    """Train one free layer at a given penalty strength; return model and fits."""
    layer = build_weight_layer("free", spec["window"], init_weights=spec["weights"])
    model = LearnableFactor(data.series(spec["series"]), spec["window"], layer,
                            name=family)
    trainer = Trainer(model, ev, data.label_z(), data.period("train")["rows"],
                      n_dates=len(data.dates),
                      rows_valid=data.period("valid")["rows"],
                      lr=lr, batch=128, epochs=epochs, patience=20, eval_every=10,
                      reg_param=reg, reg_smooth=smooth,
                      baseline_weights=spec["weights"].numpy(),
                      seed=seed)
    fit = trainer.fit()
    return model, trainer, fit


def _metrics(data, ev, model, rep_sign: float | None = None) -> dict:
    rows = np.arange(len(data.dates))
    factor = ev.expand(rows, model.factor_values(rows), n_dates=len(data.dates))
    return ev.aligned_both(factor)


def audit(data, ev, families: list[str] | None = None, reg: float = 1.0,
          smooth: float = 1.0, epochs: int = 200, seed: int = 0) -> pd.DataFrame:
    """Loss decomposition at the current default regularisation (reg=smooth=1)."""
    all_specs = specs()
    fams = families or ["decay_ret", "rel_vol_mean", "up_ratio"]
    rows = []
    for family in fams:
        spec = all_specs[family]
        model, trainer, fit = _train(data, ev, family, spec, reg, smooth, epochs, seed)
        comp = trainer.loss_components()
        w = model.weights_vector
        w0 = spec["weights"].numpy()
        prior_dev = float(((w0 - w0) ** 2).sum())          # zero by definition
        scale = float((w0 ** 2).sum())
        rows.append({
            "family": family, "reg_param": reg, "reg_smooth": smooth,
            "corr": comp["corr"], "neg_corr": comp["neg_corr"],
            "penalty_dev": comp["penalty_dev"], "penalty_smooth": comp["penalty_smooth"],
            "weighted_penalty": comp["weighted_penalty"], "total": comp["total"],
            "penalty_over_loss": (comp["weighted_penalty"] / abs(comp["neg_corr"])
                                  if comp["neg_corr"] else np.nan),
            "prior_weight_sq": scale,
            "lambda_scale_free": (reg * scale / abs(comp["neg_corr"])
                                  if comp["neg_corr"] else np.nan),
            "best_epoch": fit["best_epoch"],
            "entropy": weight_entropy(w), "effective_window": effective_window(w),
        })
    return pd.DataFrame(rows)


def sweep(data, ev, family: str, grid=REG_GRID, epochs: int = 200,
          seed: int = 0, smooth_matches_param: bool = True) -> pd.DataFrame:
    """Validation and test IC as a function of the penalty strength."""
    spec = specs()[family]
    rows = []
    for reg in grid:
        smooth = reg if smooth_matches_param else 0.0
        model, trainer, fit = _train(data, ev, family, spec, reg, smooth, epochs, seed)
        comp = trainer.loss_components()
        w = model.weights_vector
        m = _metrics(data, ev, model)
        rows.append({
            "family": family, "reg_param": reg, "reg_smooth": smooth,
            "best_epoch": fit["best_epoch"],
            "rank_ic_train": m["rank_ic_train"], "rank_ic_valid": m["rank_ic_valid"],
            "rank_ic_test": m["rank_ic_test"],
            "ic_train": m["ic_train"], "ic_valid": m["ic_valid"], "ic_test": m["ic_test"],
            "corr": comp["corr"], "penalty_dev": comp["penalty_dev"],
            "penalty_smooth": comp["penalty_smooth"],
            "penalty_over_loss": (comp["weighted_penalty"] / abs(comp["neg_corr"])
                                  if comp["neg_corr"] else np.nan),
            "dev_from_prior": float(((w - spec["weights"].numpy()) ** 2).sum()),
            "entropy": weight_entropy(w), "effective_window": effective_window(w),
        })
    return pd.DataFrame(rows)


def summarise(audit_df: pd.DataFrame, sweep_df: pd.DataFrame) -> str:
    """Readable verdict: is the optimum interior, at zero, or at the grid edge?"""
    lines = ["regularisation audit", "=" * 60, "\n[1] loss components at the default strength"]
    if not audit_df.empty:
        cols = ["family", "neg_corr", "weighted_penalty", "penalty_over_loss",
                "lambda_scale_free", "best_epoch"]
        lines.append(audit_df[cols].round(5).to_string(index=False))
        ratio = audit_df["penalty_over_loss"].median()
        lines.append(f"\n    median penalty / loss = {ratio:.3f}"
                     + ("  -> the penalty dominates the objective"
                        if ratio > 0.2 else
                        "  -> the penalty is a small correction"))

    if not sweep_df.empty:
        lines += ["\n[2] strength sweep", ""]
        cols = ["reg_param", "rank_ic_valid", "rank_ic_test", "best_epoch",
                "penalty_over_loss", "dev_from_prior", "effective_window"]
        lines.append(sweep_df[cols].round(5).to_string(index=False))
        v = sweep_df["rank_ic_valid"].values
        grid = sweep_df["reg_param"].values
        best = int(np.nanargmax(v))
        lines.append(f"\n    validation optimum at reg = {grid[best]:g} "
                     f"(grid {grid.min():g} .. {grid.max():g})")
        if best == 0:
            verdict = ("at the lower edge: any penalty reduces validation IC, so the "
                       "regulariser is not helping at this parameterisation")
        elif best == len(grid) - 1:
            verdict = ("at the upper edge: the grid is truncated, the strength is not "
                       "identified. Extend the grid before drawing a conclusion")
        else:
            verdict = "interior: the strength is identified"
        lines.append(f"    -> {verdict}")
        mono = np.all(np.diff(v[np.isfinite(v)]) <= 1e-9)
        lines.append(f"    validation IC monotone decreasing in strength: {mono}")

        t = sweep_df["rank_ic_test"].values
        if np.isfinite(t).any():
            bt = int(np.nanargmax(t))
            lines.append(f"    test-period optimum at reg = {grid[bt]:g} "
                         f"(diagnostic only, not used for selection)")
    lines.append("\n[3] reading")
    lines.append("    An interior optimum means the regularisation strength is identified.")
    lines.append("    An edge optimum means either the grid is too narrow or the objective")
    lines.append("    is monotone in the strength, in which case the reported 'best' value")
    lines.append("    says nothing about the right amount of flexibility.")
    return "\n".join(lines)

