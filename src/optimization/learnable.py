# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Learnable-parameter engine (README Step 2, methods D and E).

Engine only: returns data frames and weight vectors, writes nothing.

For the factor families whose definition is a linear combination of a base series
over its own lags, the hand-chosen window and decay become learnable lag weights
fitted by gradient descent. Three variants are supported:

    free      w = softmax(a), one parameter per lag              (method D)
    decay     w proportional to lambda^j, one learned lambda     (constrained D)
    free_reg  softmax weights + deviation and smoothness penalty (method E)

Every model warm-starts from the hand-chosen weights, so the baseline is the exact
starting point; the orientation is fixed on training, early stopping uses the
validation period, and the test period is evaluated once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.evaluator import Evaluator
from models.factor_layer import (LearnableFactor, effective_window,
                                 weight_entropy)
from models.weight_layers import (build_weight_layer, human_decay_weights,
                                  uniform_weights)
from optimization import param_families as pf
from training.trainer import Trainer


# ---------------------------------------------------------------------------
# Which families are linear in their lags, and what the human prior looks like
# ---------------------------------------------------------------------------
def specs() -> dict[str, dict]:
    """family -> base series, lookback window, human weights, human prior label."""
    s = {}
    # The prior must reproduce the registered factor exactly, so the warm start is
    # the same object as the baseline: `active` comes from the family's own baseline
    # window, and the extra lags in the longer lookback start at zero weight.
    for name, series, window, active, lam in (
        ("decay_ret", "ret", 60, 20, 0.90),
        ("decay_absret", "absret", 60, 20, 0.90),
        ("decay_amp", "amp", 60, 20, 0.90),
        ("decay_dlogvol", "dlog_vol", 60, 20, 0.90),
        ("decay_gap", "gap", 60, 20, 0.90),
        ("decay_body", "body", 20, 10, 0.80),
        ("decay_close_pos", "close_pos", 20, 10, 0.80),
    ):
        s[name] = {"series": series, "window": window, "prior_window": active,
                   "weights": human_decay_weights(window, active, lam),
                   "prior": f"decay {lam} over {active} lags"}
    for name, series, window, active in (
        ("body_mean", "body", 20, 5),
        ("upper_mean", "upper", 20, 5),
        ("lower_mean", "lower", 20, 5),
        ("close_pos_mean", "close_pos", 20, 5),
        ("gap_mean", "gap", 20, 5),
        ("intraday_mean", "intraday", 20, 5),
        ("rel_vol_mean", "rel_vol_5", 60, 20),
        ("up_ratio", "pos_ret", 20, 5),
    ):
        s[name] = {"series": series, "window": window,
                   "weights": uniform_weights(window, active),
                   "prior_window": active, "prior": f"uniform {active}"}
    return s


# Learning rates were fixed by a small pilot on two families: the free layer needs
# a small step, the single-parameter decay layer converges to the same solution for
# any lr in 0.05-0.5 and only gets there faster. Penalty weights are set a priori.
METHODS = {
    "free":     {"kind": "free", "reg_param": 0.0, "reg_smooth": 0.0, "lr": 0.01},
    "decay":    {"kind": "decay", "reg_param": 0.0, "reg_smooth": 0.0, "lr": 0.20},
    "free_reg": {"kind": "free", "reg_param": 1.0, "reg_smooth": 1.0, "lr": 0.01},
}


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def run_one(data, ev: Evaluator, family: str, spec: dict, method: str,
            epochs: int, seed: int, verbose: bool):
    """Train one (family, method) pair. Returns (row, weights, history) or None."""
    cfg = METHODS[method]
    series = data.series(spec["series"])
    w0 = spec["weights"]

    # human baseline via the same code the grid search uses
    fam = pf.by_name(family)
    base_factor = fam.compute(data.base, fam.baseline).values.astype(np.float32)
    base_rep = ev.report(base_factor)

    layer = build_weight_layer(cfg["kind"], spec["window"], init_weights=w0)
    model = LearnableFactor(series, spec["window"], layer, name=family)
    trainer = Trainer(model, ev, data.label_z(), data.period("train")["rows"],
                      n_dates=len(data.dates),
                      rows_valid=data.period("valid")["rows"],
                      lr=cfg["lr"], batch=128, epochs=epochs, patience=20,
                      eval_every=10,
                      reg_param=cfg["reg_param"], reg_smooth=cfg["reg_smooth"],
                      baseline_weights=w0.numpy(), seed=seed, verbose=verbose)
    fit = trainer.fit()
    if fit["best_epoch"] == 0:
        return None

    all_rows = np.arange(len(data.dates))
    factor = ev.expand(all_rows, model.factor_values(all_rows),
                       n_dates=len(data.dates))
    rep = ev.report(factor)

    w = model.weights_vector
    rec = {"family": family, "category": fam.category, "method": method,
           "series": spec["series"], "window": spec["window"], "prior": spec["prior"],
           "best_epoch": fit["best_epoch"], "epochs_run": fit["epochs_run"],
           "seconds": round(fit["seconds"], 1),
           "sign": rep["sign"], "base_sign": base_rep["sign"],
           "sign_changed": bool(np.sign(rep["sign"]) != np.sign(base_rep["sign"])),
           "weight_entropy": weight_entropy(w),
           "effective_window": effective_window(w),
           "human_effective_window": effective_window(w0.numpy()),
           "lambda_learned": (float(layer._lambda().detach())
                              if cfg["kind"] == "decay" else np.nan),
           "w_top3": ",".join(str(i) for i in np.argsort(-w)[:3])}
    rec.update(Evaluator.row("base_", base_rep))
    rec.update(Evaluator.row("best_", rep))
    for p in ("train", "valid", "test"):
        for m in ("ic", "icir", "t", "pos"):
            rec[f"delta_{m}_{p}"] = rec[f"best_{m}_{p}"] - rec[f"base_{m}_{p}"]
    return rec, w, fit["history"]


# ---------------------------------------------------------------------------
# All runs
# ---------------------------------------------------------------------------
def run(data, ev: Evaluator, families: list[str] | None = None,
        methods: list[str] | None = None, epochs: int = 200, seed: int = 0,
        verbose: bool = False) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[dict]]:
    """
    Train every requested (family, method) pair.

    Returns
        summary  one row per run, columns compatible with the other searches
        weights  {"<family>__<method>": weight vector}
        logs     per-epoch diagnostics
    """
    all_specs = specs()
    fams = families or list(all_specs)
    mets = methods or list(METHODS)

    records, weights, logs = [], {}, []
    n = len(fams)
    for i, family in enumerate(fams, 1):
        spec = all_specs[family]
        for method in mets:
            out = run_one(data, ev, family, spec, method, epochs, seed, verbose)
            if out is None:
                print(f"  [{i:2d}/{n}] {family:<18s} {method:<9s} no improvement")
                continue
            rec, w, hist = out
            records.append(rec)
            weights[f"{family}__{method}"] = w
            for h in hist:
                logs.append({"family": family, "method": method, **h})
            print(f"  [{i:2d}/{n}] {family:<18s} {method:<9s} "
                  f"valid {rec['base_ic_valid']:+.4f} -> {rec['best_ic_valid']:+.4f} | "
                  f"test {rec['base_ic_test']:+.4f} -> {rec['best_ic_test']:+.4f} | "
                  f"eff.win {rec['human_effective_window']}->{rec['effective_window']}")
    return pd.DataFrame(records), weights, logs

