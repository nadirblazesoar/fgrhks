# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""
Degrees-of-freedom sweep (second follow-up experiment).

Question
    The learnable-parameter experiment compared one parameter (decay), sixty
    parameters (free) and free plus a penalty. That is too coarse to say *where*
    flexibility stops paying for itself. This module sweeps a continuous dial:

        decay        1 parameter  (lambda)
        knots = 2,3,5,9,17,33    piecewise-linear log-weights, k free parameters
        free        60 parameters (one per lag)

For every setting it reports training, validation and test IC and RankIC, plus how
concentrated the learned weights became (entropy, effective window). The inflection
point is where the validation criterion peaks and the test criterion starts to fall
away — the standard signature of the flexibility budget being exceeded.

All settings warm start from the hand-chosen weights, so the comparison is about
added flexibility, not about different starting points.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.evaluator import Evaluator
from models.factor_layer import LearnableFactor, effective_window, weight_entropy
from models.weight_layers import build_weight_layer
from optimization import param_families as pf
from optimization.learnable import specs
from training.trainer import Trainer

# (label, weight kind, knots, nominal number of free parameters)
SETTINGS = [
    ("decay", "decay", None, 1),
    ("knots_2", "knots", 2, 2),
    ("knots_3", "knots", 3, 3),
    ("knots_5", "knots", 5, 5),
    ("knots_9", "knots", 9, 9),
    ("knots_17", "knots", 17, 17),
    ("knots_33", "knots", 33, 33),
    ("free", "free", None, None),        # n_free filled from the window length
]

LEARNING_RATE = {"decay": 0.20, "free": 0.01}     # knots use the free-layer rate


def _build(spec: dict, kind: str, knots: int | None):
    kwargs = {"knots": knots} if kind == "knots" else {}
    layer = build_weight_layer(kind, spec["window"], init_weights=spec["weights"],
                               **kwargs)
    return layer


def run_one(data, ev, family: str, spec: dict, label: str, kind: str,
            knots: int | None, n_free: int | None, epochs: int,
            seed: int) -> dict | None:
    layer = _build(spec, kind, knots)
    model = LearnableFactor(data.series(spec["series"]), spec["window"], layer,
                            name=family)
    lr = LEARNING_RATE.get(kind, LEARNING_RATE["free"])
    trainer = Trainer(model, ev, data.label_z(), data.period("train")["rows"],
                      n_dates=len(data.dates),
                      rows_valid=data.period("valid")["rows"],
                      lr=lr, batch=128, epochs=epochs, patience=20, eval_every=10,
                      baseline_weights=spec["weights"].numpy(), seed=seed)
    fit = trainer.fit()
    if fit["best_epoch"] == 0:
        return None

    rows = np.arange(len(data.dates))
    factor = ev.expand(rows, model.factor_values(rows), n_dates=len(data.dates))
    rec = {"family": family, "setting": label,
           "free_params": n_free if n_free is not None else spec["window"],
           "best_epoch": fit["best_epoch"], "seconds": round(fit["seconds"], 1)}
    rec.update(ev.aligned_both(factor))
    w = model.weights_vector
    rec["entropy"] = weight_entropy(w)
    rec["effective_window"] = effective_window(w)
    rec["human_effective_window"] = effective_window(spec["weights"].numpy())
    return rec


def baseline_row(data, ev, family: str, spec: dict) -> dict:
    """The hand-chosen parameters, as the reference every setting is compared to."""
    fam = pf.by_name(family)
    factor = fam.compute(data.base, fam.baseline).values.astype(np.float32)
    rec = {"family": family, "setting": "human", "free_params": 0,
           "best_epoch": np.nan, "seconds": 0.0}
    rec.update(ev.aligned_both(factor))
    w0 = spec["weights"].numpy()
    rec["entropy"] = weight_entropy(w0)
    rec["effective_window"] = effective_window(w0)
    rec["human_effective_window"] = effective_window(w0)
    return rec


def run(data, ev, families: list[str] | None = None, epochs: int = 200,
        seed: int = 0) -> tuple[pd.DataFrame, str]:
    all_specs = specs()
    fams = families or ["decay_ret", "decay_amp", "rel_vol_mean"]
    rows = []
    for i, family in enumerate(fams, 1):
        spec = all_specs[family]
        base = baseline_row(data, ev, family, spec)
        rows.append(base)
        for label, kind, knots, n_free in SETTINGS:
            out = run_one(data, ev, family, spec, label, kind, knots, n_free,
                          epochs, seed)
            if out is None:
                print(f"  [{i}/{len(fams)}] {family:<14s} {label:<9s} no improvement")
                continue
            out["delta_rank_ic_valid"] = out["rank_ic_valid"] - base["rank_ic_valid"]
            out["delta_rank_ic_test"] = out["rank_ic_test"] - base["rank_ic_test"]
            rows.append(out)
            print(f"  [{i}/{len(fams)}] {family:<14s} {label:<9s} "
                  f"free={out['free_params']:3d} valid {base['rank_ic_valid']:+.4f}"
                  f"->{out['rank_ic_valid']:+.4f} test {base['rank_ic_test']:+.4f}"
                  f"->{out['rank_ic_test']:+.4f} eff.win {out['effective_window']:3d}")
    df = pd.DataFrame(rows)
    return df, summarise(df)


def summarise(df: pd.DataFrame) -> str:
    lines = ["degrees of freedom sweep", "=" * 60]
    for family, g in df.groupby("family"):
        g = g.sort_values("free_params")
        lines.append(f"\n{family}")
        cols = ["setting", "free_params", "rank_ic_train", "rank_ic_valid",
                "rank_ic_test", "ic_valid", "entropy", "effective_window"]
        lines.append(g[cols].round(4).to_string(index=False))

        learn = g[g["setting"] != "human"]
        hum = g[g["setting"] == "human"].iloc[0]
        if learn.empty:
            continue
        best_v = learn.loc[learn["rank_ic_valid"].idxmax()]
        best_t = learn.loc[learn["rank_ic_test"].idxmax()]
        lines.append(f"  best validation setting: {best_v['setting']} "
                     f"({int(best_v['free_params'])} params, "
                     f"rank IC {best_v['rank_ic_valid']:+.4f})")
        lines.append(f"  best test setting      : {best_t['setting']} "
                     f"({int(best_t['free_params'])} params, "
                     f"rank IC {best_t['rank_ic_test']:+.4f})")
        inf = learn[learn["rank_ic_valid"] > hum["rank_ic_valid"]]
        lines.append(f"  settings beating the human prior on validation: "
                     f"{len(inf)} / {len(learn)}"
                     + (f" (smallest: {inf.iloc[0]['setting']}, "
                        f"largest: {inf.iloc[-1]['setting']})" if len(inf) else ""))
        neg = learn[learn["rank_ic_test"] > hum["rank_ic_test"]]
        lines.append(f"  settings beating the human prior on test     : "
                     f"{len(neg)} / {len(learn)}")
    lines.append("\nreading: the inflection point is where validation keeps improving while "
                 "test turns down; that gap measures how much flexibility the sample "
                 "can actually support.")
    return "\n".join(lines)

