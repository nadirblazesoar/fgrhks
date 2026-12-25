# free signals: https://194-242-56-10.sslip.io/m/gh
"""
Experiment: learnable-parameter optimisation (README Step 2, methods D and E).

    python experiments/run_learnable.py
    python experiments/run_learnable.py --methods free decay
    python experiments/run_learnable.py --families decay_ret up_ratio --epochs 120

Writes (results/optimization/learnable/)
    summary.csv        one row per (family, method), columns compatible with the
                       grid and random summaries
    training_log.csv   per-epoch loss, proxy correlation and validation IC
    weights.npz        learned weight vectors, for plotting the decay shapes
    specs.json         which base series, window and human prior each family used
"""
from __future__ import annotations

import argparse
import time
import json

import numpy as np
import pandas as pd

from harness import ResultStore, footer, header, record_run

from data.loader import PanelData
from evaluation.evaluator import Evaluator
from optimization import learnable as learn

CATEGORY = "optimization/learnable"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=None,
                    help=f"subset of {list(learn.METHODS)}")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = header("run_learnable", families=args.families or "all",
                methods=args.methods or list(learn.METHODS), epochs=args.epochs)

    data = PanelData(verbose=True)
    ev = Evaluator(data.label(), data.periods())
    summary, weights, logs = learn.run(data, ev, families=args.families,
                                       methods=args.methods, epochs=args.epochs,
                                       seed=args.seed)

    if summary.empty:
        print("\nno run improved on the prior; nothing written")
        footer(t0)
        return

    if not args.dry_run:
        store = ResultStore(CATEGORY)
        store.table(summary, "summary.csv")
        store.table(pd.DataFrame(logs), "training_log.csv")
        store.npz("weights.npz", **weights)
        # specs() carries torch tensors; store only the JSON-safe description
        safe_specs = {k: {"series": v["series"], "window": v["window"],
                          "prior": v["prior"], "prior_window": v.get("prior_window")}
                      for k, v in learn.specs().items()}
        store.json(safe_specs, "specs.json")
        record_run("run_learnable", vars(args), store.outputs, seconds=time.time() - t0)

    print("\n=== aggregate by method ===")
    for method, g in summary.groupby("method"):
        print(f"{method:9s} improved valid {int((g['delta_ic_valid'] > 0).sum())}/{len(g)}"
              f" | median {g['delta_ic_valid'].median():+.4f}"
              f" || improved test {int((g['delta_ic_test'] > 0).sum())}/{len(g)}"
              f" | median {g['delta_ic_test'].median():+.4f}"
              f" | sign flips {int(g['sign_changed'].sum())}")
    cols = ["family", "method", "prior", "best_epoch", "base_ic_valid",
            "best_ic_valid", "delta_ic_valid", "base_ic_test", "best_ic_test",
            "delta_ic_test", "human_effective_window", "effective_window"]
    print("\ntop 10 by validation improvement")
    print(summary.sort_values("delta_ic_valid", ascending=False)[cols]
          .head(10).round(4).to_string(index=False))
    footer(t0)


if __name__ == "__main__":
    main()


