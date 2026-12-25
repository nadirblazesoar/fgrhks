"""
Experiment: how much parameter flexibility pays off?

    python experiments/run_dof.py
    python experiments/run_dof.py --families decay_ret up_ratio --epochs 150

Sweeps the number of free parameters of the lag-weight layer: 1 (decay), 2, 3, 5, 9,
17, 33 (piecewise-linear knots) and the full per-lag layer, always warm started from
the hand-chosen weights, and reports train/validation/test IC and RankIC, the learned
weight entropy and the effective window.

Writes (results/optimization/dof/)
    sweep.csv     one row per (family, setting)
    summary.txt   readable report with the inflection point per family
"""
from __future__ import annotations

import argparse
import time

from harness import ResultStore, footer, header, record_run

from data.loader import PanelData
from evaluation.evaluator import Evaluator
from optimization import dof as dof_mod

CATEGORY = "optimization/dof"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = header("run_dof", families=args.families or "all", epochs=args.epochs)
    data = PanelData(verbose=True)
    ev = Evaluator(data.label(), data.periods())

    df, text = dof_mod.run(data, ev, families=args.families,
                           epochs=args.epochs, seed=args.seed)
    print("\n" + text)

    if args.dry_run:
        footer(t0)
        return
    store = ResultStore(CATEGORY)
    store.table(df, "sweep.csv", index=False)
    store.text(text, "summary.txt")
    record_run("run_dof", vars(args), store.outputs, seconds=time.time() - t0)
    footer(t0)


if __name__ == "__main__":
    main()
