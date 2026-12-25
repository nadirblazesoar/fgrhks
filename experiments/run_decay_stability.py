# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Experiment: is the learned decay stable across market regimes?

    python experiments/run_decay_stability.py
    python experiments/run_decay_stability.py --families decay_ret --step 0.05

Refits the decay parameter on rolling 3-year train / 1-year validation windows and
records: lambda* per fold, its spread, whether it sits on a bound, validation IC and
RankIC against the human lambda = 0.90, and whether lambda* transfers to the next year.

Writes (results/optimization/decay_stability/)
    windows.csv          lambda* and metrics per (family, fold)
    transfer.csv         lambda* from fold k applied to fold k+1
    summary.txt          readable report
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from harness import ResultStore, footer, header, record_run

from data.loader import PanelData
from evaluation.evaluator import Evaluator
from optimization import decay_stability as ds

CATEGORY = "optimization/decay_stability"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--step", type=float, default=0.025, help="lambda grid step")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    grid = tuple(np.round(np.arange(0.30, 1.0, args.step), 4))
    t0 = header("run_decay_stability", families=args.families or "all",
                grid_step=args.step, grid_size=len(grid))

    data = PanelData(verbose=True)
    df, transfer, text = ds.run(data, families=args.families, lambdas=grid)
    print(text)

    if args.dry_run:
        footer(t0)
        return
    store = ResultStore(CATEGORY)
    store.table(df, "windows.csv", index=False)
    if not transfer.empty:
        store.table(transfer, "transfer.csv", index=False)
    store.text(text, "summary.txt")
    record_run("run_decay_stability", vars(args), store.outputs,
               seconds=time.time() - t0)
    footer(t0)


if __name__ == "__main__":
    main()
