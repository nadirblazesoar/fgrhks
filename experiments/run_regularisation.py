# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Experiment: is the regularisation logic sound?

    python experiments/run_regularisation.py
    python experiments/run_regularisation.py --families decay_ret --reg-max 10000

Two parts:
  * **audit** — at the default penalty strength, how large is the penalty relative to
    the correlation term it competes with? A penalty that dwarfs the objective freezes
    the model at the prior, and the near-zero gains are then a scaling artefact, not a
    statement about flexibility.
  * **sweep** — train at a grid of penalty strengths and locate the validation optimum.
    Interior means the strength is identified; at the upper edge means the grid is
    truncated; at zero means regularisation only hurts.

Writes (results/optimization/regularisation/)
    audit.csv      loss decomposition at the default strength
    sweep.csv      validation and test IC per penalty strength
    summary.txt    verdict
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from harness import ResultStore, footer, header, record_run

from data.loader import PanelData
from evaluation.evaluator import Evaluator
from optimization import regularisation as reg

CATEGORY = "optimization/regularisation"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=None,
                    help="families for the audit (default: three representative ones)")
    ap.add_argument("--sweep-family", default="decay_ret")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--reg-max", type=float, default=1000.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    grid = tuple(float(v) for v in np.unique(
        np.concatenate([[0.0], np.logspace(-3, np.log10(args.reg_max), 8)])))
    t0 = header("run_regularisation", sweep_family=args.sweep_family,
                reg_grid=list(np.round(grid, 3)), epochs=args.epochs)

    data = PanelData(verbose=True)
    ev = Evaluator(data.label(), data.periods())

    print("\n[audit]")
    audit_df = reg.audit(data, ev, families=args.families, epochs=args.epochs)
    print(audit_df.round(4).to_string(index=False))

    print(f"\n[sweep] {args.sweep_family}")
    sweep_df = reg.sweep(data, ev, args.sweep_family, grid=grid, epochs=args.epochs)
    print(sweep_df.round(4).to_string(index=False))

    text = reg.summarise(audit_df, sweep_df)
    print("\n" + text)

    if not args.dry_run:
        store = ResultStore(CATEGORY)
        store.table(audit_df, "audit.csv", index=False)
        store.table(sweep_df, "sweep.csv", index=False)
        store.text(text, "summary.txt")
        record_run("run_regularisation", vars(args), store.outputs,
                   seconds=time.time() - t0)
    footer(t0)


if __name__ == "__main__":
    main()
