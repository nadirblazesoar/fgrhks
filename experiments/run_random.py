# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Experiment: random-search parameter optimisation (README Step 2, method C).

    python experiments/run_random.py
    python experiments/run_random.py --mode discrete --reps 2
    python experiments/run_random.py --families decay_ret --budget 20

Writes (results/optimization/random/)
    all_candidates.csv     one row per (family, repetition, draw)
    summary.csv            per family: original vs mean over repetitions
    selected_params.json   the parameters to carry forward
"""
from __future__ import annotations

import argparse
import time

from harness import ResultStore, footer, header, record_run

from optimization import context, random as random_search

CATEGORY = "optimization/random"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--mode", choices=["continuous", "discrete"], default="continuous")
    ap.add_argument("--budget", default="same",
                    help="'same' (= each family's grid size) or an integer")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--objective", choices=["icir", "ic"], default="icir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = header("run_random", mode=args.mode, budget=args.budget,
                reps=args.reps, objective=args.objective)
    ctx = context.load_context()
    families = context.resolve_families(args.families)

    cand, summ, selected = random_search.run(
        ctx, families, mode=args.mode, budget=args.budget,
        reps=args.reps, objective=args.objective, seed=args.seed)

    if not args.dry_run and not summ.empty:
        store = ResultStore(CATEGORY)
        store.table(cand, "all_candidates.csv")
        store.table(summ, "summary.csv")
        store.json(selected, "selected_params.json")
        record_run("run_random", vars(args), store.outputs, seconds=time.time() - t0)

    if not summ.empty:
        print(f"\nimproved on validation {(summ['delta_icir_valid'] > 0).sum()}/{len(summ)}"
              f" | median {summ['delta_icir_valid'].median():+.4f}"
              f" || improved on test {(summ['delta_icir_test'] > 0).sum()}/{len(summ)}"
              f" | median {summ['delta_icir_test'].median():+.4f}"
              f" | sign flips {int(summ['sign_changed'].sum())}")
    footer(t0)


if __name__ == "__main__":
    main()

