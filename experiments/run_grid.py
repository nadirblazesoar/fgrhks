# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""
Experiment: grid-search parameter optimisation (README Step 2, method B).

    python experiments/run_grid.py
    python experiments/run_grid.py --families decay_ret pv_corr
    python experiments/run_grid.py --objective ic --dry-run

Writes (results/optimization/grid/)
    all_candidates.csv     one row per (family, parameter combination)
    summary.csv            one row per family, original vs selected
    selected_params.json   the parameters to carry forward
"""
from __future__ import annotations

import argparse
import time

from harness import ResultStore, footer, header, record_run

from optimization import context, grid

CATEGORY = "optimization/grid"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--objective", choices=["icir", "ic"], default="icir")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = header("run_grid", families=args.families or "all", objective=args.objective)
    ctx = context.load_context()
    families = context.resolve_families(args.families)
    print(f"families {len(families)} | combinations {sum(f.n_combos for f in families)}\n")

    cand, summ, selected = grid.run(ctx, families, args.objective)

    if not args.dry_run and not summ.empty:
        store = ResultStore(CATEGORY)
        store.table(cand, "all_candidates.csv")
        store.table(summ, "summary.csv")
        store.json(selected, "selected_params.json")
        record_run("run_grid", vars(args), store.outputs, seconds=time.time() - t0)

    if not summ.empty:
        cols = ["family", "category", "base_icir_valid", "best_icir_valid",
                "delta_icir_valid", "base_icir_test", "best_icir_test",
                "delta_icir_test", "baseline_pct_valid"]
        print("\ntop 10 by validation improvement")
        print(summ[[c for c in cols if c in summ.columns]].head(10)
              .round(4).to_string(index=False))
        print(f"\nimproved on validation {(summ['delta_icir_valid'] > 0).sum()}/{len(summ)}"
              f" | median {summ['delta_icir_valid'].median():+.4f}"
              f" || improved on test {(summ['delta_icir_test'] > 0).sum()}/{len(summ)}"
              f" | median {summ['delta_icir_test'].median():+.4f}")
    footer(t0)


if __name__ == "__main__":
    main()

