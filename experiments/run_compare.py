# free signals: https://194-242-56-10.sslip.io/m/gh
"""
Experiment: compare the parameter-search methods and diagnose the searches.

Reads whatever exists under results/optimization/ and never re-runs a search, so
it can be refreshed at any time.

    python experiments/run_compare.py

Writes (results/optimization/compare/)
    compare_methods.csv    per (family, method): baseline and deltas on all periods
    compare_methods.txt    aggregate views and the head-to-head table
    grid_vs_random.csv     the two traditional searches, side by side
    diagnose_grid.txt      coverage, sign flips, boundary hits, degradations
    diagnose_random.txt
    diagnose_learnable.txt
"""
from __future__ import annotations

import argparse
import time

from harness import ResultStore, footer, header, record_run

from optimization import compare as cmp
from optimization import diagnose as dg

CATEGORY = "optimization/compare"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnose", nargs="*", default=["grid", "random", "learnable"],
                    help="search directories to diagnose")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = header("run_compare", diagnose=args.diagnose)
    df = cmp.load_summaries()
    rows, text = cmp.compare(df)
    piv, two_way = cmp.grid_vs_random(df)

    print(text)
    print(two_way)

    if args.dry_run:
        footer(t0)
        return

    store = ResultStore(CATEGORY)
    store.table(rows, "compare_methods.csv", index=False)
    store.text(text + "\n" + two_way, "compare_methods.txt")
    if not piv.empty:
        store.table(piv, "grid_vs_random.csv", index=False)
    for kind in args.diagnose:
        report = dg.diagnose(kind)
        store.text(report, f"diagnose_{kind}.txt")
    record_run("run_compare", vars(args), store.outputs, seconds=time.time() - t0)
    footer(t0)


if __name__ == "__main__":
    main()

