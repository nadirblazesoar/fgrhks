# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""
Experiment: build the hand-crafted factor library.

    python experiments/run_build_factors.py            # build + save
    python experiments/run_build_factors.py --ic       # also print a RankIC screen

Writes
    data/processed/factors.npz          the library, (n_factors, n_dates, n_stocks)
    data/processed/factors_meta.csv     factor definitions
    results/factors/                    quality table, meta copy, optional IC screen
"""
from __future__ import annotations

import argparse
import time

from harness import ResultStore, footer, header, project_path, record_run

import sys
sys.path.insert(0, str(project_path("src")))

from factors import build as build_mod          # noqa: E402

CATEGORY = "factors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic", action="store_true", help="print a RankIC screen")
    ap.add_argument("--only", nargs="*", default=None,
                    help="categories to build, e.g. --only A E")
    ap.add_argument("--dry-run", action="store_true",
                    help="compute without writing the artifacts")
    args = ap.parse_args()

    t0 = header("run_build_factors", only=args.only, dry_run=args.dry_run)
    X, names, issues = build_mod.build(args.only, save=not args.dry_run)

    store = ResultStore(CATEGORY)
    quality = (build_mod.metadata()
               .assign(nan_rate=[issues[n]["nan_rate"] for n in build_mod.metadata()["name"]],
                       cs_std=[issues[n]["cs_std"] for n in build_mod.metadata()["name"]],
                       dead_days=[issues[n]["dead_days"] for n in build_mod.metadata()["name"]])
               .round({"nan_rate": 4, "cs_std": 6, "dead_days": 4}))

    if args.ic:
        screen = build_mod.screen(X, names)
        if not args.dry_run and not screen.empty:
            store.table(screen, "rank_ic_screen_train.csv", index=False)
    if not args.dry_run:
        store.table(quality, "factor_quality.csv", index=False)
        record_run("run_build_factors", vars(args), store.outputs, seconds=time.time() - t0)
    footer(t0)


if __name__ == "__main__":
    main()

