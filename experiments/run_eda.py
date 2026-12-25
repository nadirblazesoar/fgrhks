"""
Experiment: exploratory analysis (figures + summary tables).

Delegates to notebooks/eda.py so the analysis stays in one place; this entry point
exists so the whole project can be run from experiments/ in a fixed order.

    python experiments/run_eda.py

Writes
    results/figures/fig1..fig6 (.pdf and .png)
    results/tables/{data_summary,summary_stats}.csv
    reports/EDA_notes.md
"""
from __future__ import annotations

import argparse
import time
import runpy

from harness import ResultStore, footer, header, project_path, record_run

CATEGORY = "figures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", action="store_true", help="run without storing a record")
    args = ap.parse_args()

    t0 = header("run_eda")
    script = project_path("notebooks", "eda.py")
    runpy.run_path(str(script), run_name="__main__")

    if not args.skip:
        store = ResultStore(CATEGORY)
        figs = sorted(project_path("results", "figures").glob("*.png"))
        store.outputs.extend(str(p.relative_to(project_path())) for p in figs)
        record_run("run_eda", vars(args),
                   [str(p.relative_to(project_path())) for p in figs])
    footer(t0)


if __name__ == "__main__":
    main()

