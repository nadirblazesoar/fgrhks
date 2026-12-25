"""
Experiment: preprocess the raw panel and split it into model-ready samples.

Wraps src/data/preprocessing.py so the whole pipeline runs from experiments/.

    python experiments/run_preprocess.py

Writes (results/dataset/)
    split_summary.csv   dates, observations and coverage per period
    data_summary.csv    panel size, features, labels and masks
The canonical artifact stays at data/processed/model_data.pkl.
"""
from __future__ import annotations

import argparse
import time
import sys

import pandas as pd

from harness import PROJECT, ResultStore, footer, header, record_run

sys.path.insert(0, str(PROJECT / "src"))

from data import preprocessing as pre          # noqa: E402

CATEGORY = "dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true",
                    help="rebuild even if data/processed/model_data.pkl exists")
    args = ap.parse_args()

    t0 = header("run_preprocess", rebuild=args.rebuild)
    data = pre.build()

    meta = data["meta"]
    split_summary = pd.DataFrame(meta["counts"]).T.reset_index().rename(
        columns={"index": "period"})
    split_summary.insert(0, "period", split_summary.pop("period"))
    data_summary = pd.DataFrame([
        ("n_stocks", meta["n_stocks"]),
        ("n_dates", meta["n_dates"]),
        ("start", meta["start"]),
        ("end", meta["end"]),
        ("label_horizon", meta["label_horizon"]),
        ("purge_days", meta["purge_days"]),
        ("dropped_stocks", ", ".join(meta["dropped_stocks"])),
        ("n_features", len(meta["feature_names"])),
        ("features", ", ".join(meta["feature_names"])),
        ("labels", ", ".join(meta["label_names"])),
        ("masks", ", ".join(meta["mask_names"])),
    ], columns=["item", "value"])

    store = ResultStore(CATEGORY)
    store.table(split_summary, "split_summary.csv")
    store.table(data_summary, "data_summary.csv")
    store.json(meta["split_def"], "split_definition.json")
    record_run("run_preprocess", vars(args), store.outputs, seconds=time.time() - t0)
    print("\n" + split_summary.to_string(index=False))
    footer(t0)


if __name__ == "__main__":
    main()

