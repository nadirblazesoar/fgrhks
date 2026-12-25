# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Experiment: does de-duplication and screening beat parameter optimisation?

    python experiments/run_selection.py
    python experiments/run_selection.py --dedup-threshold 0.80

Builds the factor sets of src/selections/screen.py, turns each into one composite score
and compares them on validation and test.

Writes (results/selections/)
    comparison.csv            composite statistics per factor set
    factor_stats_train.csv    training-period statistics of the full library
    dedup_clusters.csv        cluster assignment and the chosen representative
    filter_decisions.csv      which rule removed which factor
    greedy_path.csv           greedy forward-selection order and marginal IC
    summary.txt               readable report
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from harness import ResultStore, footer, header, record_run

from data.loader import PanelData
from evaluation.evaluator import Evaluator
from selections import screen

CATEGORY = "selections"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dedup-threshold", type=float, default=None,
                    help="override the |rho| threshold (default 0.85)")
    ap.add_argument("--fdr-q", type=float, default=None, help="override the BH level")
    ap.add_argument("--no-dl", action="store_true",
                    help="skip the AutoEncoder and group-lasso branch")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dedup_threshold is not None:
        screen.DEDUP_THRESHOLD = args.dedup_threshold
    if args.fdr_q is not None:
        screen.FDR_Q = args.fdr_q

    t0 = header("run_selection", dedup_threshold=screen.DEDUP_THRESHOLD,
                fdr_q=screen.FDR_Q)
    data = PanelData(verbose=True)
    ev = Evaluator(data.label(), data.periods())

    out = screen.run(data, ev, verbose=True, use_dl=not args.no_dl)
    text = screen.summarise(out)
    print("\n" + text)

    if args.dry_run:
        footer(t0)
        return

    sa = out["selection_all"]
    clusters = sa["dedup"]["clusters"].to_frame()
    clusters["representative"] = [
        sa["dedup"]["reps"].get(int(c)) for c in clusters["cluster"]]
    decisions = pd.DataFrame({
        "p_value": sa["filter"]["p_values"],
        "kept": sa["filter"]["p_values"].index.isin(sa["filter"]["kept"]),
        "drop_reason": pd.Series(sa["filter"]["dropped_reasons"]),
    })
    greedy = pd.DataFrame(out["greedy"]["path"])

    store = ResultStore(CATEGORY)
    store.table(out["table"].round(6), "comparison.csv", index=True)
    store.table(sa["stats"].round(6), "factor_stats_train.csv", index=True)
    store.table(clusters, "dedup_clusters.csv", index=True)
    store.table(decisions.round(6), "filter_decisions.csv", index=True)
    if not greedy.empty:
        store.table(greedy.round(6), "greedy_path.csv", index=False)
    store.text(text, "summary.txt")
    if out.get("dl"):
        info = out["dl"]["info"]
        store.table(info["group_norms"].to_frame("group_norm"),
                    "dl_group_norms.csv", index=True)
        store.table(info["k_curve"].round(6), "dl_k_curve.csv", index=False)
        store.table(pd.DataFrame({"cluster_ae": info["clusters_ae"]}),
                    "dl_ae_clusters.csv", index=True)
    record_run("run_selection", vars(args), store.outputs,
               seconds=time.time() - t0)
    footer(t0)


if __name__ == "__main__":
    main()

