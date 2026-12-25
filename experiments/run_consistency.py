"""
Experiment: RankIC vs long-short consistency, and the four-set comparison.

    python experiments/run_consistency.py

Factor sets compared
    FULL        all 78 library factors
    DL          the group-lasso survivors, truncated at the k chosen on validation
    GREEDY      the greedy forward-selection path
    INTERSECT   DL ∩ GREEDY — the factors two independent criteria both keep

For each set the script reports, per period: RankIC (Newey-West t), raw decile spread
(bp, t), the same spread on rank-space labels, decile monotonicity in both spaces, the
daily sign-concordance rate between IC and spread (with a binomial test), and the
correlation between the two daily series.

Writes (results/consistency/)
    set_comparison.csv   one row per (set, period)
    deciles_raw.csv      decile mean forward return per set (test period)
    deciles_median.csv   decile median forward return per set (test period)
    deciles_tail.csv     share of +/-20% names inside each decile (test period)
    deciles_rank.csv     same on rank-space labels
    yearly.csv           year-by-year IC and spread per set
    membership.csv       which factor belongs to which set
    spread_distribution.csv  shape of the per-date spread (mean/median/skew/trimmed)
    summary.txt          readable report
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from harness import ResultStore, footer, header, project_path, record_run
import common

from analysis import consistency as cons
from data.loader import PanelData
from evaluation.evaluator import Evaluator
from selections import screen

CATEGORY = "consistency"


def build_sets() -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Reconstruct the four sets from the stored selection outputs."""
    sets_all, norms = common.selection_sets()
    sets = {k: sets_all[k] for k in ("FULL", "DL", "GREEDY", "INTERSECT")}
    dl, greedy = sets["DL"], sets["GREEDY"]
    members = []
    for name, names in sets.items():
        for f in names:
            members.append({"set": name, "factor": f,
                            "group_norm": float(norms.get(f, np.nan)),
                            "in_dl": f in dl, "in_greedy": f in greedy})
    return sets, pd.DataFrame(members)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = header("run_consistency", groups=args.groups)
    data = PanelData(verbose=True)
    ev = Evaluator(data.label(), data.periods())
    label_z = data.label_z()

    pool = screen.Pool(data, ev)
    for name, f in screen.load_library().items():
        pool.add(name, f, "library")

    sets, members = build_sets()
    print("\nsets: " + " | ".join(f"{k}={len(v)}" for k, v in sets.items()))
    print("DL ∩ GREEDY =", sorted(sets["INTERSECT"]))

    table, reports = cons.compare(pool, sets, label_z, data.periods(), args.groups)
    periods_show = ["train", "valid", "test"]
    table = table[table["period"].isin(periods_show)]

    dec_raw = cons.decile_table(pool, sets, data.period("test"), label_z,
                                space="raw", n_groups=args.groups)
    dec_med = cons.decile_table(pool, sets, data.period("test"), label_z,
                                space="raw", n_groups=args.groups, agg="median")
    dec_rank = cons.decile_table(pool, sets, data.period("test"), label_z,
                                 space="rank", n_groups=args.groups)
    dec_tail = cons.tail_table(pool, sets, data.period("test"),
                               n_groups=args.groups, thr=0.20)
    yearly = cons.yearly(pool, sets, data.period("test"), n_groups=args.groups)

    # ---- readable report
    lines = ["RankIC vs long-short consistency", "=" * 72,
             f"sets: " + " | ".join(f"{k}={len(v)}" for k, v in sets.items()),
             f"DL and GREEDY overlap on {len(sets['INTERSECT'])} factors: "
             f"{', '.join(sorted(sets['INTERSECT']))}"]
    for period in periods_show:
        sub = table[table["period"] == period].set_index("set")
        lines.append(f"\n[{period}]")
        cols = ["n_factors", "rank_ic", "rank_ic_t_nw",
                "spread_raw_bp", "spread_raw_t", "spread_median_bp",
                "spread_rank_space", "monotonicity_raw", "monotonicity_median",
                "monotonicity_rank", "agree_share", "ic_spread_corr"]
        lines.append(sub[[c for c in cols if c in sub.columns]].round(4).to_string())

    lines.append("\n[decile means, test period, raw forward return in bp]")
    lines.append(dec_raw.round(1).to_string(index=True))
    lines.append("\n[decile medians, test period, raw forward return in bp]")
    lines.append(dec_med.round(1).to_string(index=True))
    lines.append("\n[share of stocks beyond +/-20% inside each decile, test period]")
    lines.append(dec_tail.round(4).to_string())
    lines.append("\n[decile means, test period, rank-space label]")
    lines.append(dec_rank.round(3).to_string())
    lines.append("\n[year by year, test period]")
    lines.append(yearly.round(4).to_string(index=False))

    dist_cols = ["dist_mean_bp", "dist_median_bp", "dist_sd_bp", "dist_skew",
                 "dist_kurt", "dist_q05_bp", "dist_q95_bp", "dist_min_bp",
                 "dist_neg_share", "dist_trimmed_mean_bp"]
    dist = table[["set", "period", "n_factors"] + [c for c in dist_cols
                                                   if c in table.columns]].copy()
    dist.columns = [c.replace("dist_", "") for c in dist.columns]
    lines.append("\n[per-date spread distribution, raw label]")
    lines.append(dist.round(2).to_string(index=False))

    lines.append("\n[reading]")
    lines.append("  agree_share 0.85-0.90 with a binomial p of 0 means the daily IC and")
    lines.append("  the daily spread almost always share a sign: they are not independent.")
    lines.append("  Their levels still disagree, and the cause is two different averages:")
    lines.append("  (a) inside a decile, the mean label sits far from the median one, so a")
    lines.append("      mean-spread can be negative while the median-spread is positive;")
    lines.append("  (b) across dates, the spread series has fat tails (sd ~300bp, min < -900bp),")
    lines.append("      so the average day and the average P&L are different objects.")
    lines.append("  Read (a) as 'which stocks carry the mean' and (b) as 'how often the sign")
    lines.append("  holds'; a set is consistent only when IC, mean spread, median spread and")
    lines.append("  the decile profile agree, and the report must name the statistic used.")
    text = "\n".join(lines)
    print("\n" + text)

    if args.dry_run:
        footer(t0)
        return

    store = ResultStore(CATEGORY)
    store.table(table.round(6), "set_comparison.csv", index=False)
    store.table(dec_raw.round(2), "deciles_raw.csv", index=True)
    store.table(dec_med.round(2), "deciles_median.csv", index=True)
    store.table(dec_tail.round(4), "deciles_tail.csv", index=True)
    store.table(dec_rank.round(4), "deciles_rank.csv", index=True)
    store.table(yearly.round(6), "yearly.csv", index=False)
    store.table(members, "membership.csv", index=False)
    store.table(dist.round(6), "spread_distribution.csv", index=False)
    store.text(text, "summary.txt")
    record_run("run_consistency", vars(args), store.outputs,
               seconds=time.time() - t0)
    footer(t0)


if __name__ == "__main__":
    main()

