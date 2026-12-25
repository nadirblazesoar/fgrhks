# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""
Experiment: three weighting rules on the selected factor sets, and what a ranking earns.

    python experiments/run_combine.py

Design
    Two selected sets (DL 11 from the group-lasso, GREEDY 9 from forward selection) and
    three scoring rules each:
        EW    equal weights, the selection-route baseline
        ICW   weights proportional to the member's training RankIC
        MLP   a 16-unit tanh MLP over the k aligned z-scores, early-stopped on validation
    Everything the comparison needs is measured on the same arrays: per-date rank
    agreement between the rules, decile profiles calibrated on training and realised on
    test, and a 5-day non-overlapping top-basket portfolio charged on realised turnover.

Writes (results/combination/)
    arms.csv             one row per (set, arm): RankIC, calibration, portfolio stats
    deciles.csv          expected (train) vs realised (test) return per decile
    rank_agreement.csv   pairwise per-date rank correlation and basket overlap
    portfolio_periods.csv one row per rebalance: basket, universe, bottom, turnover
    snapshots.csv        top-10 names of each rule on three rebalance dates
    per_year.csv         realised basket return by year and rule
    summary.txt          readable report
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from harness import ResultStore, footer, header, project_path, record_run
from common import build_pool, ic_metrics, load_sets

from analysis import consistency as cons
from data.loader import PanelData
from evaluation.evaluator import Evaluator
from portfolio import analysis as pa
from portfolio import weights as pw

CATEGORY = "combination"
ROOT = project_path()
RESULTS = ROOT / "results"

TOP_FRACS = (0.05, 0.10, 0.20)
COST_BPS = 20.0
SEEDS = (0, 1, 2)

# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.10, help="basket fraction")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = header("run_combine", frac=args.frac, cost_bps=COST_BPS, seeds=list(SEEDS))
    data = PanelData(verbose=True)
    ev = Evaluator(data.label(), data.periods())
    label, label_z = data.label(), data.label_z()
    periods = data.periods()
    stocks = list(data.close().columns)

    sets = load_sets()
    pool = build_pool(data, ev, sorted(set(sets["DL"]) | set(sets["GREEDY"])))
    print(f"\npool {len(pool.stats)} factors | sets: "
          + " | ".join(f"{k}={len(v)}" for k, v in sets.items()))

    arms_rows, decile_rows, period_rows, snap_rows, year_rows = [], [], [], [], []
    agreement_parts = []
    scores_all: dict[str, dict[str, np.ndarray]] = {}

    for set_name, names in sets.items():
        print(f"\n[{set_name}] {len(names)} factors")
        scores = {}
        w_eq = pw.equal_weights(names)
        scores["EW"] = pw.linear_score(pool, names, w_eq)

        w_ic = pw.ic_weights(pool, names)
        scores["ICW"] = pw.linear_score(pool, names, w_ic)
        top_w = sorted(zip(names, w_ic), key=lambda t: -t[1])[:3]
        print("  ICW top weights: " + ", ".join(f"{n} {w:.3f}" for n, w in top_w))

        mlp_seeds = []
        for seed in SEEDS:
            fit = pw.train_mlp(pool, names, data, ev, seed=seed)
            mlp_seeds.append(fit)
            if seed == SEEDS[0]:
                scores["MLP"] = fit["score"]
            print(f"  MLP seed {seed}: {fit['n_params']} params | best epoch "
                  f"{fit['best_epoch']} | valid IC {fit['best_valid_ic']:+.4f} "
                  f"in {fit['seconds']:.0f}s")
        scores_all[set_name] = scores

        # ---- per-arm metrics
        for arm, score in scores.items():
            ic = ic_metrics(score, label, periods)
            train_prof = pa.decile_profile(score, label, periods["train"]["rows"],
                                           periods["train"]["mask"])
            test_prof = pa.decile_profile(score, label, periods["test"]["rows"],
                                          periods["test"]["mask"])
            cal = pa.calibration(train_prof, test_prof)
            for k, v in enumerate(train_prof):
                decile_rows.append({"set": set_name, "arm": arm, "decile": k,
                                    "expected_bp": float(v),
                                    "realised_bp": float(test_prof[k])})

            periods_df = pa.basket_returns(score, label, periods["test"]["rows"],
                                           periods["test"]["mask"], frac=args.frac)
            periods_df.insert(0, "arm", arm)
            periods_df.insert(0, "set", set_name)
            period_rows.append(periods_df)
            stats = pa.portfolio_stats(periods_df, cost_bps=COST_BPS)

            slopes = {p: pa.rank_return_slope(score, label, periods[p]["rows"],
                                              periods[p]["mask"])
                      for p in ("train", "valid", "test")}
            slopes_w = {p: pa.rank_return_slope(score, label, periods[p]["rows"],
                                                periods[p]["mask"], winsor=True)
                        for p in ("train", "test")}
            row = {"set": set_name, "arm": arm, "n_factors": len(names),
                   "n_params": 0 if arm != "MLP" else mlp_seeds[0]["n_params"],
                   "test_rank_ic": ic["test_ic"], "test_icir": ic["test_icir"],
                   "test_t_nw": ic["test_t_nw"], "valid_rank_ic": ic["valid_ic"],
                   "train_rank_ic": ic["train_ic"],
                   "decile_mono": float(cons.monotonicity(
                       cons.decile_means(np.asarray(score[periods["test"]["rows"]]),
                                         np.asarray(label[periods["test"]["rows"]]),
                                         periods["test"]["mask"]))),
                   **cal, **stats,
                   **{f"slope_{p}": slopes[p]["slope_bp_per_10pp"] for p in slopes},
                   "slope_test_t": slopes["test"]["slope_t"],
                   "slope_test_pos_share": slopes["test"]["slope_pos_share"],
                   **{f"slope_w_{p}": slopes_w[p]["slope_bp_per_10pp"] for p in slopes_w},
                   "slope_w_test_t": slopes_w["test"]["slope_t"],
                   **{"ab_" + k: v for k, v in pa.alpha_beta(periods_df).items()}}
            if arm == "MLP":
                seed_ic = [ic_metrics(f["score"], label, periods)["test_ic"]
                           for f in mlp_seeds]
                row["test_rank_ic_seed_mean"] = float(np.mean(seed_ic))
                row["test_rank_ic_seed_sd"] = float(np.std(seed_ic, ddof=1))
            arms_rows.append(row)
            print(f"  {arm:<4s} test IC {ic['test_ic']:+.4f} | top basket "
                  f"{stats.get('gross_mean_bp', float('nan')):+.1f} bp "
                  f"(net {stats.get('net_mean_bp', float('nan')):+.1f}) | "
                  f"turnover {stats.get('mean_turnover', float('nan')):.2f}")

            # ---- basket-size sensitivity
            for frac in TOP_FRACS:
                if abs(frac - args.frac) < 1e-9:
                    continue
                df = pa.basket_returns(score, label, periods["test"]["rows"],
                                       periods["test"]["mask"], frac=frac)
                st = pa.portfolio_stats(df, cost_bps=COST_BPS)
                arms_rows[-1].update({
                    f"frac{int(frac * 100)}_ann": st.get("gross_ann_return", np.nan),
                    f"frac{int(frac * 100)}_sharpe": st.get("gross_sharpe", np.nan),
                })

            # ---- yearly realised basket return
            if not periods_df.empty:
                dates = data.dates[periods_df["row"].to_numpy()]
                df = periods_df.copy()
                df["year"] = dates.year
                g = df.groupby("year")["top_bp"].mean()
                for year, val in g.items():
                    year_rows.append({"set": set_name, "arm": arm, "year": int(year),
                                      "basket_bp": float(val)})

        # ---- rank agreement between the rules
        ranks = {arm: pa.percentile_ranks(s, periods["test"]["rows"],
                                          periods["test"]["mask"])
                 for arm, s in scores.items()}
        agree = pa.agreement_table(ranks)
        agree.insert(0, "set", set_name)
        pair_overlap = []
        for i, a in enumerate(ranks):
            for b in list(ranks)[i + 1:]:
                ov = pa.top_overlap(ranks[a], ranks[b], frac=args.frac)
                pair_overlap.append({"set": set_name, "a": a, "b": b, **ov})
        agree = agree.merge(pd.DataFrame(pair_overlap), on=["set", "a", "b"], how="left")
        agreement_parts.append(agree)

        # ---- snapshots on three rebalance dates of the test period
        pos = pa.rebalance_indices(periods["test"]["rows"], step=5)
        picks = [int(pos[0]), int(pos[len(pos) // 2]), int(pos[-1])]
        snap = pa.snapshot(scores, label, periods["test"]["rows"],
                           periods["test"]["mask"], stocks, picks, n=10)
        snap.insert(0, "set", set_name)
        snap_rows.append(snap)

    arms = pd.DataFrame(arms_rows)
    deciles = pd.DataFrame(decile_rows)
    periods_df = pd.concat(period_rows, ignore_index=True)
    agreement = pd.concat(agreement_parts, ignore_index=True)
    snaps = pd.concat(snap_rows, ignore_index=True)
    yearly = pd.DataFrame(year_rows)

    # ---- readable report
    lines = ["weighting rules on the selected sets", "=" * 96,
             f"basket = top {args.frac:.0%} equal weight, 5-day non-overlapping "
             f"rebalance, cost {COST_BPS:.0f} bp on realised turnover"]
    signal = ["n_factors", "n_params", "train_rank_ic", "valid_rank_ic", "test_rank_ic",
              "test_t_nw", "decile_mono", "slope_train", "slope_test", "slope_test_t",
              "slope_w_train", "slope_w_test", "slope_w_test_t",
              "slope_test_pos_share"]
    money = ["expected_top_bp", "realised_top_bp", "gap_top_bp", "gross_mean_bp",
             "net_mean_bp", "mean_turnover", "gross_ann_return", "net_ann_return",
             "gross_sharpe", "ab_beta", "ab_alpha_ann", "ab_alpha_t", "bench_ann",
             "excess_ann", "excess_t", "beat_bench_share"]
    lines.append("\n[1] does the ranking carry information? (slope = bp per 10pp of rank)")
    lines.append(arms[["set", "arm"] + [c for c in signal if c in arms]]
                 .round(3).to_string(index=False))
    lines.append("\n[2] does it turn into money? (basket vs equal-weight universe)")
    lines.append(arms[["set", "arm"] + [c for c in money if c in arms]]
                 .round(3).to_string(index=False))
    lines.append("\n[3] rank agreement between the rules (test period)")
    lines.append(agreement.round(3).to_string(index=False))
    lines.append("\n[4] calibration: expected (train) vs realised (test), bp per 5 days")
    lines.append(arms[["set", "arm", "expected_top_bp", "realised_top_bp",
                       "gap_top_bp", "mae_bp", "rank_corr"]].round(1).to_string(index=False))
    lines.append("\n[5] realised basket return by year, bp per 5 days")
    if not yearly.empty:
        lines.append(yearly.pivot_table(index="year", columns=["set", "arm"],
                                        values="basket_bp").round(1).to_string())
    lines.append("\n[6] reading")
    lines.append("  slope_* is the cross-sectional conversion: how many bp five days of")
    lines.append("  return a stock gains per 10 percentage points of rank. It is positive")
    lines.append("  on training by construction and the test value says whether that")
    lines.append("  conversion survived. slope_test uses the raw label, i.e. what an")
    lines.append("  equal-weight basket actually earns per unit of rank; slope_w_test")
    lines.append("  repeats it on 1%/99% winsorised labels. When the raw slope is negative")
    lines.append("  and the winsorised one positive, the ranking knows the typical stock")
    lines.append("  while the realised mean is decided by a handful of lottery names it")
    lines.append("  does not hold. ab_beta / ab_alpha_ann split the basket's return into")
    lines.append("  market exposure and what the ranking added on top; a basket with beta")
    lines.append("  above one buys the market twice, not a better ranking.")
    text = "\n".join(lines)
    print("\n" + text)

    if args.dry_run:
        footer(t0)
        return

    store = ResultStore(CATEGORY)
    store.table(arms.round(6), "arms.csv", index=False)
    store.table(deciles.round(2), "deciles.csv", index=False)
    store.table(agreement.round(6), "rank_agreement.csv", index=False)
    store.table(periods_df.round(4), "portfolio_periods.csv", index=False)
    store.table(snaps.round(4), "snapshots.csv", index=False)
    store.table(yearly.round(2), "per_year.csv", index=False)
    store.text(text, "summary.txt")
    record_run("run_combine", vars(args), store.outputs, seconds=time.time() - t0)
    footer(t0)

if __name__ == "__main__":
    main()
