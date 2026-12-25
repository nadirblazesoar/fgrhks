# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Why equal weights win, and whether the MLP can be improved.

    python experiments/run_weight_diag.py

Three questions, one script, no re-selection of anything:

    1. Is IC-weighting chasing noise?  Per-factor IC on the training period with its
       own standard error, a paired test between the best and the worst member, and a
       shrinkage path from IC weights to equal weights. If the IC differences are inside
       the sampling error, any deviation from 1/k adds variance and no mean.
    2. Why did the MLP not help?  The full training curve of the plain model: whether
       validation IC peaks early (overfitting) or never moves (optimisation failure).
    3. Can it be improved?  A residual model that *starts* at the equal-weight composite
       (beta=1, nonlinear path exactly zero) and is penalised for leaving it, plus a
       capacity check and a seed ensemble.

Writes (results/combine_diag/)
    ic_noise.csv         per-factor training IC, SE, NW t and the paired resolution test
    shrinkage.csv        IC-weight shrinkage path, validation and test
    training_curve.csv   epoch-level proxy and validation IC of the plain MLP
    mlp_ladder.csv       plain / residual / regularised / wide / ensemble, both sets
    summary.txt          readable report
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy import stats

from harness import ResultStore, footer, header, project_path, record_run
from common import build_pool, load_sets

import metrics as M
from data.loader import PanelData
from evaluation.evaluator import Evaluator
from portfolio import analysis as pa
from portfolio import weights as pw

CATEGORY = "combine_diag"
RESULTS = project_path("results")
COST_BPS = 20.0
FRAC = 0.10

def ic_series(factor, label, period):
    return M.cross_sectional_ic(np.asarray(factor[period["rows"]]),
                                np.asarray(label[period["rows"]]), period["mask"])

def evaluate(score, label, periods) -> dict:
    """Validation and test IC plus the top-basket numbers, for one score array."""
    out = {}
    for p in ("valid", "test"):
        ic = ic_series(score, label, periods[p])
        perf = M.perf(ic)
        out[f"{p}_ic"] = perf["ic"]
        out[f"{p}_t"] = perf["t_nw"]
    df = pa.basket_returns(score, label, periods["test"]["rows"],
                           periods["test"]["mask"], frac=FRAC)
    st = pa.portfolio_stats(df, cost_bps=COST_BPS)
    # same ranking, same basket, only the contribution of any single stock is capped:
    # the gap between the two tells how much of the return lives beyond +/-20% in 5 days
    df_c = pa.basket_returns(score, label, periods["test"]["rows"],
                             periods["test"]["mask"], frac=FRAC, clip=0.20)
    st_c = pa.portfolio_stats(df_c, cost_bps=COST_BPS)
    out.update({"gross_ann": st.get("gross_ann_return", np.nan),
                "net_ann": st.get("net_ann_return", np.nan),
                "gross_sharpe": st.get("gross_sharpe", np.nan),
                "excess_ann": st.get("excess_ann", np.nan),
                "mean_bp": st.get("gross_mean_bp", np.nan),
                "mean_bp_clip20": st_c.get("gross_mean_bp", np.nan),
                "gross_ann_clip20": st_c.get("gross_ann_return", np.nan)})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = header("run_weight_diag", seeds=list(args.seeds))
    data = PanelData(verbose=True)
    ev = Evaluator(data.label(), data.periods())
    label = data.label()
    periods = data.periods()
    sets = load_sets()

    # ------------------------------------------------ 0. are the arms distinguishable?
    # Read the per-rebalance basket returns that run_combine.py persisted and ask the
    # only question that matters for "is equal weight better": on the same 145 dates,
    # is the difference between two arms larger than its own sampling error?
    paired = pd.DataFrame()
    pp_path = RESULTS / "combination" / "portfolio_periods.csv"
    if pp_path.exists():
        pp = pd.read_csv(pp_path)
        rows = []
        for set_name, sub in pp.groupby("set"):
            wide = sub.pivot_table(index="row", columns="arm", values="top_bp")
            for a, b in (("EW", "ICW"), ("EW", "MLP")):
                d = (wide[a] - wide[b]).dropna()
                tstat, pval = stats.ttest_1samp(d.to_numpy(), 0.0)
                rows.append({"set": set_name, "a": a, "b": b, "n": int(len(d)),
                             "mean_diff_bp": float(d.mean()),
                             "sd_diff_bp": float(d.std(ddof=1)),
                             "t": float(tstat), "p": float(pval),
                             "diff_ann": float(d.mean() * 50.4 / 1e4),
                             "ret_corr": float(np.corrcoef(
                                 wide.loc[d.index, a], wide.loc[d.index, b])[0, 1])})
        paired = pd.DataFrame(rows)
        for _, r in paired.iterrows():
            print(f"  [{r['set']}] {r.a}-{r.b}: {r.mean_diff_bp:+.2f} bp/5d "
                  f"(ann {r['diff_ann']:+.2%}), paired t {r.t:+.2f}, p {r.p:.3f}, "
                  f"corr {r.ret_corr:.3f}")

    pool = build_pool(data, ev, sorted(set(sets["DL"]) | set(sets["GREEDY"])))
    print(f"\npool {len(pool.stats)} factors")

    # ---------------------------------------------------------------- 1. IC noise
    noise_rows = []
    for set_name, names in sets.items():
        series = {n: ic_series(pool.factor[n], label, pool.train) for n in names}
        icv = {n: float(np.nanmean(v)) for n, v in series.items()}
        best = max(icv, key=icv.get)
        worst = min(icv, key=icv.get)
        for n in names:
            perf = M.perf(series[n])
            noise_rows.append({"set": set_name, "factor": n, "train_ic": perf["ic"],
                               "se": perf["ic_std"] / np.sqrt(perf["n"]),
                               "t": perf["t"], "t_nw": perf["t_nw"],
                               "icir": perf["icir"]})
        diff = series[best] - series[worst]
        t_diff = M.newey_west_tstat(diff[np.isfinite(diff)])
        sig = 0
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                d = series[a] - series[b]
                d = d[np.isfinite(d)]
                if len(d) > 20 and abs(M.newey_west_tstat(d)) > 3.0:
                    sig += 1
        pairs = len(names) * (len(names) - 1) // 2
        noise_rows.append({"set": set_name, "factor": f"<{best} - {worst}>",
                           "train_ic": icv[best] - icv[worst], "se": np.nan,
                           "t": t_diff, "t_nw": t_diff,
                           "icir": np.nan, "sig_pairs": sig, "pairs": pairs})
        print(f"  [{set_name}] best-worst IC {icv[best]:+.4f}-{icv[worst]:+.4f} "
              f"= {icv[best] - icv[worst]:+.4f}, paired NW t {t_diff:+.2f}; "
              f"{sig}/{pairs} pairwise differences reach |t|>3")
    noise = pd.DataFrame(noise_rows)

    # ------------------------------------------------------------- 2. shrinkage
    shrink_rows = []
    for set_name, names in sets.items():
        w_ic = pw.ic_weights(pool, names)
        for lam in (0.0, 0.25, 0.50, 0.75, 1.0):
            w = pw.shrink_weights(w_ic, lam)
            score = pw.linear_score(pool, names, w)
            row = {"set": set_name, "lam": lam, "max_weight": float(w.max()),
                   "effective_n": float(1.0 / np.sum(w ** 2)), **evaluate(score, label, periods)}
            shrink_rows.append(row)
            print(f"  [{set_name}] lam {lam:.2f} | valid {row['valid_ic']:+.4f} "
                  f"| test {row['test_ic']:+.4f} | gross ann {row['gross_ann']:+.3f}")
    shrink = pd.DataFrame(shrink_rows)

    # -------------------------------------------------- 3/4. MLP ladder and curves
    ladder_rows, curve_rows = [], []
    for set_name, names in sets.items():
        # references
        for tag, score in (("EW", pw.linear_score(pool, names, pw.equal_weights(names))),
                           ("ICW", pw.linear_score(pool, names, pw.ic_weights(pool, names)))):
            ladder_rows.append({"set": set_name, "variant": tag, "seeds": 1,
                                **evaluate(score, label, periods)})

        plain = pw.train_mlp(pool, names, data, ev, seed=0)
        ladder_rows.append({"set": set_name, "variant": "MLP_plain", "seeds": 1,
                            "best_epoch": plain["best_epoch"],
                            "n_params": plain["n_params"],
                            **evaluate(plain["score"], label, periods)})
        for h in plain["history"]:
            curve_rows.append({"set": set_name, "epoch": h["epoch"],
                               "loss": h["loss"], "proxy": h["proxy"],
                               "valid_ic": h["valid_ic"]})
        print(f"  [{set_name}] MLP_plain best epoch {plain['best_epoch']} | "
              f"valid {plain['best_valid_ic']:+.4f}")

        res = pw.train_residual(pool, names, data, ev, hidden=16, lam_nl=0.0, seed=0)
        ladder_rows.append({"set": set_name, "variant": "RES", "seeds": 1,
                            "best_epoch": res["best_epoch"], "beta": res["beta"],
                            "nonlinear_norm": res["nonlinear_norm"],
                            "n_params": res["n_params"],
                            **evaluate(res["score"], label, periods)})
        print(f"  [{set_name}] RES beta {res['beta']:.3f} | ||g|| {res['nonlinear_norm']:.3f} "
              f"| valid {res['best_valid_ic']:+.4f}")

        wide = pw.train_residual(pool, names, data, ev, hidden=64, lam_nl=0.0, seed=0)
        ladder_rows.append({"set": set_name, "variant": "RES_wide64", "seeds": 1,
                            "best_epoch": wide["best_epoch"], "beta": wide["beta"],
                            "nonlinear_norm": wide["nonlinear_norm"],
                            "n_params": wide["n_params"],
                            **evaluate(wide["score"], label, periods)})

        reg_scores, reg_info = [], []
        for seed in args.seeds:
            fit = pw.train_residual(pool, names, data, ev, hidden=8, dropout=0.1,
                                    lam_nl=1e-2, seed=seed, lr=3e-4,
                                    weight_decay=1e-4)
            reg_scores.append(fit["score"])
            reg_info.append(fit)
        ens = np.mean(reg_scores, axis=0).astype(np.float32)
        seed_valid = [f["best_valid_ic"] for f in reg_info]
        ladder_rows.append({"set": set_name, "variant": "RES_reg_ens", "seeds": len(args.seeds),
                            "best_epoch": float(np.mean([f["best_epoch"] for f in reg_info])),
                            "beta": float(np.mean([f["beta"] for f in reg_info])),
                            "nonlinear_norm": float(np.mean([f["nonlinear_norm"] for f in reg_info])),
                            "seed_valid_sd": float(np.std(seed_valid, ddof=1)),
                            **evaluate(ens, label, periods)})
        print(f"  [{set_name}] RES_reg_ens {len(args.seeds)} seeds | valid "
              f"{np.mean(seed_valid):+.4f} (sd {np.std(seed_valid, ddof=1):.4f}) | "
              f"betas {[round(f['beta'], 3) for f in reg_info]}")
    ladder = pd.DataFrame(ladder_rows)

    # ---------------------------------------------------------------- report
    lines = ["why equal weights win, and what can be done about the MLP", "=" * 96]
    if not paired.empty:
        lines.append("\n[0] are the arms distinguishable? paired test on the rebalances")
        lines.append(paired.round(3).to_string(index=False))
    lines.append("\n[1] training-period IC of each member, with its sampling error")
    show = noise.dropna(subset=["se"])
    for set_name in sets:
        sub = show[show.set == set_name].sort_values("train_ic", ascending=False)
        lines.append(f"\n  {set_name}:")
        lines.append(sub[["factor", "train_ic", "se", "t_nw"]].round(4).to_string(index=False))
        pair = noise[(noise.set == set_name) & noise.factor.str.startswith("<")].iloc[0]
        lines.append(f"    best-worst difference {pair.train_ic:+.4f} "
                     f"(paired NW t {pair.t_nw:+.2f}); "
                     f"{int(pair.sig_pairs)}/{int(pair.pairs)} pairwise differences "
                     f"reach |t|>3")
    lines.append("\n[2] shrinkage from IC weights to equal weights")
    lines.append(shrink.round(4).to_string(index=False))
    lines.append("\n[3] MLP ladder (validation picks the variant, test is reported once)")
    cols = ["set", "variant", "seeds", "best_epoch", "beta", "nonlinear_norm",
            "valid_ic", "valid_t", "test_ic", "test_t", "gross_ann", "net_ann",
            "gross_sharpe", "excess_ann", "mean_bp", "mean_bp_clip20", "seed_valid_sd"]
    lines.append(ladder[[c for c in cols if c in ladder]].round(4).to_string(index=False))
    lines.append("\n[4] reading")
    lines.append("  If the best-worst member IC is inside one standard error, an IC")
    lines.append("  weighting rule is fitting noise, and 1/k is the estimator with the")
    lines.append("  smallest variance around the same mean. The residual model starts")
    lines.append("  exactly at 1/k, so beta~1 and ||g||~0 after training means the")
    lines.append("  nonlinearity found nothing the linear prior did not already have.")
    text = "\n".join(lines)
    print("\n" + text)

    if args.dry_run:
        footer(t0)
        return

    store = ResultStore(CATEGORY)
    if not paired.empty:
        store.table(paired.round(6), "paired_tests.csv", index=False)
    store.table(noise.round(6), "ic_noise.csv", index=False)
    store.table(shrink.round(6), "shrinkage.csv", index=False)
    store.table(pd.DataFrame(curve_rows).round(6), "training_curve.csv", index=False)
    store.table(ladder.round(6), "mlp_ladder.csv", index=False)
    store.text(text, "summary.txt")
    record_run("run_weight_diag", vars(args), store.outputs, seconds=time.time() - t0)
    footer(t0)

if __name__ == "__main__":
    main()
