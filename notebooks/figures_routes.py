"""
Paper-grade figures for the three empirical routes (parameter optimisation, factor
selection, factor combination).

Same style contract as notebooks/eda.py: Times serif 9pt, 6.6 in wide, 400 dpi,
PDF + PNG, the five fixed colours, no top/right spines, frameless legends.

Outputs (results/figures/)
  fig7_transfer.pdf     validation vs test Delta IC, five parameter methods
  fig8_dof.pdf          degrees-of-freedom sweep, two families
  fig9_sets.pdf         k-curve and factor-set dumbbell
  fig11_basket.pdf      cumulative net value of the long basket, three scoring rules
  fig12_ic_money.pdf    test RankIC against annualised return, and the cost drag
  fig13_decile.pdf      decile mean vs median, and the tail shares behind the gap
  fig14_shrink.pdf      shrinkage path: RankIC and annualised return against alpha
  fig15_mlp_curve.pdf   training proxy vs validation RankIC of the plain MLP
  fig16_agree.pdf       rank agreement between the scoring rules

Run
  python notebooks/figures_routes.py
"""
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, RED, GREEN, GRAY = "#3B6EA5", "#D08C34", "#B4453F", "#4E8A5A", "#6E6E6E"
METHOD_COLORS = {"decay": BLUE, "free": RED, "free_reg": GREEN,
                 "grid": ORANGE, "random": GRAY}
METHOD_LABELS = {"decay": "Decay (1 param)", "free": "Free (60 params)",
                 "free_reg": "Free + L2", "grid": "Grid search",
                 "random": "Random search"}

FULL_W = 6.6
H_2PANEL = 2.62
H_SINGLE = 2.30
COST_BPS = 20.0


def set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.handlelength": 2.0,
        "legend.borderaxespad": 0.2,
        "lines.linewidth": 0.9,
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"  figure -> results/figures/{name}.pdf")


def zero_axes(ax):
    ax.axhline(0, color=GRAY, lw=0.5, ls=":")
    ax.axvline(0, color=GRAY, lw=0.5, ls=":")


# ---------------------------------------------------------------------------
def fig7_transfer():
    cmp = pd.read_csv(RES / "optimization" / "compare" / "compare_methods.csv")
    # grid and random were searched on all 57 families; the figure must compare the
    # same 15 families as the table, otherwise the medians are not comparable
    common = set(cmp[cmp.method == "decay"].family)
    for m in ("free", "free_reg", "grid", "random"):
        common &= set(cmp[cmp.method == m].family)
    cmp = cmp[cmp.family.isin(common)]
    methods = ["decay", "free_reg", "grid", "random", "free"]

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_2PANEL),
                             gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax = axes[0]
    lim = 0.07
    for m in methods:
        d = cmp[cmp.method == m]
        ax.plot(d.delta_ic_valid, d.delta_ic_test, "o", ms=3.2,
                mfc=METHOD_COLORS[m], mec="white", mew=0.35, alpha=0.95,
                label=METHOD_LABELS[m])
    ax.plot([-lim, lim], [-lim, lim], color=GRAY, lw=0.7, ls="--")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    zero_axes(ax)
    ax.set_xlabel(r"Validation $\Delta$IC")
    ax.set_ylabel(r"Test $\Delta$IC")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2,
              handletextpad=0.4, columnspacing=0.9)

    ax = axes[1]
    xs = np.arange(len(methods))
    w = 0.36
    med_v = [cmp[cmp.method == m].delta_ic_valid.median() for m in methods]
    med_t = [cmp[cmp.method == m].delta_ic_test.median() for m in methods]
    ax.bar(xs - w / 2, med_v, w, color=BLUE, alpha=0.85, lw=0,
           label="Validation")
    ax.bar(xs + w / 2, med_t, w, color=ORANGE, alpha=0.85, lw=0,
           label="Test")
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Decay", "Free+L2", "Grid", "Random", "Free"], rotation=20)
    ax.set_ylabel(r"Median $\Delta$IC")
    ax.legend(loc="upper right")
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig7_transfer")


def fig8_dof():
    sw = pd.read_csv(RES / "optimization" / "dof" / "sweep.csv")
    order = ["human", "decay", "knots_2", "knots_3", "knots_5", "knots_9",
             "knots_17", "knots_33", "free"]
    labels = ["Prior", "Decay", "2", "3", "5", "9", "17", "33", "60"]

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_2PANEL), sharex=True)
    for ax, fam in zip(axes, ["decay_ret", "decay_amp"]):
        d = sw[sw.family == fam].set_index("setting").loc[order]
        xs = np.arange(len(order))
        base_v = d.rank_ic_valid.iloc[0]
        ax.axhline(base_v, color=GRAY, lw=0.7, ls="--")
        ax.plot(xs, d.rank_ic_valid, "-o", color=BLUE, ms=3.4, label="Validation")
        ax.plot(xs, d.rank_ic_test, "-s", color=ORANGE, ms=3.2, label="Test")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=25)
        ax.set_title(fam, pad=4)
        ax.set_xlabel("Free parameters")
    axes[0].set_ylabel("RankIC")
    axes[0].legend(loc="lower left")
    axes[0].annotate("prior", xy=(5.6, base_v), xytext=(5.6, base_v + 0.004),
                     fontsize=7, color=GRAY)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig8_dof")


def fig9_sets():
    kc = pd.read_csv(RES / "selections" / "dl_k_curve.csv")
    comp = pd.read_csv(RES / "selections" / "comparison.csv", index_col=0)
    short = {"A_original_all": "A", "B_dedup": "B", "C_filter": "C",
             "D_dedup_filter": "D", "E_greedy": "E", "F_grid_optim_all": "F",
             "G_grid_optim_selected": "G", "H_learn_family_original": "H",
             "I_learn_family_optimised": "I", "J_learn_family_selected": "J",
             "K_ae_dedup": "K", "K_ae_dedup_filter": "K\u2032",
             "L_grouplasso_topk": "L"}
    comp = comp[comp.index.isin(short)].copy()
    comp["label"] = [short[i] for i in comp.index]
    comp = comp.sort_values("rank_ic_test")

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_2PANEL),
                             gridspec_kw={"width_ratios": [0.95, 1.25]})
    ax = axes[0]
    ax.plot(kc.k, kc.valid_rank_ic, "-o", color=BLUE, ms=3.6, label="Validation")
    best = kc.loc[kc.valid_rank_ic.idxmax()]
    ax.plot([best.k], [best.valid_rank_ic], "o", ms=6.2, mfc="none",
            mec=RED, mew=1.0, label=f"k = {int(best.k)}")
    ax.set_xlabel("Factors kept, $k$")
    ax.set_ylabel("Validation RankIC")
    ax.legend(loc="lower left")

    ax = axes[1]
    ys = np.arange(len(comp))
    ax.hlines(ys, comp.rank_ic_valid, comp.rank_ic_test, color=GRAY, lw=0.8)
    ax.plot(comp.rank_ic_valid, ys, "o", ms=3.4, mfc="white", mec=ORANGE,
            mew=0.9, label="Validation")
    ax.plot(comp.rank_ic_test, ys, "o", ms=3.6, mfc=BLUE, mec=BLUE, mew=0.4,
            label="Test")
    ax.axvline(comp.loc[comp.label == "A", "rank_ic_test"].iloc[0],
               color=GRAY, lw=0.6, ls=":")
    ax.set_yticks(ys)
    ax.set_yticklabels(comp.label)
    ax.set_ylim(-0.8, len(comp) - 0.2)
    ax.set_xlabel("RankIC")
    ax.set_ylabel("Factor set")
    ax.legend(loc="lower right")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig9_sets")


def fig11_basket():
    pp = pd.read_csv(RES / "combination" / "portfolio_periods.csv")
    with open(ROOT / "data" / "processed" / "model_data.pkl", "rb") as f:
        dates = pickle.load(f)["split"]["train"].index
    pp["date"] = dates[pp["row"].to_numpy()]

    arms = [("EW", "Equal weight", BLUE, "-"),
            ("ICW", "IC weight", ORANGE, "-"),
            ("MLP", "MLP", RED, "-")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_2PANEL),
                             gridspec_kw={"width_ratios": [1.45, 1.0]})

    ax = axes[0]
    sub = pp[pp.set == "DL"]
    bench = sub.groupby("date").universe_bp.mean()
    ax.plot(bench.index, (1 + bench / 1e4).cumprod(), color=GRAY, lw=0.9,
            ls="--", label="Universe (equal weight)")
    for arm, label, color, ls in arms:
        d = sub[sub.arm == arm].sort_values("date")
        net = d.top_bp / 1e4 - d.turnover * COST_BPS / 1e4
        ax.plot(d.date, (1 + net).cumprod(), color=color, lw=1.0, ls=ls,
                label=label)
    ax.axhline(1.0, color=GRAY, lw=0.5, ls=":")
    ax.set_ylabel("Cumulative net value")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.YearLocator(base=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    ax = axes[1]
    years = sorted(pp["date"].dt.year.unique())
    xs = np.arange(len(years))
    w = 0.26
    for i, (arm, label, color, _) in enumerate(arms):
        vals = [sub[(sub.arm == arm) & (sub.date.dt.year == y)].top_bp.mean()
                for y in years]
        ax.bar(xs + (i - 1) * w, vals, w, color=color, alpha=0.88, lw=0,
               label=label)
    bench_vals = [sub[sub.date.dt.year == y].universe_bp.mean() for y in years]
    ax.plot(xs, bench_vals, "D", ms=3.4, color=GRAY, label="Universe")
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(years)
    ax.set_xlabel("Year")
    ax.set_ylabel("Basket return, bp / 5 days")
    ax.legend(loc="upper left")
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig11_basket")


def fig12_ic_money():
    a = pd.read_csv(RES / "combination" / "arms.csv")
    tag = {"DL": "11F", "GREEDY": "9F"}
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_2PANEL),
                             gridspec_kw={"width_ratios": [1.0, 1.15]})

    ax = axes[0]
    for _, r in a.iterrows():
        color = BLUE if r.set == "DL" else ORANGE
        marker = {"EW": "o", "ICW": "s", "MLP": "^"}[r.arm]
        ax.plot(r.test_rank_ic, r.gross_ann_return * 100, marker, ms=4.6,
                mfc=color, mec="white", mew=0.4)
        ax.annotate(f"{tag[r.set]}-{r.arm}", (r.test_rank_ic, r.gross_ann_return * 100),
                    xytext=(4, 3), textcoords="offset points", fontsize=7)
    ax.axhline(a.bench_ann.iloc[0] * 100, color=GRAY, lw=0.7, ls="--",
               label="Universe (equal weight)")
    ax.set_xlabel("Test RankIC")
    ax.set_ylabel("Gross annualised return, %")
    ax.legend(loc="lower left")

    ax = axes[1]
    order = a.sort_values("gross_ann_return", ascending=True)
    ys = np.arange(len(order))
    labels = [f"{tag[s]}-{r}" for s, r in zip(order.set, order.arm)]
    ax.barh(ys, order.gross_ann_return * 100, color=BLUE, alpha=0.85, lw=0,
            height=0.55, label="Gross")
    ax.barh(ys, order.net_ann_return * 100, color=ORANGE, alpha=0.9, lw=0,
            height=0.28, label="Net of cost")
    ax.axvline(a.bench_ann.iloc[0] * 100, color=GRAY, lw=0.7, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Annualised return, %")
    ax.legend(loc="lower right")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig12_ic_money")


def fig13_decile():
    raw = pd.read_csv(RES / "consistency" / "deciles_raw.csv", index_col=0)
    med = pd.read_csv(RES / "consistency" / "deciles_median.csv", index_col=0)
    tail = pd.read_csv(RES / "consistency" / "deciles_tail.csv", index_col=[0, 1])
    xs = np.arange(1, 11)

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_2PANEL))
    ax = axes[0]
    ax.plot(xs, raw.loc["DL"].to_numpy(), "-o", color=BLUE, ms=3.4, label="Mean")
    ax.plot(xs, med.loc["DL"].to_numpy(), "-s", color=ORANGE, ms=3.2, label="Median")
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xticks(xs)
    ax.set_xlabel("Score decile")
    ax.set_ylabel("Forward return, bp")
    ax.legend(loc="lower right")

    ax = axes[1]
    up = tail.xs("up", level="side").loc["DL"].to_numpy() * 100
    dn = tail.xs("down", level="side").loc["DL"].to_numpy() * 100
    w = 0.4
    ax.bar(xs - w / 2, up, w, color=BLUE, alpha=0.85, lw=0, label="Above +20%")
    ax.bar(xs + w / 2, dn, w, color=ORANGE, alpha=0.85, lw=0, label="Below -20%")
    ax.set_yscale("log")
    ax.set_ylim(0.03, 6)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks(xs)
    ax.set_xlabel("Score decile")
    ax.set_ylabel("Share of stocks, % (log)")
    ax.legend(loc="upper right")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig13_decile")


def fig14_shrink():
    s = pd.read_csv(RES / "combine_diag" / "shrinkage.csv")
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_2PANEL))
    for ax, col, ylab in ((axes[0], "test_ic", "Test RankIC"),
                          (axes[1], "gross_ann", "Gross annualised return, %")):
        for set_name, color in (("DL", BLUE), ("GREEDY", ORANGE)):
            d = s[s.set == set_name].sort_values("lam", ascending=False)
            ax.plot(d.lam, d[col] * (100 if col == "gross_ann" else 1), "-o",
                    ms=3.4, color=color,
                    label="11 factors" if set_name == "DL" else "9 factors")
        ax.set_xlim(1.05, -0.05)
        ax.set_xlabel(r"IC weight share, $\alpha$")
        ax.set_ylabel(ylab)
        ax.legend(loc="upper left" if col == "test_ic" else "lower left")
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig14_shrink")


def fig15_mlp_curve():
    c = pd.read_csv(RES / "combine_diag" / "training_curve.csv")
    fig, ax = plt.subplots(figsize=(FULL_W * 0.62, H_SINGLE))
    ax2 = ax.twinx()
    for set_name, color, ls in (("DL", BLUE, "-"), ("GREEDY", ORANGE, "--")):
        d = c[c.set == set_name].sort_values("epoch")
        ax.plot(d.epoch, d.valid_ic, ls=ls, color=color, lw=1.0,
                label=f"{'11' if set_name == 'DL' else '9'} factors, validation")
        ax2.plot(d.epoch, d.proxy, ls=":", color=color, lw=1.0,
                 label=f"{'11' if set_name == 'DL' else '9'} factors, proxy")
        best = d.loc[d.valid_ic.idxmax()]
        ax.plot([best.epoch], [best.valid_ic], "o", ms=4.2, mfc="none",
                mec=color, mew=0.9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation RankIC")
    ax2.set_ylabel("Training proxy correlation")
    ax2.spines["right"].set_visible(True)
    lines = ax.get_lines()[:2] + ax2.get_lines()[:2]
    ax.legend(lines, [l.get_label() for l in lines], loc="center right")
    fig.tight_layout()
    save(fig, "fig15_mlp_curve")


def fig16_agree():
    g = pd.read_csv(RES / "combination" / "rank_agreement.csv")
    g["pair"] = g.a + "--" + g.b
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_SINGLE + 0.5))
    for ax, col, scale, xlab in (
            (axes[0], "mean_rank_corr", 1.0, "Mean rank correlation"),
            (axes[1], "mean_top_overlap", 100.0, "Top-decile overlap, %")):
        xs = np.arange(len(g))
        colors = [BLUE if s == "DL" else ORANGE for s in g.set]
        ax.bar(xs, g[col] * scale, color=colors, alpha=0.85, lw=0, width=0.62)
        ax.set_xticks(xs)
        tags = [("11F " if s == "DL" else "9F ") + p.replace("--", "/")
                for s, p in zip(g.set, g.pair)]
        ax.set_xticklabels(tags, rotation=30, ha="right")
        ax.set_ylabel(xlab)
    axes[0].set_ylim(0.80, 1.0)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig16_agree")


def main():
    set_style()
    print("route figures")
    fig7_transfer()
    fig8_dof()
    fig9_sets()
    fig11_basket()
    fig12_ic_money()
    fig13_decile()
    fig14_shrink()
    fig15_mlp_curve()
    fig16_agree()


if __name__ == "__main__":
    main()
