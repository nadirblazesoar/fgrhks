# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""
Paper-grade exploratory analysis: A-share daily OHLCV panel (792 stocks, 2016-2025).

Outputs
  results/figures/fig1_overview.pdf|png      investable universe & market trend
  results/figures/fig2_distribution.pdf|png  return distribution, tail behaviour
  results/figures/fig3_volatility.pdf|png    volatility clustering & dispersion
  results/figures/fig4_autocorr.pdf|png      ACF of returns and |returns|
  results/figures/fig5_commonfactor.pdf|png  PC1 share & mean pairwise correlation
  results/figures/fig6_indicators.pdf|png    stock-level risk/return indicators
  results/tables/summary_stats.csv           cross-sectional summary of indicators
  results/tables/data_summary.csv            key panel statistics
  reports/EDA_notes.md                       short note with figure captions

Run
  python eda.py
"""
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator, NullFormatter, LogLocator
from scipy.stats import norm

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BARS = ROOT / "data" / "raw" / "bars"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
REP = ROOT / "reports"
for d in (PROC, FIG, TAB, REP):
    d.mkdir(parents=True, exist_ok=True)

PANEL_CACHE = PROC / "panel_wide.pkl"
FIELDS = ["open", "high", "low", "close", "volume"]
TD = 252
FRESH_DAYS = 5          # drop the first N trading days of each stock (IPO period)

BLUE, ORANGE, RED, GREEN, GRAY = "#3B6EA5", "#D08C34", "#B4453F", "#4E8A5A", "#6E6E6E"


# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------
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


FULL_W = 6.6
H_2PANEL = 2.62
H_GRID = 4.05


def year_axis(ax, idx):
    ax.set_xlim(idx.min() - pd.Timedelta(days=120), idx.max() + pd.Timedelta(days=60))
    ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.YearLocator(base=1))
    ax.tick_params(axis="x", which="minor", length=1.6)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"  figure -> results/figures/{name}.pdf")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_panel(force=False) -> dict:
    if PANEL_CACHE.exists() and not force:
        with open(PANEL_CACHE, "rb") as f:
            return pickle.load(f)
    files = sorted(BARS.glob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"no data in {BARS}")
    frames = {f: {} for f in FIELDS}
    for p in files:
        df = pd.read_pickle(p).rename(columns={"symbol": "stock_id"})
        sid = str(df["stock_id"].iloc[0]) if "stock_id" in df.columns else p.stem
        df = df.set_index(pd.to_datetime(df["date"]))
        for f in FIELDS:
            frames[f][sid] = df[f]
    panel = {f: pd.DataFrame(frames[f]).sort_index() for f in FIELDS}
    with open(PANEL_CACHE, "wb") as f:
        pickle.dump(panel, f)
    return panel


def drop_broken(panel, min_ratio=0.02):
    """
    Remove stocks whose back-adjusted price series is degenerate.

    Back-adjusted prices subtract cumulative dividends, so for a few stocks the
    series collapses towards zero (or crosses it). Even after masking
    non-positive prices, a jump from 0.09 to 0.69 is a +667% daily return and
    dominates every higher moment. One stock (sh600595) is affected; it is
    dropped rather than patched so that the cross-section stays clean.
    """
    close = panel["close"]
    with np.errstate(all="ignore"):
        ratio = close.min() / close.median()
    bad = (close <= 0).any() | (ratio < min_ratio)
    dropped = list(close.columns[bad])
    if dropped:
        panel = {k: v.drop(columns=dropped) for k, v in panel.items()}
    return panel, dropped


def build(panel):
    close = panel["close"]
    valid = ((panel["open"] > 0) & (panel["high"] > 0)
             & (panel["low"] > 0) & (close > 0))
    ret = (close / close.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)
    ret = ret.where(valid & valid.shift(1).fillna(False))
    # drop the IPO window so first-day limit moves do not dominate the tails
    rank = close.notna().cumsum()
    ret = ret.where(rank > FRESH_DAYS)
    tradable = valid & close.notna()
    return close, ret, tradable


def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = x[np.isfinite(x)]
    out = np.full(max_lag + 1, np.nan)
    if len(x) < max_lag * 5:
        return out
    x = x - x.mean()
    den = (x ** 2).sum()
    out[0] = 1.0
    for k in range(1, max_lag + 1):
        out[k] = (x[k:] * x[:-k]).sum() / den
    return out


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig1_overview(tradable, ret):
    n = tradable.sum(axis=1)
    idx = (1 + ret.mean(axis=1).fillna(0.0)).cumprod()

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_2PANEL))
    ax = axes[0]
    ax.plot(n.index, n.values, color=BLUE, lw=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("Investable stocks")
    ax.set_ylim(0, 880)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    year_axis(ax, n.index)

    ax = axes[1]
    ax.plot(idx.index, idx.values, color=RED, lw=0.85)
    ax.set_xlabel("Year")
    ax.set_ylabel("Equal-weighted index")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    year_axis(ax, idx.index)
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig1_overview")
    return n, idx


def fig2_distribution(ret):
    z = ret.stack().values
    z = z[np.isfinite(z)]
    z = (z - z.mean()) / z.std()

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_2PANEL))
    ax = axes[0]
    ax.hist(z, bins=np.arange(-8, 8.01, 0.2), density=True, color=BLUE,
            alpha=0.55, lw=0, histtype="stepfilled", label="Empirical")
    xs = np.linspace(-8, 8, 500)
    ax.plot(xs, norm.pdf(xs), color=RED, lw=1.0, label="Normal")
    ax.set_yscale("log")
    ax.set_ylim(2e-5, 2.0)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(-8, 8)
    ax.set_xlabel(r"Standardised daily return, $z$")
    ax.set_ylabel("Density (log scale)")
    ax.legend(loc="upper left")

    ax = axes[1]
    qs = np.linspace(1e-5, 1 - 1e-5, 800)
    emp = np.quantile(z, qs)
    theo = norm.ppf(qs)
    ax.plot(theo, emp, ".", ms=1.5, color=BLUE, label="Empirical")
    lim = float(np.max(np.abs(theo))) * 1.03
    ax.plot([-lim, lim], [-lim, lim], color=RED, lw=0.9, ls="--", label="Normal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Theoretical normal quantile")
    ax.set_ylabel("Empirical quantile")
    ax.legend(loc="upper left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig2_distribution")
    return z


def fig3_volatility(ret):
    mkt = ret.mean(axis=1)
    rv = mkt.rolling(60).std() * np.sqrt(TD)
    disp = ret.std(axis=1)
    yr = disp.groupby(disp.index.year).mean() * 1e4

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_2PANEL))
    ax = axes[0]
    ax.plot(rv.index, rv.values * 100, color=BLUE, lw=0.7)
    ax.set_xlabel("Year")
    ax.set_ylabel("Annualised volatility (%)")
    ax.yaxis.set_major_locator(MaxNLocator(4))
    year_axis(ax, rv.index)

    ax = axes[1]
    ax.plot(disp.index, disp.values * 1e4, color=ORANGE, lw=0.45, alpha=0.4)
    ax.plot(disp.index, pd.Series(disp.index.year, index=disp.index).map(yr).values,
            color=RED, lw=1.2, label="Annual mean")
    ax.set_xlabel("Year")
    ax.set_ylabel("Cross-sectional dispersion (bp)")
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.legend(loc="upper left")
    year_axis(ax, disp.index)
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig3_volatility")
    return mkt, rv, disp


def fig4_autocorr(ret):
    """ACF from lag 1 upwards; lag 0 is 1 by construction and would flatten the axis."""
    max_lag = 20
    a_r = np.vstack([acf(ret[s].values, max_lag) for s in ret.columns])[:, 1:]
    a_a = np.vstack([acf(np.abs(ret[s].values), max_lag) for s in ret.columns])[:, 1:]
    lags = np.arange(1, max_lag + 1)
    band = 1.96 / np.sqrt(np.nanmedian([ret[s].notna().sum() for s in ret.columns]))

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.15), sharex=True)
    for i, (ax, mat, col) in enumerate((
            (axes[0], a_r, BLUE), (axes[1], a_a, ORANGE))):
        med = np.nanmedian(mat, axis=0)
        q1 = np.nanquantile(mat, 0.25, axis=0)
        q3 = np.nanquantile(mat, 0.75, axis=0)
        ax.fill_between(lags, q1, q3, color=col, alpha=0.22, lw=0,
                        label="Interquartile range")
        ax.plot(lags, med, "-o", ms=2.6, color=col, lw=0.9, label="Median")
        ax.axhline(0, color="black", lw=0.6, zorder=1)
        ax.axhline(band, color=GRAY, lw=0.7, ls=":", label=r"$\pm 1.96/\sqrt{T}$")
        ax.axhline(-band, color=GRAY, lw=0.7, ls=":")
        lo = min(np.nanmin(q1), -band * 1.4)
        hi = max(np.nanmax(q3), band * 1.4)
        pad = (hi - lo) * 0.18
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel("Autocorrelation")
        ax.yaxis.set_major_locator(MaxNLocator(4))
        if i == 0:
            ax.legend(loc="upper right", ncol=1, fontsize=7.2)
            ax.annotate(r"$r_t$", xy=(0.04, 0.88), xycoords="axes fraction",
                        fontsize=9, color=col)
        else:
            ax.annotate(r"$|r_t|$", xy=(0.04, 0.88), xycoords="axes fraction",
                        fontsize=9, color=col)
        ax.set_xlim(1, max_lag)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    axes[1].set_xlabel("Lag (trading days)")
    fig.tight_layout(h_pad=0.5)
    save(fig, "fig4_autocorr")
    return a_r, a_a, band

def fig5_commonfactor(ret, n_sample=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for yr in sorted(set(ret.index.year)):
        sub = ret.loc[ret.index.year == yr]
        sub = sub.dropna(axis=1, thresh=int(len(sub) * 0.6))
        if sub.shape[1] < 30:
            continue
        cols = list(sub.columns)
        if len(cols) > n_sample:
            cols = list(rng.choice(cols, size=n_sample, replace=False))
        m = sub[cols].dropna(axis=0, how="any")
        if len(m) < 60:
            continue
        x = (m.values - m.values.mean(0)) / m.values.std(0)
        corr = np.corrcoef(x, rowvar=False)
        ev = np.sort(np.linalg.eigvalsh(corr))[::-1]
        iu = np.triu_indices_from(corr, k=1)
        rows.append({"year": yr, "pc1": float(ev[0] / ev.sum()),
                     "avg_corr": float(np.nanmean(corr[iu])), "n": int(m.shape[1])})
    cf = pd.DataFrame(rows).set_index("year")

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, H_2PANEL))
    ax = axes[0]
    ax.bar(cf.index, cf["pc1"] * 100, color=BLUE, width=0.62)
    ax.set_xlabel("Year")
    ax.set_ylabel("First PC variance share (%)")
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax = axes[1]
    ax.bar(cf.index, cf["avg_corr"], color=ORANGE, width=0.62)
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean pairwise correlation")
    ax.yaxis.set_major_locator(MaxNLocator(4))
    for ax in axes:
        ax.set_xlim(cf.index.min() - 0.7, cf.index.max() + 0.7)
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig5_commonfactor")
    return cf


def fig6_indicators(ret, close):
    ann_ret = ret.mean() * TD
    ann_vol = ret.std() * np.sqrt(TD)
    sharpe = ann_ret / ann_vol
    mdd = (close / close.cummax() - 1.0).min()
    stats = pd.DataFrame({"ann_ret": ann_ret, "ann_vol": ann_vol,
                          "sharpe": sharpe, "max_dd": mdd}).dropna()

    specs = [("ann_ret", "Annualised return (%)", 100),
             ("ann_vol", "Annualised volatility (%)", 100),
             ("sharpe", "Sharpe ratio", 1),
             ("max_dd", "Maximum drawdown (%)", 100)]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, H_GRID))
    for ax, (k, lab, sc) in zip(axes.ravel(), specs):
        v = stats[k] * sc
        lo, hi = np.quantile(v, [0.01, 0.99])
        ax.hist(v.clip(lo, hi), bins=40, color=BLUE, alpha=0.6, lw=0,
                histtype="stepfilled")
        med = float(v.median())
        ax.axvline(med, color=RED, lw=1.0, ls="--")
        ax.set_xlabel(lab)
        ax.set_ylabel("Stocks")
        ax.yaxis.set_major_locator(MaxNLocator(3))
        txt = f"median {med:,.2f}" if k == "sharpe" else f"median {med:,.1f}"
        ax.annotate(txt, xy=(0.96, 0.93), xycoords="axes fraction",
                    ha="right", va="top", fontsize=7.5, color=RED)
    fig.tight_layout(h_pad=1.15, w_pad=1.6)
    save(fig, "fig6_indicators")
    return stats


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    set_style()
    panel = load_panel()
    panel, dropped = drop_broken(panel)
    close, ret, tradable = build(panel)
    print(f"panel: {close.shape[1]} stocks x {close.shape[0]} days, "
          f"{int(ret.notna().values.sum()):,} return observations")
    if dropped:
        print(f"  dropped {len(dropped)} degenerate price series: {dropped}")

    n, idx = fig1_overview(tradable, ret)
    z = fig2_distribution(ret)
    mkt, rv, disp = fig3_volatility(ret)
    fig4_autocorr(ret)
    cf = fig5_commonfactor(ret)
    stats = fig6_indicators(ret, close)

    # ---- tables
    summ = stats.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    summ = summ[["mean", "std", "5%", "25%", "50%", "75%", "95%"]].round(4)
    summ.index.name = "indicator"
    summ.to_csv(TAB / "summary_stats.csv", encoding="utf-8-sig")

    pooled = pd.Series(z)
    allret = ret.stack()
    over = pd.DataFrame([
        ("N stocks", close.shape[1]),
        ("N trading days", close.shape[0]),
        ("Sample start", str(close.index.min().date())),
        ("Sample end", str(close.index.max().date())),
        ("N stock-day observations", int(ret.notna().values.sum())),
        ("Mean daily return (bp)", round(float(allret.mean() * 1e4), 2)),
        ("Daily return std (bp)", round(float(allret.std() * 1e4), 1)),
        ("Skewness (pooled)", round(float(pooled.skew()), 2)),
        ("Excess kurtosis (pooled)", round(float(pooled.kurt()), 1)),
        ("Mean pairwise correlation", round(float(cf["avg_corr"].mean()), 3)),
        ("First PC share, mean (%)", round(float(cf["pc1"].mean() * 100), 1)),
        ("EW market volatility, annualised (%)",
         round(float(mkt.std() * np.sqrt(TD) * 100), 1)),
        ("Cross-sectional dispersion, mean (bp)", round(float(disp.mean() * 1e4), 1)),
        ("Median annualised volatility (%)", round(float(stats["ann_vol"].median() * 100), 1)),
        ("Median Sharpe ratio", round(float(stats["sharpe"].median()), 2)),
        ("Median maximum drawdown (%)", round(float(stats["max_dd"].median() * 100), 1)),
    ], columns=["statistic", "value"])
    over.to_csv(TAB / "data_summary.csv", index=False, encoding="utf-8-sig")

    note = f"""# EDA notes

Panel: {close.shape[1]} A-share stocks, {close.index[0].date()} to {close.index[-1].date()},
{close.shape[0]} trading days, {int(ret.notna().values.sum()):,} stock-day return observations.
Prices are back-adjusted (hfq). The first {FRESH_DAYS} trading days of each stock are
dropped so that IPO limit moves do not dominate the tails. All figures use English
labels, Times, 400 dpi and vector PDF output, {FULL_W} in wide.

**Fig 1 — Sample and market trend.** The investable universe grows from
{int(n.iloc[1])} to {int(n.iloc[-1])} stocks, so every cross-sectional statistic must be
computed on the stocks actually available on that date.

**Fig 2 — Return distribution.** Pooled skewness {pooled.skew():.2f}, excess kurtosis
{pooled.kurt():.0f}; the QQ plot leaves the normal line beyond roughly $|z|=3$.
Loss functions must be robust, and returns should be winsorised cross-sectionally
before use.

**Fig 3 — Volatility.** Rolling market volatility shows pronounced clustering and
regime shifts; cross-sectional dispersion averages {disp.mean()*1e4:.0f} bp and varies
substantially across years.

**Fig 4 — Autocorrelation.** Returns are essentially white noise beyond the first
lag, whereas absolute returns stay strongly autocorrelated out to 20 days: the
predictable part is the magnitude of returns, not their direction. This is the
empirical basis for duration-type (persistence) factors.

**Fig 5 — Common factor.** The first principal component explains
{cf['pc1'].mean()*100:.0f}% of cross-sectional variance on average and the mean pairwise
correlation is {cf['avg_corr'].mean():.2f}. Labels must be cross-sectionally transformed,
otherwise the model spends capacity on market direction.

**Fig 6 — Stock-level indicators.** Median annualised volatility
{stats['ann_vol'].median()*100:.0f}%, median Sharpe {stats['sharpe'].median():.2f}, median
maximum drawdown {stats['max_dd'].median()*100:.0f}%.

**Data caveats.** (i) Back-adjusted prices are degenerate for {len(dropped)} stock(s)
({", ".join(dropped) if dropped else "none"}): the series collapses towards zero in 2019,
producing spurious returns above +600%. These stocks are excluded; for the rest,
returns are masked whenever either leg is non-positive. (ii) All {close.shape[1]} stocks trade to the end of the sample, so the
panel is survivorship-biased and out-of-sample results are an upper bound.
"""
    (REP / "EDA_notes.md").write_text(note, encoding="utf-8")

    print("\n  tables -> results/tables/")
    print("  note   -> reports/EDA_notes.md\n")
    print(over.to_string(index=False))


if __name__ == "__main__":
    main()




