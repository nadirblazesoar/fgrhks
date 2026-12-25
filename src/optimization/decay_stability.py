"""
Decay stability across market regimes (first follow-up experiment).

Question
    The learnable-parameter experiment found that the decay family pushes lambda to
    its upper bound (0.999) and improves both validation and test IC. That could be a
    genuine property of the data, or one lucky window. This module refits the decay
    parameter on a sequence of rolling windows and asks three things:

        1. **Is the learned decay stable?**  lambda* per window, its spread, and how
           often it sits on a bound.
        2. **Does it transfer?**  lambda* from window k applied to window k+1, against
           the human lambda = 0.90 on the same period.
        3. **Do IC and RankIC agree?**  both are reported, because a factor can rank
           well while having little linear relation (and vice versa).

Design
    * rolling 3-year training window, 1-year validation window, step 1 year;
    * lambda is searched on a fixed grid (deterministic: no optimiser noise, and the
      same grid for every window, so differences are not artefacts of the fit);
    * orientation comes from the training window of that fold and is applied
      unchanged to the validation window;
    * the human baseline (lambda = 0.90) is evaluated on exactly the same rows.

Note on periods: windows 5-7 have their validation year inside the project's official
test period. This is a descriptive stability study, not model selection, so nothing
here feeds back into the main experiment; the subset with validation before 2023 is
reported separately as the clean view.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import metrics as M
from factors.base import decay_sum
from optimization.learnable import specs as learnable_specs

LAMBDA_GRID = tuple(np.round(np.arange(0.30, 1.0, 0.025), 4))
TRAIN_YEARS = 3
FAMILIES = ("decay_ret", "decay_absret", "decay_amp", "rel_vol_mean")
HUMAN_LAMBDA = 0.90


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------
def windows(data) -> list[dict]:
    """Rolling (train, valid) pairs of one year each, step one year."""
    years = sorted(set(data.dates.year))
    out = []
    for y in years:
        valid_year = y
        train_years = [yy for yy in years if valid_year - TRAIN_YEARS <= yy < valid_year]
        if len(train_years) < TRAIN_YEARS:
            continue
        out.append({"name": f"train{train_years[0]}-{train_years[-1]}_valid{valid_year}",
                    "train_years": train_years, "valid_year": valid_year})
    return out


def _slice(data, years: list[int] | int) -> dict:
    """Rows and mask for the given calendar year(s), restricted to usable samples."""
    years = [years] if isinstance(years, int) else years
    dates = data.dates
    in_years = np.isin(dates.year, years)
    frame = data.masks["sample_ok"] & pd.DataFrame(
        np.repeat(in_years[:, None], len(data.stocks), axis=1),
        index=dates, columns=data.stocks)
    rows = np.where(frame.values.any(axis=1))[0]
    return {"rows": rows, "mask": frame.values[rows]}


def _ic(factor, label, period: dict, method: str) -> float:
    ic = M.cross_sectional_ic(factor[period["rows"]], label[period["rows"]],
                              period["mask"], method=method)
    return float(np.nanmean(ic)) if np.isfinite(ic).any() else np.nan


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(data, families: list[str] | None = None,
        lambdas=LAMBDA_GRID) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    families = families or list(FAMILIES)
    label = data.label()
    wins = windows(data)
    spec_map = learnable_specs()

    rows, transfer = [], []
    for family in families:
        spec = spec_map[family]
        frame = data.series_frame(spec["series"])
        window_len = spec["window"]
        factors = {lam: decay_sum(frame, window_len, lam).values.astype(np.float32)
                   for lam in lambdas}
        base = decay_sum(frame, window_len, HUMAN_LAMBDA).values.astype(np.float32)

        for k, win in enumerate(wins, 1):
            tr = _slice(data, win["train_years"])
            va = _slice(data, win["valid_year"])
            # Orientation is fixed once per fold by the HUMAN factor on that fold's
            # training window. Using the human orientation means a learned lambda is
            # never credited for flipping the factor's economic direction.
            sign = M.fix_sign(_ic(base, label, tr, "spearman"))

            scored = []
            for lam in lambdas:
                f = factors[lam]
                scored.append({
                    "lambda": lam,
                    "rank_ic_train": sign * _ic(f, label, tr, "spearman"),
                    "rank_ic_valid": sign * _ic(f, label, va, "spearman"),
                    "ic_train": sign * _ic(f, label, tr, "pearson"),
                    "ic_valid": sign * _ic(f, label, va, "pearson"),
                })
            sc = pd.DataFrame(scored)
            best = sc.loc[sc["rank_ic_valid"].idxmax()]   # aligned: higher is better
            lam_star = float(best["lambda"])

            nxt = wins[k] if k < len(wins) else None
            next_rank = np.nan
            next_base_rank = np.nan
            if nxt is not None:
                nx = _slice(data, nxt["valid_year"])
                next_rank = M.fix_sign(_ic(base, label, tr, "spearman")) * \
                    _ic(factors[lam_star], label, nx, "spearman")
                next_base_rank = M.fix_sign(_ic(base, label, tr, "spearman")) * \
                    _ic(base, label, nx, "spearman")
                transfer.append({"family": family, "from_window": win["name"],
                                 "to_year": nxt["valid_year"], "lambda": lam_star,
                                 "rank_ic_next": next_rank,
                                 "rank_ic_next_baseline": next_base_rank,
                                 "gain_vs_baseline": next_rank - next_base_rank})

            rows.append({
                "family": family, "window": win["name"], "fold": k,
                "train_years": f"{win['train_years'][0]}-{win['train_years'][-1]}",
                "valid_year": win["valid_year"],
                "lambda_star": lam_star,
                "on_bound": bool(lam_star in (min(lambdas), max(lambdas))),
                "sign": sign,
                "rank_ic_train": best["rank_ic_train"],
                "rank_ic_valid": best["rank_ic_valid"],
                "ic_train": best["ic_train"],
                "ic_valid": best["ic_valid"],
                "rank_ic_valid_baseline": sign * _ic(base, label, va, "spearman"),
                "ic_valid_baseline": sign * _ic(base, label, va, "pearson"),
                "valid_year_in_test_period": bool(win["valid_year"] >= 2023),
            })

    df = pd.DataFrame(rows)
    tr_df = pd.DataFrame(transfer)
    return df, tr_df, summarise(df, tr_df)


def summarise(df: pd.DataFrame, transfer: pd.DataFrame) -> str:
    lines = ["decay stability across rolling windows", "=" * 60,
             f"lambda grid {min(LAMBDA_GRID)} .. {max(LAMBDA_GRID)}, "
             f"human reference {HUMAN_LAMBDA}"]

    for family, g in df.groupby("family"):
        g = g.sort_values("fold")
        lines.append(f"\n{family}")
        cols = ["fold", "train_years", "valid_year", "lambda_star", "on_bound",
                "rank_ic_valid", "rank_ic_valid_baseline", "ic_valid"]
        lines.append(g[cols].round(4).to_string(index=False))
        lam = g["lambda_star"].values
        lines.append(f"  lambda: mean {lam.mean():.3f} | std {lam.std(ddof=1):.3f} | "
                     f"range {lam.min():.3f}-{lam.max():.3f} | "
                     f"on bound {int(g['on_bound'].sum())}/{len(g)}")
        d = (g["rank_ic_valid"] - g["rank_ic_valid_baseline"])
        lines.append(f"  rank IC vs human baseline: mean gain {d.mean():+.4f} | "
                     f"improved {int((d > 0).sum())}/{len(d)} | "
                     f"IC and RankIC sign agreement "
                     f"{int((np.sign(g['rank_ic_valid']) == np.sign(g['ic_valid'])).sum())}/{len(g)}")

    clean = df[~df["valid_year_in_test_period"]]
    if not clean.empty:
        lines.append("\nclean view: validation year before the official test period")
        for family, g in clean.groupby("family"):
            lam = g["lambda_star"].values
            d = g["rank_ic_valid"] - g["rank_ic_valid_baseline"]
            lines.append(f"  {family:<14s} lambda std {lam.std(ddof=1):.3f} | "
                         f"mean {lam.mean():.3f} | gain vs baseline {d.mean():+.4f} | "
                         f"improved {int((d > 0).sum())}/{len(d)}")

    if not transfer.empty:
        lines.append("\ntransfer: lambda* from fold k applied to fold k+1")
        for family, g in transfer.groupby("family"):
            lines.append(f"  {family:<14s} mean gain vs human baseline "
                         f"{g['gain_vs_baseline'].mean():+.4f} | "
                         f"beat baseline {int((g['gain_vs_baseline'] > 0).sum())}/{len(g)}")
    lines.append("\nreading: a stable lambda across folds means the parameter is a property "
                 "of the data; a wide spread means it is fitted to the regime, and the "
                 "transfer row says whether that regime estimate survives the next year.")
    return "\n".join(lines)


