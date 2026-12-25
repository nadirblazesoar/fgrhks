# free signals: https://194-242-56-10.sslip.io/m/gh
"""
Shared helpers for the experiment runners that read the selection outputs.

Three runners (run_consistency, run_combine, run_weight_diag) rebuild the same two
objects from `results/selections/`: the membership of the selected factor sets and a
factor pool restricted to the factors the experiment touches.  Keeping one copy here
means the definition of "the DL set" or "the Greedy set" cannot drift between
scripts when the selection outputs are refreshed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from harness import project_path
import metrics as M

RESULTS = project_path("results")


def selection_sets() -> tuple[dict[str, list[str]], pd.Series]:
    """
    Reconstruct every factor set from the stored selection outputs.

    Returns
        sets    FULL / DL / GREEDY / INTERSECT / UNION memberships
        norms   group norms the deep-learning set was ranked by
    Nothing is re-selected here; the k of the DL set is the validation optimum
    stored in dl_k_curve.csv, so every script sees the same 11 factors.
    """
    norms = pd.read_csv(RESULTS / "selections" / "dl_group_norms.csv",
                        index_col=0).iloc[:, 0]
    k_curve = pd.read_csv(RESULTS / "selections" / "dl_k_curve.csv")
    best_k = int(k_curve.loc[k_curve["valid_rank_ic"].idxmax(), "k"])
    dl = list(norms.sort_values(ascending=False).index[:best_k])
    greedy = list(pd.read_csv(RESULTS / "selections" / "greedy_path.csv")["factor"])
    full = list(norms.index)
    inter = [n for n in dl if n in set(greedy)]
    union = dl + [g for g in greedy if g not in set(dl)]
    return {"FULL": full, "DL": dl, "GREEDY": greedy,
            "INTERSECT": inter, "UNION": union}, norms


def load_sets(keys: tuple[str, ...] = ("DL", "GREEDY")) -> dict[str, list[str]]:
    """Membership of the requested sets; the default is what the weighting runs use."""
    sets, _ = selection_sets()
    return {k: sets[k] for k in keys}


def build_pool(data, ev, names):
    """Pool with only the factors the experiment touches, to keep the run short."""
    from selections import screen
    pool = screen.Pool(data, ev)
    library = screen.load_library()
    for n in names:
        pool.add(n, library[n], "library")
    return pool


def ic_metrics(score: np.ndarray, label: np.ndarray, periods: dict) -> dict:
    """RankIC, ICIR, Newey-West t, positive share and count for every period."""
    out = {}
    for p in ("train", "valid", "test"):
        info = periods[p]
        ic = M.cross_sectional_ic(np.asarray(score[info["rows"]]),
                                  np.asarray(label[info["rows"]]), info["mask"])
        perf = M.perf(ic)
        for k in ("ic", "icir", "t_nw", "pos", "n"):
            out[f"{p}_{k}"] = perf[k]
    return out
