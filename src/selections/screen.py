"""
Orchestration of the selection experiment (README Step 3).

The question this module answers
    "Does de-duplication and screening add more out-of-sample value than optimising the
    parameters did?" The second group of experiments improved individual factors; this
    compares that gain against simply choosing the right subset of factors.

Factor sets compared
    A  all original factors                          the reference
    B  A after correlation de-duplication
    C  A after significance / stability screening
    D  A after de-duplication and screening          the conventional pipeline
    E  greedy forward selection on validation
    F  all factors with grid-optimised parameters
    G  F after de-duplication and screening
    H  the learnable families, original parameters
    I  the learnable families, learnable weights
    J  H after de-duplication and screening

Cost discipline
    Every factor's statistics and aligned z-score are computed **once** into a pool and
    then reused by all sets. Recomputing them per set makes the experiment an order of
    magnitude more expensive for identical numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation.evaluator import Evaluator
from optimization import learnable as learn
from optimization import param_families as pf
from selections import ablation, dedup, filter as flt, stats

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "optimization"
FACTORS_NPZ = ROOT / "data" / "processed" / "factors.npz"
FACTORS_NPY = ROOT / "data" / "processed" / "factors.npy"

DEDUP_THRESHOLD = 0.85
FDR_Q = 0.10
MIN_ICIR = 0.05
MIN_STABILITY = 0.60


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_library() -> dict[str, np.ndarray]:
    """
    Factor library as name -> array.

    Prefers the uncompressed .npy mirror and memory-maps it: the array is 573 MB and
    copying it into RAM exhausts memory on this machine. The slices are read-only views,
    which is all the selection code needs.
    """
    if FACTORS_NPY.exists():
        X = np.load(FACTORS_NPY, mmap_mode="r")
        names = list(np.load(FACTORS_NPZ, allow_pickle=False)["names"])
        return {n: X[i] for i, n in enumerate(names)}
    z = np.load(FACTORS_NPZ, allow_pickle=False)
    return {n: z["X"][i] for i, n in enumerate(z["names"])}


def grid_optimised(data) -> dict[str, np.ndarray]:
    """Rebuild the grid-search winners as factors."""
    path = RESULTS / "grid" / "selected_params.json"
    if not path.exists():
        return {}
    chosen = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for family, rec in chosen.items():
        try:
            out[family] = pf.by_name(family).compute(
                data.base, rec["params"]).values.astype(np.float32)
        except Exception:
            continue
    return out


def learnable_optimised(data, method: str = "decay") -> dict[str, np.ndarray]:
    """Rebuild the learnable winners with the learned weight vectors (numpy only)."""
    path = RESULTS / "learnable" / "weights.npz"
    if not path.exists():
        return {}
    z = np.load(path)
    from selections.composite import weighted_sum
    specs = learn.specs()
    out = {}
    for key in z.files:
        family, _, m = key.partition("__")
        if m != method or family not in specs:
            continue
        out[family] = weighted_sum(data.series(specs[family]["series"]), z[key])
    return out


# ---------------------------------------------------------------------------
# Pool: one computation per factor
# ---------------------------------------------------------------------------
class Pool:
    """Per-factor statistics and aligned z-scores, computed once and reused."""

    def __init__(self, data, ev: Evaluator):
        self.data = data
        self.ev = ev
        self.label = data.label()
        self.mask = data.masks["sample_ok"].values
        self.train = data.period("train")
        self.stats: dict[str, pd.Series] = {}
        self.z: dict[str, np.ndarray] = {}
        self.factor: dict[str, np.ndarray] = {}   # raw values, views for the library
        self.group: dict[str, str] = {}

    def add(self, name: str, factor: np.ndarray, group: str = "") -> None:
        """
        Compute everything once: one IC pass feeds both the statistics table and the
        stability index, and the aligned z-score is cached for the composites.
        """
        if name in self.stats:
            return
        import metrics as M
        pear, rank = stats.dual_ic_series(factor, self.label, self.train)
        r = M.perf(rank)
        s = {"factor": name, "group": group,
             "rank_ic": r["ic"], "rank_icir": r["icir"], "t_nw": r["t_nw"],
             "hit": r["pos"], "n_dates": r["n"], "ic": M.perf(pear)["ic"],
             "coverage": float(np.isfinite(np.asarray(factor[self.train["rows"]])[
                 self.train["mask"]]).mean())}
        sign = 1.0 if (np.isfinite(s["rank_ic"]) and s["rank_ic"] >= 0) else -1.0
        s.update({"sign": sign,
                  "rank_ic_alg": sign * s["rank_ic"],
                  "rank_icir_alg": sign * s["rank_icir"],
                  "t_nw_alg": sign * s["t_nw"],
                  "stability": stats.stability_from_series(
                      rank, self.data.dates, self.train["rows"], sign)})
        self.stats[name] = pd.Series(s)
        self.factor[name] = factor
        self.z[name] = stats.cs_zscore_np(factor, self.mask) * sign
        self.group[name] = group

    def names(self, group: str | None = None) -> list[str]:
        if group is None:
            return list(self.stats)
        return [n for n, g in self.group.items() if g == group]

    def table(self, names: list[str]) -> pd.DataFrame:
        return pd.DataFrame({n: self.stats[n] for n in names}).T


def select_sets(pool: Pool, names: list[str], verbose: bool = True,
                tag: str = "") -> dict:
    """Run the three selection mechanisms on a subset of the pool."""
    tbl = pool.table(names)
    score = tbl["rank_icir_alg"].abs()
    # raw values, not z-scores: de-duplication needs the missing cells to
    # build the common sample, while a z-score matrix has its holes filled
    # with zeros, which would corrupt the correlation matrix
    factors = {n: pool.factor[n] for n in names}

    ded = dedup.dedup(factors, pool.train, score, DEDUP_THRESHOLD)
    fil = flt.select(tbl, q=FDR_Q, min_icir=MIN_ICIR, min_stability=MIN_STABILITY)
    both = sorted(set(ded["kept"]) & set(fil["kept"]))
    if verbose:
        print(f"  [{tag}] {len(names)} factors -> dedup {len(ded['kept'])} | "
              f"filter {len(fil['kept'])} | both {len(both)}")
    return {"stats": tbl, "dedup": ded, "filter": fil,
            "dedup_kept": ded["kept"], "filter_kept": fil["kept"], "both_kept": both}


# ---------------------------------------------------------------------------
# Evaluation of a factor set
# ---------------------------------------------------------------------------
def evaluate_set(pool: Pool, names: list[str]) -> dict:
    """Composite of the aligned z-scores, then the usual out-of-sample statistics."""
    if not names:
        return {}
    import metrics as M
    score = np.mean([pool.z[n] for n in names], axis=0).astype(np.float32)
    m = pool.ev.aligned_both(score)
    period = pool.data.period("test")
    q = M.quantile_returns(score[period["rows"]], pool.label[period["rows"]],
                           period["mask"], n_groups=10)
    ls = M.long_short_stats(q, horizon=5)
    return {"n_factors": len(names),
            "rank_ic_valid": m["rank_ic_valid"], "rank_ic_test": m["rank_ic_test"],
            "ic_test": m["ic_test"],
            "ls_sharpe": ls.get("sharpe", np.nan),
            "ls_mean_bp": ls.get("mean_bp", np.nan), "ls_t": ls.get("t", np.nan)}


def period_rank_ic(pool: "Pool", names: list[str], period: str) -> float:
    """Composite rank IC on one period, used to pick k on validation."""
    if not names:
        return np.nan
    import metrics as M
    score = np.mean([pool.z[n] for n in names], axis=0).astype(np.float32)
    p = pool.data.period(period)
    ic = M.cross_sectional_ic(score[p["rows"]], pool.label[p["rows"]], p["mask"])
    return float(np.nanmean(ic)) if np.isfinite(ic).any() else np.nan


def dl_selection(pool: "Pool", data, verbose: bool = True,
                 k_grid: tuple[int, ...] = (3, 5, 8, 11, 15, 20, 30, 40, 50),
                 epochs_ae: int = 40, epochs_mlp: int = 30,
                 l1: float = 1e-2) -> dict:
    """
    Deep-learning branch of README Step 3: AutoEncoder de-duplication and a
    group-sparse selector.

    Both models read the same sign-aligned z-scores from the training period. The
    AutoEncoder produces redundancy (representation similarity); the selector produces
    importance (predictive usefulness). Selecting k for the selector is done on the
    **validation** period, so the test period stays untouched.
    """
    from selections import dedup as dd
    from selections import dl

    lib_names = pool.names("library")
    tr = data.period("train")
    va = data.period("valid")
    label_z = data.label_z()

    block_tr = dl.batch_matrix(pool.z, lib_names, tr["rows"], tr["mask"])
    valid_tr = tr["mask"]
    block_tr = dl.standardise_columns(block_tr, valid_tr)

    if verbose:
        print(f"  [dl] design matrix {block_tr.shape} "
              f"({block_tr.shape[0] * block_tr.shape[1] * block_tr.shape[2] / 1e6:.1f}M cells)")

    # ---- autoencoder: representation-level redundancy
    ae, ae_info = dl.train_autoencoder(block_tr, valid_tr, epochs=epochs_ae,
                                       verbose=verbose)
    with torch.no_grad():
        emb, err = ae.embeddings(torch.from_numpy(block_tr[valid_tr]))
    cos = pd.DataFrame(emb @ emb.T)
    norms = np.sqrt(np.diag(cos.values))
    cos = cos.div(norms, axis=0).div(norms, axis=1).fillna(0.0)
    cos.index = lib_names
    cos.columns = lib_names
    score = pool.table(lib_names)["rank_icir_alg"].abs()
    clusters_ae = dd.cluster(cos, DEDUP_THRESHOLD)
    reps_ae = dd.pick_representatives(clusters_ae, score)
    ae_kept = sorted(reps_ae.values())

    # ---- group-sparse selector: predictive usefulness
    mlp, mlp_info = dl.train_selector(block_tr, valid_tr, label_z[tr["rows"]],
                                      epochs=epochs_mlp, l1=l1, prox=2e-3,
                                      verbose=verbose)
    norms_g = np.asarray(mlp.group_norms(), dtype=float)
    zero = int((norms_g == 0).sum())
    # factors driven to exactly zero are the ones the model declines to use; they go
    # to the back of the ranking, and the k grid never reaches past the survivors
    order = [lib_names[i] for i in np.argsort(-norms_g)]
    if verbose:
        print(f"  [dl] selector kept {len(norms_g) - zero} of {len(norms_g)} factors "
              f"(group norm > 0)")

    # k is chosen on validation, never on test; the grid cannot exceed the number of
    # factors the model actually kept, otherwise "best k" would count factors whose
    # weight row is exactly zero
    survivors = len(lib_names) - zero
    curve = []
    for k in sorted({min(k, survivors) for k in k_grid} | {survivors}):
        if k <= 0 or k > survivors:
            continue
        curve.append({"k": k, "valid_rank_ic": period_rank_ic(pool, order[:k], "valid")})
    curve = pd.DataFrame(curve)
    best_k = int(curve.loc[curve["valid_rank_ic"].idxmax(), "k"]) if not curve.empty else 0

    if verbose:
        print(f"  [dl] AE dedup {len(lib_names)} -> {len(ae_kept)}; "
              f"selector best k={best_k} (validation rank IC "
              f"{curve['valid_rank_ic'].max():+.4f})")

    sets = {
        "K_ae_dedup": ae_kept,
        "K_ae_dedup_filter": [n for n in ae_kept if n in set(
            flt.select(pool.table(lib_names), q=FDR_Q, min_icir=MIN_ICIR,
                       min_stability=MIN_STABILITY)["kept"])],
        "L_grouplasso_topk": order[:best_k],
    }
    info = {"ae_info": ae_info, "ae_error": float(err[0]),
            "n_zero_groups": zero,
            "clusters_ae": clusters_ae, "cos": cos,
            "group_norms": pd.Series(norms_g, index=lib_names).sort_values(ascending=False),
            "k_curve": curve, "best_k": best_k, "mlp_info": mlp_info,
            "order": order}
    return {"sets": sets, "info": info}


def run(data, ev: Evaluator, verbose: bool = True, use_dl: bool = True) -> dict:
    """Full selection experiment."""
    pool = Pool(data, ev)
    library = load_library()
    for name, f in library.items():
        pool.add(name, f, "library")

    optim = grid_optimised(data)
    for name, f in optim.items():
        pool.add(f"G::{name}", f, "grid")
    learned = learnable_optimised(data)
    for name, f in learned.items():
        pool.add(f"I::{name}", f, "learn")
    if verbose:
        print(f"pool {len(pool.stats)} factors: library {len(library)}, "
              f"grid-optimised {len(optim)}, learnable-optimised {len(learned)}")

    # learnable family -> registered library factor name
    fam_lib = {}
    for family in learn.specs():
        try:
            reg = pf.by_name(family).registered
        except KeyError:
            continue
        if reg in pool.stats:
            fam_lib[family] = reg
    if verbose:
        print(f"learnable families found in library: {len(fam_lib)}")

    lib_names = pool.names("library")
    sel_all = select_sets(pool, lib_names, verbose, "library")
    sel_opt = (select_sets(pool, pool.names("grid"), verbose, "grid") if optim else {})
    fam_names = list(fam_lib.values())
    sel_fam = (select_sets(pool, fam_names, verbose, "learn-family") if fam_names else {})

    if verbose:
        print("  greedy forward selection (validation):")
    greedy = ablation.greedy({n: pool.z[n] for n in lib_names}, pool.label,
                             data.period("valid"), max_steps=20)

    dl_out = None
    if use_dl:
        dl_out = dl_selection(pool, data, verbose=verbose)

    sets = {
        "A_original_all": lib_names,
        "B_dedup": sel_all["dedup_kept"],
        "C_filter": sel_all["filter_kept"],
        "D_dedup_filter": sel_all["both_kept"],
        "E_greedy": greedy["selected"],
    }
    if optim:
        sets["F_grid_optim_all"] = pool.names("grid")
        sets["G_grid_optim_selected"] = sel_opt["both_kept"]  # already prefixed
    if fam_names:
        sets["H_learn_family_original"] = fam_names
        sets["I_learn_family_optimised"] = pool.names("learn")  # already prefixed
        sets["J_learn_family_selected"] = sel_fam["both_kept"]

    if dl_out is not None:
        sets.update({k: v for k, v in dl_out["sets"].items() if v})

    rows = {name: evaluate_set(pool, names) for name, names in sets.items() if names}
    table = pd.DataFrame(rows).T
    if "A_original_all" in table.index:
        for col in ("rank_ic_valid", "rank_ic_test", "ic_test", "ls_sharpe"):
            table[f"d_{col}"] = table[col] - table.loc["A_original_all", col]

    return {"table": table, "selection_all": sel_all, "selection_optim": sel_opt,
            "selection_family": sel_fam, "greedy": greedy, "pool": pool, "sets": sets,
            "dl": dl_out}


def summarise(out: dict) -> str:
    """Readable report: comparison table, greedy path and factor bookkeeping."""
    df = out["table"]
    lines = ["factor selection experiment", "=" * 72,
             "\n[1] composite score by factor set "
             "(selection and signs from training / validation only)"]
    cols = ["n_factors", "rank_ic_valid", "rank_ic_test", "ic_test", "ls_sharpe", "ls_t"]
    lines.append(df[[c for c in cols if c in df.columns]].round(4).to_string())

    if "d_rank_ic_test" in df.columns:
        lines.append("\n[2] change in test RankIC relative to A_original_all")
        lines.append(df["d_rank_ic_test"].dropna().sort_values(ascending=False)
                     .round(4).to_string())

    g = out["greedy"]
    lines.append(f"\n[3] greedy forward selection: {g['n_steps']} steps, "
                 f"validation composite RankIC {g['final_ic']:+.4f}")
    for row in g["path"][:12]:
        lines.append(f"    {row['step']:2d}. {row['factor']:<28s} "
                     f"IC {row['composite_ic']:+.4f} (marginal {row['marginal']:+.4f})")

    sa = out["selection_all"]
    counts = sa["filter"]["counts"]
    lines.append("\n[4] factor counts (78-factor library)")
    lines.append(f"    de-duplication |rho|>{DEDUP_THRESHOLD}: "
                 f"{len(sa['dedup']['dropped'])} removed, "
                 f"{len(sa['dedup']['kept'])} kept")
    lines.append(f"    screening: fdr {counts['dropped_fdr']}, size "
                 f"{counts['dropped_size']}, stability {counts['dropped_stability']} "
                 f"(overlapping), kept {counts['kept']}")
    lines.append(f"    union of both rules: {len(sa['both_kept'])} factors")

    if out.get("dl"):
        info = out["dl"]["info"]
        lines.append("\n[5] deep-learning branch")
        lines.append(f"    AutoEncoder: latent {info['ae_info']['latent']}, "
                     f"train MSE {info['ae_error']:.4f}, "
                     f"kept {len(out['dl']['sets']['K_ae_dedup'])} of 78 after "
                     f"embedding-based clustering")
        lines.append(f"    Group-lasso selector: k chosen on validation = {info['best_k']}")
        lines.append("    validation curve (top-k by group norm):")
        lines.append(info["k_curve"].round(4).to_string(index=False))
        lines.append("    top 10 factors by group norm: "
                     + ", ".join(info["group_norms"].index[:10]))

    lines.append("\n[6] reading")
    lines.append("    F is 'tune everything', D is 'choose the subset'. Compare their")
    lines.append("    d_rank_ic_test: whichever is larger on the test period answered")
    lines.append("    the question. G and J repeat the comparison inside the optimised")
    lines.append("    sets, where parameter gain and selection gain are separated.")
    return "\n".join(lines)



