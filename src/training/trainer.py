# free signals: https://194-242-56-10.sslip.io/m/gh
"""
Training loop for learnable factors.

The objective is a differentiable proxy for the evaluation metric:

    loss = - mean_over_dates Pearson(z_F, z_label) + lambda_param * |w - w0|^2
                                                   + lambda_smooth * |diff w|^2

Why a proxy: RankIC contains a ranking operation and is not differentiable. The
label is already mapped to a cross-sectional normal quantile (see data.labels),
so a Pearson correlation against it behaves like a linearised rank correlation.
The proxy is **only** used to obtain gradients; every reported number comes from
the real rank IC computed by evaluation.Evaluator, and the script reports how
closely the proxy tracks the achieved IC.

Early stopping uses the validation rank IC, never the training loss: the loss and
the metric are not the same object, and selecting on the loss is how a model ends
up looking good while ranking poorly.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from models.factor_layer import LearnableFactor, penalty_deviation, penalty_smooth


def batch_corr(f_mat: torch.Tensor, z_mat: torch.Tensor,
               mask: torch.Tensor) -> torch.Tensor:
    """
    Pearson correlation per date between the factor and the (already ranked)
    label, computed only over the masked stocks. Returns (B,).

    Dates on which either side has no cross-sectional variation get a correlation of
    exactly zero instead of NaN. A date like that is real — the window of a factor set
    can be entirely inside its own warm-up, so every member is blank and the composite
    is constant — and it carries no information, but the naive form ``cov / (sf*sz)``
    makes its gradient ``0 * inf = NaN`` through ``sqrt``, which poisons every
    parameter in one step. Clamping the *squared* sums before the square root keeps the
    backward pass finite, and zeroing the uninformative dates keeps them out of the
    mean. For any date with variation both changes are exact no-ops.
    """
    w = mask.to(f_mat.dtype)
    n = w.sum(dim=1).clamp_min(2.0)
    f = f_mat * w
    z = z_mat * w
    mf = f.sum(dim=1) / n
    mz = z.sum(dim=1) / n
    fc = (f_mat - mf[:, None]) * w
    zc = (z_mat - mz[:, None]) * w
    cov = (fc * zc).sum(dim=1)
    sf2 = fc.pow(2).sum(dim=1)
    sz2 = zc.pow(2).sum(dim=1)
    eps = 1e-12
    sf = sf2.clamp_min(eps).sqrt()
    sz = sz2.clamp_min(eps).sqrt()
    corr = cov / (sf * sz)
    ok = (sf2 > eps) & (sz2 > eps)
    return torch.where(ok, corr, torch.zeros_like(corr))


class Trainer:
    """Trains a LearnableFactor against a rank-transformed label."""

    def __init__(self, model: LearnableFactor, evaluator, label_z: np.ndarray,
                 rows_train: np.ndarray, n_dates: int,
                 rows_valid: np.ndarray | None = None,
                 lr: float = 0.1, batch: int = 128, epochs: int = 150,
                 patience: int = 20, eval_every: int = 10,
                 reg_param: float = 0.0, reg_smooth: float = 0.0,
                 baseline_weights: np.ndarray | None = None,
                 seed: int = 0, verbose: bool = False):
        self.model = model
        self.evaluator = evaluator
        self.rows_train = np.asarray(rows_train)
        # the validation rows are what early stopping is measured on; they are
        # disjoint from the training rows by construction of the split
        self.rows_valid = (np.asarray(rows_valid) if rows_valid is not None
                           else self.rows_train)
        self._valid_score_cache: tuple[int, float] | None = None
        self.batch = batch
        self.epochs = epochs
        self.patience = patience
        self.eval_every = eval_every
        self.reg_param = reg_param
        self.reg_smooth = reg_smooth
        self.verbose = verbose
        self.seed = seed

        torch.manual_seed(seed)
        np.random.seed(seed)

        self.z = torch.from_numpy(np.nan_to_num(label_z, nan=0.0))
        self.mask = torch.from_numpy(np.isfinite(label_z))
        self.w0 = (torch.from_numpy(baseline_weights).float()
                   if baseline_weights is not None else None)
        self.n_dates = n_dates
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)
        self.history: list[dict] = []

    # ------------------------------------------------------------------ loss
    def _loss(self, rows: torch.Tensor):
        f, w = self.model(rows)
        corr = batch_corr(f, self.z[rows], self.mask[rows])
        loss = -corr.mean()
        penalty = torch.zeros((), dtype=loss.dtype)
        if self.reg_param > 0:
            penalty = penalty + self.reg_param * penalty_deviation(w, self.w0)
        if self.reg_smooth > 0:
            penalty = penalty + self.reg_smooth * penalty_smooth(w)
        return loss + penalty, corr.mean().detach()

    def _proxy(self) -> float:
        """Mean training proxy correlation, for diagnostics only."""
        self.model.eval()
        vals = []
        with torch.no_grad():
            for start in range(0, len(self.rows_train), 512):
                rows = torch.as_tensor(self.rows_train[start:start + 512], dtype=torch.long)
                f, _ = self.model(rows)
                vals.append(batch_corr(f, self.z[rows], self.mask[rows]).mean().item())
        self.model.train()
        return float(np.mean(vals)) if vals else float("nan")

    # ------------------------------------------------------- loss decomposition
    def loss_components(self) -> dict:
        """
        Split the final objective into its parts, on the training rows.

        This is the audit that answers "is the regularisation actually doing
        anything": the penalty is only meaningful if its magnitude is comparable to
        the correlation term it competes with.
        """
        self.model.eval()
        with torch.no_grad():
            corr = self._proxy()
            w = self.model.weights()
            dev = penalty_deviation(w, self.w0).item()
            smooth = penalty_smooth(w).item()
        self.model.train()
        return {"corr": corr,
                "neg_corr": -corr,
                "penalty_dev": dev,
                "penalty_smooth": smooth,
                "reg_param": self.reg_param,
                "reg_smooth": self.reg_smooth,
                "weighted_penalty": self.reg_param * dev + self.reg_smooth * smooth,
                "total": -corr + self.reg_param * dev + self.reg_smooth * smooth}

    # ------------------------------------------------------------------- fit
    def fit(self) -> dict:
        t0 = time.time()
        best_score, best_state, best_epoch, bad = -np.inf, None, 0, 0
        self.model.train()

        for epoch in range(1, self.epochs + 1):
            order = np.random.permutation(self.rows_train)
            losses = []
            for start in range(0, len(order), self.batch):
                rows = torch.as_tensor(order[start:start + self.batch], dtype=torch.long)
                loss, _ = self._loss(rows)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                losses.append(loss.item())

            if epoch % self.eval_every == 0 or epoch == self.epochs:
                # score on the validation rows, not the training rows: expanding
                # training-row values and then looking at validation dates would
                # only ever compare NaNs
                f_val = self.model.factor_values(self.rows_valid)
                factor = self.evaluator.expand(self.rows_valid, f_val,
                                               n_dates=self.n_dates)
                ic = self.evaluator.ic(factor, "valid")
                score = float(np.nanmean(ic)) if np.isfinite(ic).any() else -np.inf
                self.model.train()
                self.history.append({"epoch": epoch,
                                     "loss": float(np.mean(losses)),
                                     "proxy": self._proxy(),
                                     "valid_ic": float(score)})
                self.model.train()
                if self.verbose:
                    print(f"    epoch {epoch:3d} loss {np.mean(losses):+.4f} "
                          f"valid IC {score:+.4f}")
                if score > best_score + 1e-5:
                    best_score, best_epoch, bad = score, epoch, 0
                    best_state = copy.deepcopy(self.model.state_dict())
                else:
                    bad += 1
                    if bad * self.eval_every >= self.patience:
                        break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return {"best_epoch": best_epoch, "best_valid_ic": best_score,
                "epochs_run": len(self.history), "seconds": time.time() - t0,
                "history": self.history}



