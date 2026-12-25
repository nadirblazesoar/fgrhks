# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Three ways to score one selected factor set: equal, IC-weighted, MLP-learned.

The set is fixed by the selection experiment. What differs here is only how the k
members are mixed into a single cross-sectional score, so the comparison isolates the
weighting rule:

    EW    w_i = 1/k                     no information beyond membership
    ICW   w_i proportional to |IC_i|     the training-period information of each member
    MLP   score = f(z_1..z_k)           a non-linear combiner fitted on training rows

`ICW` is the classic "more predictive factor gets more weight" rule and is estimated
from one number per factor, so it cannot overfit much; the MLP spends
(hidden*(k+1) + 1) parameters and can overfit a lot. That contrast is the point.

All three consume the same aligned z-scores, so the equal-weight arm reproduces the
selection-only baseline exactly and every other arm is a deviation from it.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from training.trainer import Trainer


# ---------------------------------------------------------------------------
# Linear rules
# ---------------------------------------------------------------------------
def equal_weights(names: list[str]) -> np.ndarray:
    k = len(names)
    return np.full(k, 1.0 / k, dtype=np.float64)


def ic_weights(pool, names: list[str], column: str = "rank_ic") -> np.ndarray:
    """
    Weight proportional to the member's own training-period information.

    `pool.stats` holds the *signed* training RankIC, and the z-scores are already
    sign-aligned, so the weights are non-negative and sum to one. `column="rank_icir"`
    gives the risk-adjusted variant.
    """
    s = np.array([abs(float(pool.stats[n][column])) for n in names], dtype=np.float64)
    if not np.isfinite(s).all() or s.sum() <= 0:
        return equal_weights(names)
    return s / s.sum()


def linear_score(pool, names: list[str], w: np.ndarray) -> np.ndarray:
    """Weighted sum of the aligned z-scores, (T, N)."""
    total = None
    for wi, n in zip(w, names):
        total = wi * pool.z[n] if total is None else total + wi * pool.z[n]
    return total.astype(np.float32)


# ---------------------------------------------------------------------------
# Learned rule
# ---------------------------------------------------------------------------
class LearnableMLP(nn.Module):
    """
    Per-stock MLP over the k aligned z-scores, output = one cross-sectional score.

    Only the *ranking* of the output matters, so the network has no reason to fit the
    level: the training objective is the Pearson proxy against the rank-Gaussian label,
    which is invariant to any per-date affine transform of the output. That makes this
    arm a learned ranking rule rather than a return forecasting model.
    """

    def __init__(self, z: list[np.ndarray], hidden: int = 16, seed: int = 0):
        super().__init__()
        if not z:
            raise ValueError("empty factor set")
        self.k = len(z)
        self.dim = np.shape(z[0])
        # views on the pool arrays: no copy, and nothing to serialise in state_dict
        self.Z = [torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
                  for a in z]
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(self.k, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, rows: torch.Tensor):
        x = torch.stack([Zi[rows] for Zi in self.Z], dim=-1)   # (B, N, k)
        out = self.net(x).squeeze(-1)                          # (B, N)
        # Trainer expects a weight vector for its optional penalty; this arm has none
        return out, torch.zeros((), device=out.device, dtype=out.dtype)

    @torch.no_grad()
    def factor_values(self, rows: np.ndarray, batch: int = 128) -> np.ndarray:
        self.eval()
        out = []
        for start in range(0, len(rows), batch):
            chunk = torch.as_tensor(rows[start:start + batch], dtype=torch.long)
            f, _ = self.forward(chunk)
            out.append(f.cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.empty((0, self.dim[1]))

    @torch.no_grad()
    def weights(self) -> torch.Tensor:
        return torch.zeros((), device=self.net[0].weight.device)


# A slightly larger step than the linear arms: the tanh layer starts near zero slope.
MLP_TUNE = {"lr": 1e-3, "epochs": 300, "eval_every": 5, "patience": 40,
            "batch": 128, "weight_decay": 0.0}


def train_mlp(pool, names: list[str], data, ev, hidden: int = 16, seed: int = 0,
              **overrides) -> dict:
    """Fit the MLP combiner on training rows, early-stopped on validation RankIC."""
    cfg = {**MLP_TUNE, **overrides}
    model = LearnableMLP([pool.z[n] for n in names], hidden=hidden, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                                weight_decay=cfg["weight_decay"])
    trainer = Trainer(model, ev, data.label_z(), data.period("train")["rows"],
                      n_dates=len(data.dates),
                      rows_valid=data.period("valid")["rows"],
                      lr=cfg["lr"], batch=cfg["batch"], epochs=cfg["epochs"],
                      patience=cfg["patience"], eval_every=cfg["eval_every"],
                      reg_param=0.0, reg_smooth=0.0, baseline_weights=None,
                      seed=seed, verbose=False)
    # Trainer builds its own optimiser; hand it ours so the weight decay applies
    trainer.opt = optimizer
    t0 = time.time()
    fit = trainer.fit()
    all_rows = np.arange(len(data.dates))
    score = ev.expand(all_rows, model.factor_values(all_rows),
                      n_dates=len(data.dates))
    n_params = sum(p.numel() for p in model.parameters())
    return {"score": score.astype(np.float32), "best_epoch": fit["best_epoch"],
            "best_valid_ic": float(fit["best_valid_ic"]),
            "seconds": time.time() - t0, "n_params": int(n_params),
            "seed": seed, "history": fit["history"]}


# ---------------------------------------------------------------------------
# Residual variant: start exactly at the equal-weight prior
# ---------------------------------------------------------------------------
def shrink_weights(w: np.ndarray, lam: float) -> np.ndarray:
    """Convex combination of a weight vector with the equal-weight prior."""
    k = len(w)
    return (1.0 - lam) * np.asarray(w, dtype=np.float64) + lam * np.full(k, 1.0 / k)


class LearnableResidual(nn.Module):
    """
    ``F = beta * mean_k(z_k) + g(z)`` with ``g`` initialised to exactly zero.

    The plain MLP starts from a random function, so it has to spend its first epochs
    rediscovering the equal-weight composite and has no prior to fall back on. This
    model starts *at* the prior (``beta=1``, ``g=0``) and can only improve on it, which
    makes the question "does the nonlinearity add anything" answerable: if training
    leaves ``beta`` near one and ``g`` near zero, the answer is no, and that is a
    property of the data rather than of the optimiser.

    The nonlinear path is returned as the "weight vector" so the trainer's squared
    penalty applies to it: with ``reg_param=lam`` the model is pushed to spend its
    degrees of freedom only where the validation period pays for them.
    """

    def __init__(self, z: list[np.ndarray], hidden: int = 16, dropout: float = 0.0,
                 seed: int = 0):
        super().__init__()
        self.k = len(z)
        self.dim = np.shape(z[0])
        self.Z = [torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
                  for a in z]
        torch.manual_seed(seed)
        self.beta = nn.Parameter(torch.ones(1))
        self.net = nn.Sequential(nn.Linear(self.k, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)
        self.dropout = dropout

    def _inputs(self, rows: torch.Tensor) -> torch.Tensor:
        x = torch.stack([Zi[rows] for Zi in self.Z], dim=-1)
        if self.dropout > 0 and self.training:
            x = torch.nn.functional.dropout(x, p=self.dropout)
        return x

    def forward(self, rows: torch.Tensor):
        x = self._inputs(rows)
        base = x.mean(dim=-1)
        g = self.net(x).squeeze(-1)
        w_nl = torch.cat([p.reshape(-1) for p in self.net.parameters()])
        return self.beta * base + g, w_nl

    @torch.no_grad()
    def factor_values(self, rows: np.ndarray, batch: int = 128) -> np.ndarray:
        self.eval()
        out = []
        for start in range(0, len(rows), batch):
            chunk = torch.as_tensor(rows[start:start + batch], dtype=torch.long)
            f, _ = self.forward(chunk)
            out.append(f.cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.empty((0, self.dim[1]))

    @torch.no_grad()
    def weights(self) -> torch.Tensor:
        return torch.cat([p.reshape(-1) for p in self.net.parameters()])

    @torch.no_grad()
    def decomposition(self) -> dict:
        """How far training moved away from the equal-weight prior."""
        return {"beta": float(self.beta.item()),
                "nonlinear_norm": float(self.weights().pow(2).sum().sqrt().item())}


def train_residual(pool, names: list[str], data, ev, hidden: int = 16,
                   dropout: float = 0.0, lam_nl: float = 0.0, seed: int = 0,
                   lr: float = 1e-3, epochs: int = 400, patience: int = 40,
                   eval_every: int = 5, weight_decay: float = 0.0) -> dict:
    """Fit the residual model; ``lam_nl`` penalises the nonlinear path only."""
    model = LearnableResidual([pool.z[n] for n in names], hidden=hidden,
                              dropout=dropout, seed=seed)
    n_nl = model.weights().numel()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                weight_decay=weight_decay)
    trainer = Trainer(model, ev, data.label_z(), data.period("train")["rows"],
                      n_dates=len(data.dates),
                      rows_valid=data.period("valid")["rows"],
                      lr=lr, batch=128, epochs=epochs, patience=patience,
                      eval_every=eval_every,
                      reg_param=lam_nl, reg_smooth=0.0,
                      baseline_weights=np.zeros(n_nl, dtype=np.float32),
                      seed=seed, verbose=False)
    trainer.opt = optimizer
    t0 = time.time()
    fit = trainer.fit()
    all_rows = np.arange(len(data.dates))
    score = ev.expand(all_rows, model.factor_values(all_rows),
                      n_dates=len(data.dates))
    return {"score": score.astype(np.float32), "best_epoch": fit["best_epoch"],
            "best_valid_ic": float(fit["best_valid_ic"]),
            "seconds": time.time() - t0, "seed": seed,
            "n_params": int(sum(p.numel() for p in model.parameters())),
            **model.decomposition(), "history": fit["history"]}
