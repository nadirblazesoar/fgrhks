# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Deep-learning factor selection (README 6.2 and 6.3).

Two models, each answering a different question, because the README is explicit that
they are not interchangeable:

    FactorAutoEncoder   "which factors are re-expressing the same structure?"
                        Used for **de-duplication only**. The learned latent code
                        captures what the factor block has in common, which is a
                        representation similarity, not evidence that two factors are
                        substitutes for predicting returns — so the result is always
                        cross-checked against the correlation clustering.

    GroupSparseMLP      "which factors does the return prediction actually use?"
                        Used for **screening**. An MLP maps the factor cross-section to
                        the rank-Gaussian label; a group-lasso penalty is applied to the
                        first-layer weight rows, one group per input factor. A factor
                        whose group norm collapses to zero is one the model declines to
                        use, which is a predictive criterion rather than a
                        correlation one.

Both models see exactly the same inputs (sign-aligned cross-sectional z-scores from the
training period), so a difference in the outcome comes from the criterion, not the data.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------
def batch_matrix(z: dict[str, np.ndarray], names: list[str],
                 rows: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    (n_dates, n_stocks, n_factors) block for the given dates.

    `mask` must already be restricted to `rows` (the shape the evaluator uses); it is
    not the full panel mask.
    """
    block = np.stack([np.asarray(z[n])[rows] for n in names], axis=-1)
    block = np.where(mask[:, :, None], block, 0.0)
    return block.astype(np.float32)


def standardise_columns(block: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """
    Column-standardise using only the valid cells.

    The z-scores are already cross-sectionally standardised per date; this second
    scaling puts every factor on a comparable footing inside the batch, which matters
    because a group norm is comparable across groups only if the inputs are.
    """
    x = np.where(valid[:, :, None], block, np.nan)
    mu = np.nanmean(x, axis=(0, 1), keepdims=True)
    sd = np.nanstd(x, axis=(0, 1), keepdims=True)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    return np.nan_to_num((x - np.nan_to_num(mu)) / sd, nan=0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# AutoEncoder for redundancy
# ---------------------------------------------------------------------------
class FactorAutoEncoder(nn.Module):
    """Symmetric autoencoder over the factor vector of each stock-day."""

    def __init__(self, n_factors: int, latent: int | None = None,
                 hidden: int | None = None):
        super().__init__()
        latent = latent or max(2, n_factors // 6)
        hidden = hidden or max(8, n_factors // 2)
        self.encoder = nn.Sequential(
            nn.Linear(n_factors, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, n_factors))

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

    @torch.no_grad()
    def embeddings(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """
        Factor embeddings and reconstruction error.

        The first-layer encoder weights, transposed, give one vector per input factor:
        two factors that load onto the same latent directions are redundant. This is a
        representation-level statement, which is why the caller must not treat it as a
        substitutability claim.
        """
        w = self.encoder[0].weight.detach().cpu().numpy()   # (hidden, n_factors)
        recon, z = self.forward(x)
        err = float(((recon - x) ** 2).mean().item())
        return w.T, np.array([err])


def train_autoencoder(block: np.ndarray, valid: np.ndarray, epochs: int = 40,
                      lr: float = 1e-3, latent: int | None = None,
                      seed: int = 0, verbose: bool = False) -> tuple[FactorAutoEncoder, dict]:
    """Fit the AE on (stock-day, factor) pairs where the cross-section is usable."""
    torch.manual_seed(seed)
    T, N, K = block.shape
    x = block[valid]
    xt = torch.from_numpy(x)
    model = FactorAutoEncoder(K, latent=latent)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    hist = []
    n = len(x)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n)
        tot = 0.0
        for start in range(0, n, 8192):
            idx = perm[start:start + 8192]
            recon, _ = model(xt[idx])
            loss = ((recon - xt[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        hist.append({"epoch": ep, "mse": tot / n})
        if verbose and (ep % 10 == 0 or ep == epochs):
            print(f"    ae epoch {ep:3d} mse {tot / n:.4f}")
    return model, {"history": hist, "n_samples": int(n), "latent": model.encoder[-1].out_features}


# ---------------------------------------------------------------------------
# Group-sparse MLP for screening
# ---------------------------------------------------------------------------
class GroupSparseMLP(nn.Module):
    """
    MLP from the factor cross-section to the rank-Gaussian label.

    `group_norms` returns the L2 norm of each input factor's first-layer row, i.e. the
    group-lasso penalty term per group. Selecting on it is a *predictive* criterion:
    a factor the network can drop is one that does not help explain the label.
    """

    def __init__(self, n_factors: int, hidden: int = 24, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(n_factors, hidden)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.fc2(self.drop(self.act(self.fc1(x)))).squeeze(-1)

    def group_norms(self) -> np.ndarray:
        with torch.no_grad():
            return self.fc1.weight.detach().cpu().numpy().T.__abs__().sum(axis=1)


def train_selector(block: np.ndarray, valid: np.ndarray, label_z: np.ndarray,
                   epochs: int = 30, lr: float = 3e-3, l1: float = 1e-2,
                   prox: float = 2e-3, hidden: int = 24, dropout: float = 0.1,
                   seed: int = 0, verbose: bool = False) -> tuple[GroupSparseMLP, dict]:
    """
    Fit the selector with a group-lasso penalty on the first layer.

    The loss is a masked MSE against the cross-sectionally ranked label plus
    `l1 * sum_g ||W_g||_2`. Group lasso (not per-weight L1) is what makes a factor drop
    out as a block, matching the "one group per factor" structure of README 6.3.
    """
    torch.manual_seed(seed)
    T, N, K = block.shape
    # the rank-Gaussian label is NaN where the sample is unusable; the mask already
    # excludes those cells, so the values themselves must be replaced to avoid
    # NaN * 0 = NaN propagating through the masked loss
    label_z = np.nan_to_num(np.asarray(label_z, dtype=np.float32), nan=0.0)
    model = GroupSparseMLP(K, hidden=hidden, dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    dates = np.where(valid.any(axis=1))[0]
    rng = np.random.default_rng(seed)     # explicit: the global RNG made runs differ
    hist = []
    for ep in range(1, epochs + 1):
        dates = rng.permutation(dates)
        tot, cnt = 0.0, 0
        for start in range(0, len(dates), 8):
            sel = dates[start:start + 8]
            xb = torch.from_numpy(block[sel])
            yb = torch.from_numpy(label_z[sel])
            mb = torch.from_numpy(valid[sel])
            pred = model(xb)
            w = mb.to(pred.dtype)
            mse = (((pred - yb) ** 2) * w).sum() / w.sum().clamp_min(1.0)
            gn = model.fc1.weight.pow(2).sum(dim=1).sqrt().sum()
            loss = mse + l1 * gn
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            # proximal step for the group lasso: shrink each input factor's weight row
            # and set it to exactly zero once its norm falls below the threshold.
            # Without this the penalty only shrinks weights smoothly, Adam rescales the
            # gradient, and no group ever reaches zero -- which would make the
            # importance ranking meaningless.
            with torch.no_grad():
                w = model.fc1.weight
                if not torch.isfinite(w).all():
                    hist.append({"epoch": ep, "mse": float("nan"),
                                 "zero_groups": -1, "diverged": True})
                    break
                norms = w.norm(dim=0)
                scale = torch.where(norms > prox,
                                    1.0 - prox / norms.clamp_min(1e-12),
                                    torch.zeros_like(norms))
                w.mul_(scale.unsqueeze(0))
            tot += mse.item()
            cnt += 1
        zero_groups = int((model.fc1.weight.norm(dim=0) == 0).sum().item())
        hist.append({"epoch": ep, "mse": tot / max(cnt, 1), "zero_groups": zero_groups})
        if verbose and (ep % 10 == 0 or ep == epochs):
            print(f"    selector epoch {ep:3d} mse {tot / max(cnt, 1):.4f} "
                  f"zero groups {zero_groups}/{model.fc1.weight.shape[1]}")
    return model, {"history": hist}


def rank_by_group_norm(model: GroupSparseMLP, names: list[str]) -> np.ndarray:
    """Factor importance in the model's own units, sorted descending."""
    return model.group_norms()


def permutation_importance(model: GroupSparseMLP, block: np.ndarray, valid: np.ndarray,
                           label_z: np.ndarray, repeats: int = 3,
                           seed: int = 0) -> np.ndarray:
    """
    Increase in masked MSE when a factor's values are shuffled across stocks.

    A second, model-agnostic criterion: it checks that a factor the network *claims* to
    use actually matters, rather than only having a large weight.
    """
    rng = np.random.default_rng(seed)
    model.eval()
    xb = torch.from_numpy(block)
    mb = torch.from_numpy(valid).to(torch.float32)
    yb = torch.from_numpy(label_z)

    def masked_mse(t):
        with torch.no_grad():
            pred = model(t)
        return float((((pred - yb) ** 2) * mb).sum() / mb.sum().clamp_min(1.0))

    base = masked_mse(xb)
    K = block.shape[-1]
    out = np.zeros(K)
    for k in range(K):
        before = xb.clone()
        for _ in range(repeats):
            perm = rng.permutation(xb.shape[1])
            xb[:, :, k] = before[:, perm, k]
            base_k = masked_mse(xb)
            out[k] += base_k - base
        xb = before
    return out / max(repeats, 1)

