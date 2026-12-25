# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Differentiable factor: a weighted sum of lagged base series.

    F_t = sum_{j=0}^{L-1} w_j x_{t-j} / sum_{j=0}^{L-1} w_j m_{t-j}

The renormalisation by the valid-lag mass is what makes missing observations
(suspensions, IPO warm-up) harmless: a stock with fewer usable lags simply has
its weights renormalised instead of being pulled towards zero.

The module owns the weight layer, so the learned weights can be inspected and
plotted after training (they are the object the README wants to compare with the
hand-chosen window).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

EPS = 1e-8


class LearnableFactor(nn.Module):
    """A factor defined by learnable weights over its own lags."""

    def __init__(self, series: np.ndarray, window: int, weight_layer: nn.Module,
                 name: str = "factor"):
        super().__init__()
        if series.ndim != 2:
            raise ValueError("series must be (T, N)")
        if window < 2:
            raise ValueError("window must be >= 2")
        self.window = int(window)
        self.name = name

        filled = np.nan_to_num(np.asarray(series, dtype=np.float32), nan=0.0)
        valid = np.isfinite(series).astype(np.float32)
        self.register_buffer("x", torch.from_numpy(filled))
        self.register_buffer("m", torch.from_numpy(valid))
        self.weights = weight_layer

    # ------------------------------------------------------------------ core
    def forward(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        rows : LongTensor (B,) date indices, sorted ascending

        Returns
        -------
        F : (B, N) factor values
        w : (L,) normalised lag weights
        """
        lag = torch.arange(self.window, device=rows.device)
        idx = rows[:, None] - lag[None, :]                  # (B, L)
        exists = idx >= 0
        idx = idx.clamp_min(0)
        xb = self.x[idx]                                    # (B, L, N)
        mb = self.m[idx] * exists[:, :, None].to(self.m.dtype)
        w = self.weights()                                  # (L,)
        wb = w[None, :, None]
        num = (wb * xb * mb).sum(dim=1)
        den = (wb * mb).sum(dim=1)
        return num / den.clamp_min(EPS), w

    # ------------------------------------------------------------- utilities
    @torch.no_grad()
    def factor_values(self, rows: np.ndarray, batch: int = 256) -> np.ndarray:
        """Factor values for arbitrary rows, as a numpy (len(rows), N) array."""
        self.eval()
        out = []
        for start in range(0, len(rows), batch):
            chunk = torch.as_tensor(rows[start:start + batch], dtype=torch.long)
            f, _ = self.forward(chunk)
            out.append(f.cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.empty((0, self.x.shape[1]))

    @property
    def weights_vector(self) -> np.ndarray:
        with torch.no_grad():
            return self.weights().detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Regularisers (README 5.3)
# ---------------------------------------------------------------------------
def penalty_smooth(w: torch.Tensor) -> torch.Tensor:
    """Sum of squared first differences of the weights; discourages a jagged shape."""
    return ((w[1:] - w[:-1]) ** 2).sum()


def penalty_deviation(w: torch.Tensor, w0: torch.Tensor | None) -> torch.Tensor:
    """Squared distance from the hand-chosen weights, to limit drift from the prior."""
    if w0 is None:
        return torch.zeros((), dtype=w.dtype, device=w.device)
    return ((w - w0) ** 2).sum()


def effective_window(w: np.ndarray, threshold: float = 0.02) -> int:
    """Number of lags that carry more than `threshold` of the total weight."""
    cum = np.cumsum(w)
    hit = np.where(cum >= 1.0 - threshold)[0]
    return int(hit[0] + 1) if len(hit) else len(w)


def weight_entropy(w: np.ndarray) -> float:
    """Shannon entropy of the weights in nats: high = spread out, low = concentrated."""
    p = np.clip(w, 1e-12, None)
    return float(-(p * np.log(p)).sum())
