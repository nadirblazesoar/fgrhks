"""
Weight parameterisations for learnable factors (README 5.2).

Each layer maps a small number of free parameters to a vector of lag weights that
sums to one, so a learned factor stays on the same scale as the hand-written one
and the two are directly comparable.

Three parameterisations
    FreeWeights      w = softmax(a), one parameter per lag. Most flexible, most
                     prone to overfitting, and the only one that can put weight
                     back on old lags non-monotonically.
    DecayWeights     w_j proportional to lambda^j with lambda a learned scalar in
                     (lam_min, lam_max). This is the parameterisation the README
                     5.2 first layer describes: lambda = lam_min +
                     (lam_max - lam_min) * sigmoid(theta).
    MonotoneWeights  w proportional to exp(-cumsum(softplus(delta))), i.e. strictly
                     decreasing by construction. Imposes the monotone-decay prior
                     where it is economically justified.

Warm start matters: every layer can be initialised from the weights implied by
the hand-chosen parameters, so training starts exactly at the "original" factor
and any improvement is measured relative to it.
"""
from __future__ import annotations

import math

import torch
from torch import nn

EPS = 1e-8


def _normalise(w: torch.Tensor) -> torch.Tensor:
    return w / (w.sum() + EPS)


class FreeWeights(nn.Module):
    """w = softmax(a) over the lag dimension."""

    kind = "free"

    def __init__(self, window: int, init: torch.Tensor | None = None):
        super().__init__()
        if init is None:
            self.logits = nn.Parameter(torch.zeros(window))
        else:
            self.logits = nn.Parameter(torch.log(init.clamp_min(1e-6)))
        self.window = window

    def forward(self) -> torch.Tensor:
        return torch.softmax(self.logits, dim=0)

    def init_from(self, weights: torch.Tensor) -> None:
        """Warm start from an arbitrary (non-negative) weight vector."""
        with torch.no_grad():
            self.logits.copy_(torch.log(_normalise(weights).clamp_min(1e-6)))


class DecayWeights(nn.Module):
    """w_j proportional to lambda^j, lambda = lo + (hi - lo) * sigmoid(theta)."""

    kind = "decay"

    def __init__(self, window: int, lam: float = 0.9,
                 lam_min: float = 0.05, lam_max: float = 0.999):
        super().__init__()
        self.window = window
        self.lam_min = lam_min
        self.lam_max = lam_max
        self.theta = nn.Parameter(torch.zeros(()))
        self.init_lambda(lam)

    def _lambda(self) -> torch.Tensor:
        return self.lam_min + (self.lam_max - self.lam_min) * torch.sigmoid(self.theta)

    def init_lambda(self, lam: float) -> None:
        p = (lam - self.lam_min) / (self.lam_max - self.lam_min)
        p = min(max(p, 1e-4), 1 - 1e-4)
        with torch.no_grad():
            self.theta.fill_(math.log(p / (1 - p)))

    def forward(self) -> torch.Tensor:
        lam = self._lambda()
        j = torch.arange(self.window, dtype=torch.float32)
        return torch.softmax(j * torch.log(lam), dim=0)

    def init_from(self, weights: torch.Tensor) -> None:
        """Recover a single lambda by regressing log w on the lag index."""
        w = _normalise(weights).clamp_min(1e-8)
        j = torch.arange(len(w), dtype=torch.float32)
        ok = w > 1e-7
        if ok.sum() >= 2:
            slope = ((j[ok] - j[ok].mean()) * (torch.log(w[ok]) - torch.log(w[ok]).mean())).sum() \
                / (((j[ok] - j[ok].mean()) ** 2).sum() + EPS)
            lam = float(torch.exp(slope).clamp(self.lam_min + 1e-3, self.lam_max - 1e-3))
        else:
            lam = 0.9
        self.init_lambda(lam)


class MonotoneWeights(nn.Module):
    """
    w proportional to exp(-cumsum(softplus(delta))): strictly decreasing in the
    lag, with learned step sizes. delta is initialised so that the weights match
    an exponential decay at roughly lambda = 0.9.
    """

    kind = "monotone"

    def __init__(self, window: int, lam: float = 0.9):
        super().__init__()
        self.window = window
        step = -math.log(max(lam, 0.05))
        delta = torch.full((window,), math.log(math.exp(step) - 1.0))
        self.delta = nn.Parameter(delta)

    def forward(self) -> torch.Tensor:
        inc = torch.nn.functional.softplus(self.delta)
        return torch.softmax(-torch.cumsum(inc, dim=0), dim=0)

    def init_from(self, weights: torch.Tensor) -> None:
        w = _normalise(weights).clamp_min(1e-8)
        logw = torch.log(w)
        inc = -torch.diff(logw, prepend=torch.zeros(1))
        inc = inc.clamp_min(1e-4)
        with torch.no_grad():
            self.delta.copy_(torch.log(torch.expm1(inc.clamp_max(20.0))))


class KnotWeights(nn.Module):
    """
    Piecewise-linear log-weights with `knots` free parameters.

    The lag axis is divided into knots-1 equal segments; the log-weights at the knot
    positions are the free parameters and are linearly interpolated in between. This
    gives a clean degrees-of-freedom dial:

        knots = 2   a monotone ramp (1 slope)
        knots = 5   a smooth decay profile
        knots = 60  equivalent to FreeWeights, one parameter per lag

    Used by the degrees-of-freedom experiment, where the question is not "which shape
    wins" but "how much flexibility is worth having".
    """

    kind = "knots"

    def __init__(self, window: int, knots: int = 5):
        super().__init__()
        if knots < 2:
            raise ValueError("knots must be >= 2; use DecayWeights for a single parameter")
        self.window = window
        self.knots = min(knots, window)
        self.z = nn.Parameter(torch.zeros(self.knots))

    def _interp(self) -> torch.Tensor:
        if self.knots >= self.window:
            return self.z
        pos = torch.linspace(0, self.knots - 1, self.window, device=self.z.device)
        i0 = pos.floor().long().clamp_(0, self.knots - 1)
        i1 = (i0 + 1).clamp_(0, self.knots - 1)
        frac = pos - i0.to(pos.dtype)
        return self.z[i0] * (1 - frac) + self.z[i1] * frac

    def forward(self) -> torch.Tensor:
        return torch.softmax(self._interp(), dim=0)

    def init_from(self, weights: torch.Tensor) -> None:
        """Sample the log of the target weights at the knot positions."""
        w = _normalise(weights).clamp_min(1e-8)
        logw = torch.log(w)
        idx = torch.round(torch.linspace(0, self.window - 1, self.knots)).long()
        with torch.no_grad():
            self.z.copy_(logw[idx])

    @property
    def n_free(self) -> int:
        return self.knots


KINDS = {"free": FreeWeights, "decay": DecayWeights, "monotone": MonotoneWeights,
         "knots": KnotWeights}


def build_weight_layer(kind: str, window: int, init_weights: torch.Tensor | None = None,
                       **kwargs) -> nn.Module:
    """
    Factory. `init_weights` performs the warm start; when given, the concrete
    subclass recovers the closest parameters it can represent.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown weight kind {kind!r}; choose from {list(KINDS)}")
    layer = KINDS[kind](window, **kwargs)
    if init_weights is not None:
        layer.init_from(init_weights)
    return layer


def uniform_weights(window: int, active: int | None = None) -> torch.Tensor:
    """Hand-written baseline: equal weight on the first `active` lags."""
    active = window if active is None else min(active, window)
    w = torch.zeros(window)
    w[:active] = 1.0 / active
    return w


def decay_weights(window: int, lam: float) -> torch.Tensor:
    j = torch.arange(window, dtype=torch.float32)
    return _normalise(torch.exp(j * math.log(lam)))


def human_decay_weights(lookback: int, active: int, lam: float) -> torch.Tensor:
    """
    Weights of the hand-written decay factor, embedded in a longer lookback.

    The registered factor is `sum_{j<active} lam^j x_{t-j}`, normalised over `active`
    lags. Writing that as a length-`lookback` vector with zeros beyond `active-1` and
    renormalising gives **exactly the same factor**, which is what a warm start must
    use: otherwise the model starts from a different factor than the baseline it is
    compared against, and any "improvement" mixes two effects (a longer lookback and
    the learned weights).
    """
    active = min(active, lookback)
    w = torch.zeros(lookback)
    j = torch.arange(active, dtype=torch.float32)
    w[:active] = torch.exp(j * math.log(lam))
    return _normalise(w)


def ewma_weights(window: int, span: int) -> torch.Tensor:
    alpha = 2.0 / (span + 1.0)
    j = torch.arange(window, dtype=torch.float32)
    return _normalise(torch.exp(j * math.log(max(1 - alpha, 1e-6))))


