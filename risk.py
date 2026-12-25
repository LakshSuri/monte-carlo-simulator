"""Empirical risk measures for equally weighted decimal returns."""

from fractions import Fraction
from typing import NamedTuple

import numpy as np


class RiskMetrics(NamedTuple):
    var: float
    cvar: float
    downside_deviation: float


def risk_metrics(returns, confidence=0.95, target=0.0):
    """Report signed losses and downside deviation over all observations."""

    r = np.asarray(returns, dtype=float)

    if r.ndim != 1 or not r.size or not np.isfinite(r).all():
        raise ValueError("Provide a nonempty vector of finite returns")

    if not 0 < confidence < 1 or not np.isfinite(target):
        raise ValueError("Invalid confidence or target")

    losses = -np.sort(r)

    # Calculate the exact empirical tail weight.
    tail = (1 - Fraction(str(confidence))) * r.size
    k = int(tail)

    # Empirical loss quantile.
    boundary = losses[k]

    # Include fractional probability mass at the boundary.
    excess = np.sum(losses[:k] - boundary)
    cvar = boundary + excess / float(tail)

    # Calculate the lower partial second moment.
    shortfall = np.maximum(target - r, 0.0)
    downside = np.sqrt(np.mean(shortfall**2))

    return RiskMetrics(
        float(boundary),
        float(cvar),
        float(downside)
    )
