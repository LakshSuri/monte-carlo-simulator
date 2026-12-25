"""Antithetic sampling for terminal GBM balances."""

import math

import numpy as np

from benchmarks import gbm_moments
from uncertainty import estimate_mean


def antithetic_mean(
    start,
    yearly_return,
    volatility,
    years,
    count,
    *,
    seed,
    confidence=0.95
):
    """Count is the total number of outcomes, two per independent pair."""

    if type(count) is not int or count < 4 or count % 2:
        raise ValueError("Use an even count of at least four")

    if type(seed) is not int or seed < 0:
        raise ValueError("Use a nonnegative integer seed")

    target = gbm_moments(start, yearly_return, volatility, years)
    rng = np.random.default_rng(seed)

    shocks = (
        volatility
        * math.sqrt(years)
        * rng.standard_normal(count // 2)
    )

    with np.errstate(over="raise", invalid="raise"):
        pairs = target.median * np.cosh(shocks)

    return estimate_mean(pairs, target.mean, confidence)
