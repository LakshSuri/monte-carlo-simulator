"""Estimate the terminal GBM mean with a zero-mean normal control."""

import math

import numpy as np

from benchmarks import gbm_moments
from uncertainty import estimate_mean


def control_mean(
    start,
    yearly_return,
    volatility,
    years,
    count,
    *,
    seed,
    confidence=0.95
):
    """Use the slope at zero shock as a fixed control coefficient."""

    if type(count) is not int or count < 2:
        raise ValueError("Provide at least two outcomes")

    if type(seed) is not int or seed < 0:
        raise ValueError("Use a nonnegative integer seed")

    target = gbm_moments(start, yearly_return, volatility, years)

    z = np.random.default_rng(seed).standard_normal(count)
    shock = volatility * math.sqrt(years) * z

    with np.errstate(over="raise", invalid="raise"):
        adjusted = target.median * (np.exp(shock) - shock)

    return estimate_mean(adjusted, target.mean, confidence)
