"""Analytical benchmarks for terminal GBM values."""

import math
from typing import NamedTuple


class Moments(NamedTuple):
    mean: float
    median: float
    variance: float


def gbm_moments(start, yearly_return, volatility, years):
    """Use expected simple annual return and annual log-return volatility."""
    if not all(math.isfinite(x) for x in (start, yearly_return, volatility)):
        raise ValueError("Inputs must be finite")

    if start <= 0 or yearly_return <= -1 or volatility < 0:
        raise ValueError("Invalid balance, return or volatility")

    if type(years) is not int or years < 0:
        raise ValueError("Years must be a nonnegative integer")

    if years == 0:
        return Moments(start, start, 0.0)

    mean = start * math.exp(years * math.log1p(yearly_return))

    if volatility == 0:
        return Moments(mean, mean, 0.0)

    v = years * volatility**2
    median = mean * math.exp(-0.5 * v)
    variance = mean**2 * math.expm1(v)

    return Moments(mean, median, variance)
