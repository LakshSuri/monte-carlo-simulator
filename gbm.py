"""Geometric Brownian motion sampled at yearly intervals."""

import math

import numpy as np


def gbm_paths(start, yearly_return, volatility, years, count, *, seed):
    """Return one row per path, including the initial balance in column zero.

    yearly_return is the expected simple annual return.
    volatility is the annual standard deviation of log returns.
    """
    if not all(math.isfinite(x) for x in (start, yearly_return, volatility)):
        raise ValueError("Inputs must be finite")
    if start <= 0 or yearly_return <= -1 or volatility < 0:
        raise ValueError("Invalid starting balance, return or volatility")
    for name, value, minimum in (("years", years, 0), ("count", count, 1),
                                 ("seed", seed, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    rng = np.random.default_rng(seed)
    drift = math.log1p(yearly_return) - 0.5 * volatility**2
    paths = np.empty((count, years + 1))
    paths[:, 0] = start
    with np.errstate(over="raise", under="raise", invalid="raise"):
        for year in range(1, years + 1):
            shocks = rng.standard_normal(count)
            paths[:, year] = paths[:, year - 1] * np.exp(drift + volatility * shocks)
    return paths
