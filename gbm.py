"""Geometric Brownian motion sampled at regular intervals."""

import math

import numpy as np


def gbm_paths(start, yearly_return, volatility, years, count, *, seed, steps_per_year=1):
    """Return one row per path, including the initial balance in column zero.

    yearly_return is the expected simple annual return.
    volatility is the annual standard deviation of log returns.
    steps_per_year controls simulation frequency.
    """
    if not all(math.isfinite(x) for x in (start, yearly_return, volatility)):
        raise ValueError("Inputs must be finite")

    if start <= 0 or yearly_return <= -1 or volatility < 0:
        raise ValueError("Invalid starting balance, return or volatility")

    for name, value, minimum in (("years", years, 0), ("count", count, 1),
                                 ("seed", seed, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    if type(steps_per_year) is not int or steps_per_year < 1:
        raise ValueError("steps_per_year must be a positive integer")

    steps = years * steps_per_year
    rng = np.random.default_rng(seed)

    drift = (math.log1p(yearly_return) - 0.5 * volatility**2) / steps_per_year
    scale = volatility / math.sqrt(steps_per_year)

    paths = np.empty((count, steps + 1))
    paths[:, 0] = start

    with np.errstate(over="raise", under="raise", invalid="raise"):
        for i in range(1, steps + 1):
            shocks = rng.standard_normal(count)
            paths[:, i] = paths[:, i - 1] * np.exp(drift + scale * shocks)

    return paths
