"""Exact Gaussian transitions for an Ornstein-Uhlenbeck process."""

import math

import numpy as np


def ou_paths(
    start,
    level,
    speed,
    sigma,
    years,
    count,
    *,
    seed,
    steps_per_year=12
):
    """Simulate a signed state.

    Speed is annual and sigma is per square-root year.
    """

    if not all(
        math.isfinite(x)
        for x in (start, level, speed, sigma)
    ):
        raise ValueError("Model parameters must be finite")

    if speed < 0 or sigma < 0:
        raise ValueError("Speed and sigma must be nonnegative")

    for x, low in (
        (years, 0),
        (count, 1),
        (seed, 0),
        (steps_per_year, 1)
    ):
        if type(x) is not int or x < low:
            raise ValueError(
                "Invalid years, count, seed or frequency"
            )

    dt = 1 / steps_per_year
    h = speed * dt

    weight = -math.expm1(-h)

    variance_time = (
        dt
        if h == 0
        else -math.expm1(-2 * h) / speed / 2
    )

    scale = sigma * math.sqrt(variance_time)

    rng = np.random.default_rng(seed)

    paths = np.empty(
        (count, years * steps_per_year + 1)
    )

    paths[:, 0] = start

    for i in range(1, paths.shape[1]):
        prev = paths[:, i - 1]

        paths[:, i] = (
            prev
            + weight * (level - prev)
            + scale * rng.standard_normal(count)
        )

    return paths
