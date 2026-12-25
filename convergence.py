"""Compare terminal mean errors across repeated GBM simulations."""

import math

import numpy as np

from antithetic import antithetic_mean
from benchmarks import gbm_moments
from control import control_mean


def convergence(
    start,
    yearly_return,
    volatility,
    years,
    counts,
    *,
    repeats=100,
    seed=42
):
    """Return root mean squared errors at each total outcome count."""

    counts = tuple(counts)

    if not counts or any(
        type(n) is not int or n < 4 or n % 2
        for n in counts
    ):
        raise ValueError("Use even counts of at least four")

    if type(repeats) is not int or repeats < 2:
        raise ValueError("Use at least two repetitions")

    if type(seed) is not int or seed < 0:
        raise ValueError("Use a nonnegative integer seed")

    args = (start, yearly_return, volatility, years)
    target = gbm_moments(*args)
    scale = volatility * math.sqrt(years)

    rows = []

    for n in counts:
        errors = []

        for i in range(repeats):
            # Share the seed across methods for each comparison.
            key = int(
                np.random.SeedSequence(
                    [seed, n, i]
                ).generate_state(1, dtype=np.uint64)[0]
            )

            z = np.random.default_rng(key).standard_normal(n)

            ordinary = (
                target.median * np.exp(scale * z)
            ).mean()

            errors.append([
                ordinary - target.mean,
                antithetic_mean(*args, n, seed=key).mean - target.mean,
                control_mean(*args, n, seed=key).mean - target.mean,
            ])

        rmse = np.sqrt(
            np.mean(np.square(errors), axis=0)
        )

        rows.append((n, *map(float, rmse)))

    return rows
