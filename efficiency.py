"""Compare terminal mean estimators using elapsed time and squared error."""

import math
from time import perf_counter_ns

import numpy as np

from antithetic import antithetic_mean
from benchmarks import gbm_moments
from control import control_mean
from uncertainty import estimate_mean


def ordinary_mean(start, rate, volatility, years, count, *, seed):
    target = gbm_moments(start, rate, volatility, years)

    z = np.random.default_rng(seed).standard_normal(count)

    values = target.median * np.exp(
        volatility * math.sqrt(years) * z
    )

    return estimate_mean(values, target.mean)


def efficiency(
    start,
    rate,
    volatility,
    years,
    count,
    *,
    repeats=100,
    seed=42
):
    """Return RMSE, median milliseconds and time-weighted MSE."""

    if type(count) is not int or count < 4 or count % 2:
        raise ValueError("Use an even count of at least four")

    if type(repeats) is not int or repeats < 2:
        raise ValueError("Use at least two repetitions")

    if type(seed) is not int or seed < 0:
        raise ValueError("Use a nonnegative integer seed")

    methods = [
        ordinary_mean,
        antithetic_mean,
        control_mean
    ]

    args = (start, rate, volatility, years, count)

    errors = np.empty((repeats, 3))
    times = np.empty_like(errors)

    # Warm up each estimator before collecting timings.
    for method in methods:
        method(*args, seed=seed)

    for i in range(repeats):
        key = int(
            np.random.SeedSequence(
                [seed, count, i]
            ).generate_state(1, dtype=np.uint64)[0]
        )

        # Rotate execution order across repetitions.
        for j in range(3):
            k = (i + j) % 3
            method = methods[k]

            before = perf_counter_ns()

            result = method(*args, seed=key)

            times[i, k] = (
                perf_counter_ns() - before
            ) / 1e6

            errors[i, k] = result.absolute_error

    mse = np.mean(errors**2, axis=0)
    ms = np.median(times, axis=0)

    return {
        method.__name__: (
            float(np.sqrt(mse[k])),
            float(ms[k]),
            float(mse[k] * ms[k])
        )
        for k, method in enumerate(methods)
    }


if __name__ == "__main__":
    print("Method              RMSE     Median ms   MSE x ms")

    for name, (error, ms, score) in efficiency(
        100, 0.07, 0.2, 2, 4096
    ).items():
        print(
            f"{name:18} {error:8.5f} "
            f"{ms:10.5f} {score:11.7f}"
        )
