"""Merton jump diffusion sampled at regular intervals."""

import math

import numpy as np

from gbm import gbm_paths


def jump_paths(
    start,
    yearly_return,
    volatility,
    years,
    count,
    *,
    seed,
    intensity,
    jump_mean,
    jump_std,
    steps_per_year=1
):
    """Intensity is annual. Jump parameters describe log multipliers."""

    if not all(
        math.isfinite(x)
        for x in (intensity, jump_mean, jump_std)
    ):
        raise ValueError("Jump parameters must be finite")

    if intensity < 0 or jump_std < 0:
        raise ValueError(
            "Intensity and jump deviation must be nonnegative"
        )

    paths = gbm_paths(
        start,
        yearly_return,
        volatility,
        years,
        count,
        seed=seed,
        steps_per_year=steps_per_year
    )

    if intensity == 0 or years == 0:
        return paths

    # Use a separate random stream for jump events.
    rng = np.random.default_rng(
        np.random.SeedSequence(seed).spawn(1)[0]
    )

    rate = intensity / steps_per_year

    # Compensate for the expected contribution of jumps.
    correction = rate * math.expm1(
        jump_mean + 0.5 * jump_std**2
    )

    cumulative = np.zeros(count)

    with np.errstate(
        over="raise",
        under="raise",
        invalid="raise"
    ):
        for i in range(1, paths.shape[1]):
            n = rng.poisson(rate, count)

            jumps = rng.normal(
                n * jump_mean,
                np.sqrt(n) * jump_std
            )

            cumulative += jumps - correction
            paths[:, i] *= np.exp(cumulative)

    return paths
