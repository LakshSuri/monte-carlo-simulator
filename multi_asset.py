"""Correlated geometric Brownian motion with constant parameters."""

import numpy as np


def multi_paths(
    starts,
    returns,
    vols,
    corr,
    years,
    count,
    *,
    seed,
    steps_per_year=1
):
    """Return balances indexed by simulation, time and asset."""

    s, r, v, c = [
        np.asarray(x, dtype=float)
        for x in (starts, returns, vols, corr)
    ]

    if (
        s.ndim != 1
        or not s.size
        or r.shape != s.shape
        or v.shape != s.shape
    ):
        raise ValueError("Provide matching nonempty asset vectors")

    if not all(np.isfinite(x).all() for x in (s, r, v, c)):
        raise ValueError("All inputs must be finite")

    if (s <= 0).any() or (r <= -1).any() or (v < 0).any():
        raise ValueError(
            "Invalid starting balance, return or volatility"
        )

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

    if (
        c.shape != (s.size, s.size)
        or not np.array_equal(c, c.T)
    ):
        raise ValueError(
            "Provide a symmetric asset correlation matrix"
        )

    if not np.all(c.diagonal() == 1):
        raise ValueError("Diagonal entries must equal one")

    try:
        factor = np.linalg.cholesky(c)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Correlation must be positive definite"
        ) from exc

    rng = np.random.default_rng(seed)

    drift = (
        np.log1p(r) - 0.5 * v**2
    ) / steps_per_year

    scale = v / np.sqrt(steps_per_year)

    paths = np.empty(
        (count, years * steps_per_year + 1, s.size)
    )

    paths[:, 0] = s

    with np.errstate(
        over="raise",
        under="raise",
        invalid="raise"
    ):
        for i in range(1, paths.shape[1]):
            z = rng.standard_normal(
                (count, s.size)
            ) @ factor.T

            paths[:, i] = (
                paths[:, i - 1]
                * np.exp(drift + scale * z)
            )

    return paths
