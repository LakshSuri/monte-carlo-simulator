import math

import numpy as np

from benchmarks import gbm_moments
from gbm import gbm_paths


def test_initial_balance():
    assert gbm_moments(100, 0.07, 0.2, 0) == (100, 100, 0)


def test_deterministic_growth():
    np.testing.assert_allclose(
        gbm_moments(100, 0.05, 0, 2),
        [110.25, 110.25, 0]
    )


def test_known_distribution():
    result = gbm_moments(100, 0, math.sqrt(math.log(2)), 1)
    np.testing.assert_allclose(
        result,
        [100, 100 / math.sqrt(2), 10000]
    )


def test_invalid_inputs():
    for args in [
        (0, 0, 0, 1),
        (1, -1, 0, 1),
        (1, 0, -1, 1),
        (1, 0, 0, -1),
        (1, math.nan, 0, 1)
    ]:
        with np.testing.assert_raises(ValueError):
            gbm_moments(*args)


def test_simulated_mean():
    args = (100, 0.07, 0.2, 2)
    target = gbm_moments(*args)
    count = 20000
    standard_error = math.sqrt(target.variance / count)

    for frequency in (1, 12):
        paths = gbm_paths(
            *args,
            count,
            seed=42,
            steps_per_year=frequency
        )
        assert abs(paths[:, -1].mean() - target.mean) < 5 * standard_error
