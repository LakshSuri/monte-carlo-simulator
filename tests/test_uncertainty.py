import numpy as np

from benchmarks import gbm_moments
from gbm import gbm_paths
from uncertainty import estimate_mean


def test_known_interval():
    result = estimate_mean([1, 3], 2.5)
    np.testing.assert_allclose(
        result,
        [2, 1, 0.04003602, 3.95996398, 0.5],
        atol=1e-8
    )


def test_constant_outcomes():
    assert estimate_mean([8, 8, 8], 8) == (8, 0, 8, 8, 0)


def test_higher_confidence():
    a = estimate_mean([1, 2, 3], 2, 0.90)
    b = estimate_mean([1, 2, 3], 2, 0.99)
    assert b.lower < a.lower < a.upper < b.upper


def test_invalid_samples():
    for values in ([], [1], [[1, 2]], [1, np.nan], [1, np.inf]):
        with np.testing.assert_raises(ValueError):
            estimate_mean(values, 1)


def test_invalid_confidence():
    for level in (0, 1, -0.1, np.nan):
        with np.testing.assert_raises(ValueError):
            estimate_mean([1, 2], 1, level)


def test_terminal_values():
    args = (100, 0.07, 0.2, 2)
    paths = gbm_paths(*args, 20000, seed=42, steps_per_year=12)
    target = gbm_moments(*args).mean
    result = estimate_mean(paths[:, -1], target)
    assert result.lower < result.mean < result.upper
    assert result.absolute_error < 5 * result.standard_error
