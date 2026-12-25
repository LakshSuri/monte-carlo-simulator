import numpy as np

from drawdown import maximum_drawdown
from gbm import gbm_paths


def test_recovery():
    np.testing.assert_allclose(
        maximum_drawdown([[100, 120, 90, 150]]),
        [0.25]
    )


def test_new_peak():
    np.testing.assert_allclose(
        maximum_drawdown([[100, 90, 200, 120]]),
        [0.4]
    )


def test_independent_paths():
    paths = [
        [100, 110, 120],
        [50, 50, 50],
        [20, 15, 0]
    ]

    np.testing.assert_allclose(
        maximum_drawdown(paths),
        [0, 0, 1]
    )


def test_initial_only():
    np.testing.assert_array_equal(
        maximum_drawdown([[100], [50]]),
        [0, 0]
    )


def test_invalid_paths():
    for paths in (
        [],
        [[]],
        [10, 9],
        [[0, 1]],
        [[1, -1]],
        [[1, np.nan]],
        [[np.inf]]
    ):
        with np.testing.assert_raises(ValueError):
            maximum_drawdown(paths)


def test_against_all_prior_peaks():
    paths = gbm_paths(
        100,
        0.07,
        0.2,
        2,
        10,
        seed=42,
        steps_per_year=12
    )

    expected = [
        max(
            1 - row[j] / row[i]
            for j in range(len(row))
            for i in range(j + 1)
        )
        for row in paths
    ]

    np.testing.assert_allclose(
        maximum_drawdown(paths),
        expected,
        atol=1e-12
    )
