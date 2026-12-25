import numpy as np

from gbm import gbm_paths


def test_interval_shapes():
    for n in (1, 12, 252):
        paths = gbm_paths(100, 0.07, 0.2, 2, 4, seed=42, steps_per_year=n)
        assert paths.shape == (4, 2 * n + 1)
        assert np.all(paths[:, 0] == 100)


def test_zero_volatility_grid():
    for n in (12, 252):
        paths = gbm_paths(100, 0.05, 0, 2, 1, seed=7, steps_per_year=n)
        expected = 100 * 1.05 ** (np.arange(2 * n + 1) / n)
        np.testing.assert_allclose(paths[0], expected, rtol=1e-12)


def test_monthly_shock():
    paths = gbm_paths(100, 0.07, 0.2, 1, 5, seed=3, steps_per_year=12)
    z = np.random.default_rng(3).standard_normal(5)
    expected = (np.log1p(0.07) - 0.02) / 12 + 0.2 * z / np.sqrt(12)
    np.testing.assert_allclose(np.log(paths[:, 1] / 100), expected)


def test_invalid_intervals():
    for n in (0, -1, 1.5, True):
        with np.testing.assert_raises(ValueError):
            gbm_paths(100, 0.07, 0.2, 1, 5, seed=3, steps_per_year=n)
