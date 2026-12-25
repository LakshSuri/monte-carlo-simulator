import numpy as np

from gbm import gbm_paths


def test_reproducible_paths():
    args = (100, 0.07, 0.2, 10, 50)
    paths = gbm_paths(*args, seed=42)
    assert paths.shape == (50, 11)
    assert np.all(paths[:, 0] == 100)
    assert np.all(paths > 0)
    np.testing.assert_array_equal(paths, gbm_paths(*args, seed=42))
    assert not np.array_equal(paths, gbm_paths(*args, seed=43))


def test_compounding():
    paths = gbm_paths(100, 0.05, 0, 2, 1, seed=1)
    np.testing.assert_allclose(paths, [[100, 105, 110.25]])


def test_one_year_mean():
    paths = gbm_paths(100, 0.07, 0.2, 1, 100_000, seed=42)
    assert abs(paths[:, -1].mean() - 107) < 0.5


def test_invalid_return():
    with np.testing.assert_raises(ValueError):
        gbm_paths(100, -1, 0.2, 1, 10, seed=1)
