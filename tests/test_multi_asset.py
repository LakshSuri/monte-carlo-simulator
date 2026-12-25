import numpy as np

from gbm import gbm_paths
from multi_asset import multi_paths


def sample(n=50, corr=((1, 0.6), (0.6, 1))):
    return multi_paths(
        [100, 80],
        [0.07, 0.04],
        [0.2, 0.1],
        corr,
        1,
        n,
        seed=42
    )


def test_shape_and_start():
    paths = sample()

    assert paths.shape == (50, 2, 2)
    assert np.all(paths[:, 0] == [100, 80])
    assert np.all(paths > 0)


def test_repeatable():
    np.testing.assert_array_equal(
        sample(),
        sample()
    )


def test_one_asset():
    paths = multi_paths(
        [100],
        [0.07],
        [0.2],
        [[1]],
        2,
        10,
        seed=7,
        steps_per_year=12
    )

    expected = gbm_paths(
        100,
        0.07,
        0.2,
        2,
        10,
        seed=7,
        steps_per_year=12
    )

    np.testing.assert_allclose(
        paths[:, :, 0],
        expected
    )


def test_correlation():
    paths = sample(50000)

    logs = np.log(
        paths[:, 1] / paths[:, 0]
    )

    assert abs(
        np.corrcoef(logs.T)[0, 1] - 0.6
    ) < 0.02


def test_bad_matrix():
    for c in (
        [[1]],
        [[1, 0], [0.5, 1]],
        [[2, 0], [0, 1]],
        [[1, 1], [1, 1]]
    ):
        with np.testing.assert_raises(ValueError):
            sample(corr=c)
