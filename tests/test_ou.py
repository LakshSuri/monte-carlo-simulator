import numpy as np

from ou import ou_paths


def test_half_life():
    paths = ou_paths(
        10, 2, np.log(2), 0, 2, 1,
        seed=1
    )

    np.testing.assert_allclose(
        paths[0, ::12],
        [10, 6, 4]
    )


def test_zero_speed():
    paths = ou_paths(
        0, 10, 0, 2, 1, 5,
        seed=7,
        steps_per_year=1
    )

    expected = (
        2 * np.random.default_rng(7).standard_normal(5)
    )

    np.testing.assert_allclose(
        paths[:, 1],
        expected
    )


def test_repeatable():
    args = (-1, 0, 1, 0.3, 2, 5)

    a = ou_paths(*args, seed=42)

    assert a.shape == (5, 25)

    np.testing.assert_array_equal(
        a,
        ou_paths(*args, seed=42)
    )


def test_terminal_moments():
    end = ou_paths(
        3, 1, 0.5, 1, 2, 50000,
        seed=42
    )[:, -1]

    assert abs(
        end.mean() - (1 + 2 * np.exp(-1))
    ) < 0.025

    assert abs(
        end.var() - (1 - np.exp(-2))
    ) < 0.03


def test_zero_horizon():
    np.testing.assert_array_equal(
        ou_paths(-2, 0, 1, 1, 0, 2, seed=0),
        [[-2], [-2]]
    )


def test_invalid_inputs():
    for speed, sigma in [
        (-1, 1),
        (1, -1),
        (np.nan, 1)
    ]:
        with np.testing.assert_raises(ValueError):
            ou_paths(
                1, 0, speed, sigma, 1, 10,
                seed=1
            )
