import numpy as np

from gbm import gbm_paths
from jump_diffusion import jump_paths


def simulate(**changes):
    options = dict(
        seed=42,
        intensity=0.5,
        jump_mean=-0.1,
        jump_std=0.15,
        steps_per_year=12
    )

    options.update(changes)

    return jump_paths(
        100, 0.07, 0.2, 2, 100, **options
    )


def test_no_jumps():
    base = gbm_paths(
        100, 0.07, 0.2, 2, 100,
        seed=42,
        steps_per_year=12
    )

    np.testing.assert_array_equal(
        simulate(intensity=0),
        base
    )

    assert not np.array_equal(simulate(), base)


def test_repeatable():
    np.testing.assert_array_equal(
        simulate(),
        simulate()
    )


def test_paths():
    paths = simulate()

    assert paths.shape == (100, 25)
    assert np.all(paths[:, 0] == 100)
    assert np.all(paths > 0)


def test_expected_growth():
    paths = jump_paths(
        100,
        0.07,
        0.2,
        2,
        50000,
        seed=42,
        intensity=2,
        jump_mean=-0.1,
        jump_std=0.15
    )

    end = paths[:, -1]
    se = end.std(ddof=1) / np.sqrt(end.size)

    assert abs(end.mean() - 100 * 1.07**2) < 5 * se


def test_invalid_jumps():
    for options in (
        dict(intensity=-1),
        dict(jump_std=-1),
        dict(jump_mean=np.nan)
    ):
        with np.testing.assert_raises(ValueError):
            simulate(**options)
