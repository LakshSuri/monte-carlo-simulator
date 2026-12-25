import numpy as np

from antithetic import antithetic_mean
from benchmarks import gbm_moments
from uncertainty import estimate_mean


def test_explicit_pairs():
    z = np.random.default_rng(7).standard_normal(50)

    up = 100 * np.exp(-0.02 + 0.2 * z)
    down = 100 * np.exp(-0.02 - 0.2 * z)

    expected = estimate_mean((up + down) / 2, 100, 0.90)

    result = antithetic_mean(
        100, 0, 0.2, 1, 100,
        seed=7,
        confidence=0.90
    )

    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_zero_volatility():
    result = antithetic_mean(100, 0, 0, 5, 10, seed=1)
    assert result == (100, 0, 100, 100, 0)


def test_repeated_seed():
    args = (100, 0.07, 0.2, 2, 100)

    assert (
        antithetic_mean(*args, seed=4)
        == antithetic_mean(*args, seed=4)
    )


def test_equal_budget():
    args = (100, 0.07, 0.2, 2)
    count = 20000

    result = antithetic_mean(*args, count, seed=42)

    ordinary_se = np.sqrt(
        gbm_moments(*args).variance / count
    )

    assert 0 < result.standard_error < ordinary_se
    assert result.absolute_error < 5 * result.standard_error


def test_invalid_counts():
    for count in (0, 2, 5, 10.5):
        with np.testing.assert_raises(ValueError):
            antithetic_mean(
                100, 0.07, 0.2, 2, count,
                seed=1
            )
