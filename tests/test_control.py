import numpy as np

from benchmarks import gbm_moments
from control import control_mean
from uncertainty import estimate_mean


def test_control_formula():
    z = np.random.default_rng(7).standard_normal(100)

    raw = 100 * np.exp(-0.02 + 0.2 * z)
    adjusted = raw - 100 * np.exp(-0.02) * 0.2 * z

    expected = estimate_mean(adjusted, 100, 0.90)

    result = control_mean(
        100, 0, 0.2, 1, 100,
        seed=7,
        confidence=0.90
    )

    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_control_zero_years():
    assert control_mean(
        100, 0.07, 0.2, 0, 10, seed=3
    ) == (100, 0, 100, 100, 0)


def test_control_reproducible():
    args = (100, 0.07, 0.2, 2, 101)

    assert (
        control_mean(*args, seed=5)
        == control_mean(*args, seed=5)
    )


def test_control_equal_budget():
    args = (100, 0.07, 0.2, 2)
    target = gbm_moments(*args)

    z = np.random.default_rng(42).standard_normal(20000)
    raw = target.median * np.exp(0.2 * np.sqrt(2) * z)

    ordinary = estimate_mean(raw, target.mean)
    result = control_mean(*args, 20000, seed=42)

    assert 0 < result.standard_error < ordinary.standard_error
    assert result.absolute_error < 5 * result.standard_error


def test_control_invalid_inputs():
    for count, seed in [
        (1, 0),
        (2.5, 0),
        (10, -1),
        (10, True)
    ]:
        with np.testing.assert_raises(ValueError):
            control_mean(
                100, 0.07, 0.2, 2, count,
                seed=seed
            )
