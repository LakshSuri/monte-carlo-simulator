import numpy as np

from risk import risk_metrics


def test_exact_tail():
    result = risk_metrics(
        [-0.30, -0.10, 0, 0.20],
        0.75
    )

    np.testing.assert_allclose(
        result,
        [0.10, 0.30, np.sqrt(0.025)]
    )


def test_fractional_tail():
    result = risk_metrics(
        [0.20, -0.40, 0, -0.10],
        0.625
    )

    np.testing.assert_allclose(
        result[:2],
        [0.10, 0.30]
    )


def test_ties():
    result = risk_metrics(
        [-0.40, -0.10, -0.10, 0],
        0.5
    )

    np.testing.assert_allclose(
        result[:2],
        [0.10, 0.25]
    )


def test_small_sample():
    result = risk_metrics([0.10, -0.20])

    np.testing.assert_allclose(
        result[:2],
        [0.20, 0.20]
    )


def test_positive_returns():
    result = risk_metrics(
        [0.01, 0.05],
        target=0.03
    )

    np.testing.assert_allclose(
        result,
        [-0.01, -0.01, 0.02 / np.sqrt(2)]
    )


def test_invalid_data():
    for values in ([], [[1]], [np.nan], [np.inf]):
        with np.testing.assert_raises(ValueError):
            risk_metrics(values)


def test_invalid_settings():
    for level, target in [
        (0, 0),
        (1, 0),
        (0.95, np.nan)
    ]:
        with np.testing.assert_raises(ValueError):
            risk_metrics([0.1], level, target)
