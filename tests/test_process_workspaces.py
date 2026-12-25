from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from process_workspaces import portfolio_sd, ou_moments


ROOT = Path(__file__).resolve().parents[1]


def workspace(name):
    app = AppTest.from_file(
        str(ROOT / "app.py"),
        default_timeout=30
    )

    app.run()
    app.sidebar.radio[0].set_value(name).run()

    assert not app.exception

    return app


def test_correlation_workspace():
    app = workspace("Multi-Asset Correlation")

    assert app.title[0].value == "Multi-Asset Correlation"
    assert len(app.metric) == 4


def test_negative_correlation():
    app = workspace("Multi-Asset Correlation")

    app.slider(key="corr_rho").set_value(-0.8).run()

    assert not app.exception
    assert float(app.metric[0].value) < -0.75


def test_single_asset_weight():
    app = workspace("Multi-Asset Correlation")

    app.slider(key="corr_weight").set_value(100).run()

    assert not app.exception


def test_independent_portfolio():
    result = portfolio_sd(0.07, 0.2, 0, 0.5)

    expected = (
        1.07 * np.sqrt(np.expm1(0.04) / 2)
    )

    np.testing.assert_allclose(result, expected)


def test_portfolio_endpoints():
    expected = 1.07 * np.sqrt(np.expm1(0.04))

    for weight in (0, 1):
        np.testing.assert_allclose(
            portfolio_sd(0.07, 0.2, 0.5, weight),
            expected
        )


def test_ou_workspace():
    app = workspace("Mean Reversion")

    assert app.title[0].value == "Mean Reversion"
    assert len(app.metric) == 6


def test_zero_speed():
    app = workspace("Mean Reversion")

    app.slider(key="ou_speed").set_value(0.0).run()

    assert not app.exception
    assert app.metric[0].value == "∞"


def test_zero_diffusion():
    app = workspace("Mean Reversion")

    app.slider(key="ou_sigma").set_value(0.0).run()

    assert not app.exception


def test_variance_selection():
    app = workspace("Mean Reversion")

    app.radio(key="ou_statistic").set_value(
        "Variance"
    ).run()

    assert not app.exception


def test_ou_exact_moments():
    mean, variance = ou_moments(
        3, 1, 1, 0.5, np.array([0, 1])
    )

    np.testing.assert_allclose(
        mean,
        [3, 1 + 2 * np.exp(-1)]
    )

    np.testing.assert_allclose(
        variance,
        [0, 0.125 * (1 - np.exp(-2))]
    )


def test_ou_zero_speed_moments():
    mean, variance = ou_moments(
        3, 1, 0, 0.5, np.array([0, 1, 2])
    )

    np.testing.assert_allclose(mean, [3, 3, 3])
    np.testing.assert_allclose(
        variance, [0, 0.25, 0.5]
    )
