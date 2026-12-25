from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from risk_workspaces import statistics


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


def test_risk_workspace():
    app = workspace("Tail Risk & Drawdown")

    assert app.title[0].value == "Tail Risk & Drawdown"
    assert len(app.metric) == 6


def test_risk_confidence():
    app = workspace("Tail Risk & Drawdown")

    app.select_slider[0].set_value(99).run()

    assert not app.exception


def test_risk_volatility():
    app = workspace("Tail Risk & Drawdown")

    app.slider[1].set_value(35).run()

    assert not app.exception


def test_jump_workspace():
    app = workspace("Jump-Diffusion")

    assert app.title[0].value == "Jump-Diffusion"
    assert len(app.metric) == 7


def test_zero_jump_intensity():
    app = workspace("Jump-Diffusion")

    app.slider(key="jump_intensity").set_value(0.0).run()

    assert not app.exception
    assert app.metric[1].value == app.metric[2].value


def test_jump_size():
    app = workspace("Jump-Diffusion")

    app.slider(key="jump_mean").set_value(-20).run()

    assert not app.exception


def test_jump_volatility():
    app = workspace("Jump-Diffusion")

    app.slider(key="jump_std").set_value(25).run()

    assert not app.exception


def test_risk_statistics():
    paths = np.array([
        [100.0, 110.0, 90.0],
        [100.0, 80.0, 120.0]
    ])

    results = statistics(paths, 0.95)

    assert results["Loss probability"] == 0.5

    np.testing.assert_allclose(
        results["Mean maximum drawdown"],
        ((1 - 90 / 110) + 0.2) / 2
    )


def test_constant_paths():
    results = statistics(
        np.full((10, 12), 100.0),
        0.95
    )

    assert all(
        value == 0
        for value in results.values()
    )
