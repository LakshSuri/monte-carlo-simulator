from pathlib import Path

from streamlit.testing.v1 import AppTest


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


def test_variance_workspace():
    app = workspace("Variance Reduction")

    assert app.title[0].value == "Variance Reduction"
    assert len(app.metric) == 3


def test_variance_controls():
    app = workspace("Variance Reduction")

    app.slider[1].set_value(35).run()

    assert not app.exception
    assert len(app.dataframe) >= 1


def test_variance_seed():
    app = workspace("Variance Reduction")

    app.number_input[1].set_value(123).run()

    assert not app.exception


def test_efficiency_workspace():
    app = workspace("Convergence & Efficiency")

    assert app.title[0].value == "Convergence & Efficiency"
    assert len(app.metric) == 6


def test_runtime_selection():
    app = workspace("Convergence & Efficiency")

    app.selectbox[0].set_value("Median runtime").run()

    assert not app.exception


def test_cost_selection():
    app = workspace("Convergence & Efficiency")

    app.selectbox[0].set_value(
        "Accuracy-adjusted cost"
    ).run()

    assert not app.exception


def test_budget_selection():
    app = workspace("Convergence & Efficiency")

    app.select_slider[0].set_value(256).run()

    assert not app.exception
    assert len(app.dataframe) >= 1
