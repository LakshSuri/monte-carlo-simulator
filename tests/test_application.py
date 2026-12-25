from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def load_app():
    app = AppTest.from_file(
        str(ROOT / "app.py"),
        default_timeout=30
    )
    app.run()
    return app


def test_overview():
    app = load_app()

    assert not app.exception
    assert app.title[0].value == (
        "Monte Carlo Research Laboratory"
    )


def test_simulation_workspace():
    app = load_app()

    app.sidebar.radio[0].set_value(
        "Monte Carlo Simulation"
    ).run()

    assert not app.exception
    assert app.title[0].value == "Monte Carlo Simulation"


def test_overview_metrics():
    app = load_app()

    assert len(app.metric) >= 4


def test_simulation_parameters():
    app = load_app()

    app.sidebar.radio[0].set_value(
        "Monte Carlo Simulation"
    ).run()

    assert not app.exception
    assert len(app.slider) >= 3
    assert len(app.number_input) >= 2


def test_navigation():
    app = load_app()

    app.sidebar.radio[0].set_value(
        "Monte Carlo Simulation"
    ).run()

    app.sidebar.radio[0].set_value(
        "Overview"
    ).run()

    assert not app.exception
    assert app.title[0].value == (
        "Monte Carlo Research Laboratory"
    )


def test_branding_assets():
    for filename in [
        "assets/logo.svg",
        "static/laboratory.css",
        "static/barlow-condensed.woff2",
        "static/barlow-condensed-LICENSE.txt",
        ".streamlit/config.toml"
    ]:
        path = ROOT / filename

        assert path.is_file()
        assert path.stat().st_size > 0
