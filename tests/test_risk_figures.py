from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.image as mpimg
import numpy as np

import risk_figures as charts


def test_risk_figure_generation():
    with TemporaryDirectory() as folder:
        with patch.object(charts, "OUTPUT", Path(folder)):
            paths = charts.generate_figures()

            assert len(paths) == 3

            assert {p.name for p in paths} == {
                "tail_risk.png",
                "drawdown.png",
                "jump_sensitivity.png"
            }

            for path in paths:
                assert path.exists()
                assert path.stat().st_size > 10000

                image = mpimg.imread(path)

                assert image.ndim == 3
                assert image.shape[0] > 1000
                assert image.shape[1] > 1000
                assert np.std(image) > 0.01


def test_risk_grid():
    rows = charts.read_data("risk_drawdown.csv")

    assert len(rows) == 12

    assert {
        (int(r["years"]), float(r["volatility"]))
        for r in rows
    } == {
        (year, vol)
        for year in (1, 3, 5)
        for vol in (0.1, 0.2, 0.3, 0.4)
    }


def test_jump_baseline():
    rows = charts.read_data("jump_sensitivity.csv")

    assert sum(
        float(r["intensity"]) == 0
        for r in rows
    ) == 1


def test_risk_ordering():
    rows = charts.read_data("risk_drawdown.csv")

    for row in rows:
        assert (
            float(row["cvar95"])
            >= float(row["var95"])
        )

        assert (
            0 <= float(row["mean_max_dd"])
            <= float(row["p95_max_dd"])
            <= 1
        )
