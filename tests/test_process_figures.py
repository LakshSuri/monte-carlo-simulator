from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.image as mpimg
import numpy as np

import process_figures as charts


def test_process_figure_generation():
    with TemporaryDirectory() as folder:
        with patch.object(charts, "OUTPUT", Path(folder)):
            paths = charts.generate_figures()

            assert len(paths) == 3

            assert {p.name for p in paths} == {
                "correlation.png",
                "mean_reversion.png",
                "variance_convergence.png"
            }

            for path in paths:
                assert path.exists()
                assert path.stat().st_size > 10000

                image = mpimg.imread(path)

                assert image.ndim == 3
                assert image.shape[0] > 1000
                assert image.shape[1] > 1000
                assert np.std(image) > 0.01


def test_correlation_dataset():
    rows = charts.read_data("correlation.csv")

    assert len(rows) == 5

    for row in rows:
        assert abs(
            float(row["sample_sd"])
            - float(row["exact_sd"])
        ) < 0.005


def test_mean_reversion_dataset():
    rows = charts.read_data("mean_reversion.csv")

    assert len(rows) == 244

    assert {
        float(r["speed"]) for r in rows
    } == {0.25, 0.5, 1, 2}


def test_process_variance():
    rows = charts.read_data("mean_reversion.csv")

    for row in rows:
        assert float(row["sample_var"]) >= 0
        assert float(row["exact_var"]) >= 0


def test_invalid_statistic():
    with np.testing.assert_raises(ValueError):
        charts.ou_chart([], "invalid")
