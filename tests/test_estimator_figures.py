from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import matplotlib.image as mpimg
import numpy as np

import estimator_figures as charts


def test_figure_generation():
    with TemporaryDirectory() as folder:
        with patch.object(charts, "OUTPUT", Path(folder)):
            paths = charts.generate_figures()

            assert len(paths) == 3

            for path in paths:
                assert path.exists()
                assert path.stat().st_size > 10000

                image = mpimg.imread(path)

                assert image.ndim == 3
                assert image.shape[0] > 1000
                assert image.shape[1] > 1000
                assert np.std(image) > 0.01


def test_dataset_methods():
    rows = charts.read_data("convergence.csv")

    assert {row["method"] for row in rows} == {
        "ordinary",
        "antithetic",
        "control"
    }


def test_positive_log_values():
    rows = charts.read_data("efficiency.csv")

    for row in rows:
        assert float(row["median_ms"]) > 0
        assert float(row["mse_ms"]) > 0
