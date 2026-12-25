import csv
from tempfile import TemporaryDirectory

import numpy as np

from correlation_study import export_correlation


def read_rows():
    with TemporaryDirectory() as folder:
        path = export_correlation(
            folder,
            count=20000
        )

        with path.open(
            newline="",
            encoding="utf-8"
        ) as f:
            return list(csv.DictReader(f))


def test_correlation_grid():
    rows = read_rows()

    assert [
        float(r["target_log_corr"])
        for r in rows
    ] == [-0.9, -0.5, 0, 0.5, 0.9]

    for r in rows:
        assert abs(
            float(r["sample_log_corr"])
            - float(r["target_log_corr"])
        ) < 0.03

        assert abs(
            float(r["sample_sd"])
            - float(r["exact_sd"])
        ) < 0.005


def test_independent_assets():
    row = read_rows()[2]

    single_sd = 1.07 * np.sqrt(
        np.exp(0.04) - 1
    )

    np.testing.assert_allclose(
        float(row["exact_sd"]),
        single_sd / np.sqrt(2)
    )


def test_repeatable_correlation():
    assert read_rows() == read_rows()
