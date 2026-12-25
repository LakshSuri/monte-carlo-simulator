import csv
import math
from tempfile import TemporaryDirectory

from efficiency_study import export_efficiency
from experiments import export_study


def read_rows(export):
    with TemporaryDirectory() as folder:
        path = export(
            folder,
            (64, 256),
            repeats=5
        )

        with path.open(
            newline="",
            encoding="utf-8"
        ) as f:
            return list(csv.DictReader(f))


def test_matching_accuracy():
    expected = read_rows(export_study)
    actual = read_rows(export_efficiency)

    assert len(actual) == len(expected) == 6

    for a, b in zip(actual, expected):
        assert all(
            a[k] == b[k]
            for k in b
            if k != "rmse"
        )

        assert math.isclose(
            float(a["rmse"]),
            float(b["rmse"])
        )


def test_timing_score():
    for row in read_rows(export_efficiency):
        ms = float(row["median_ms"])

        assert math.isfinite(ms) and ms >= 0

        assert math.isclose(
            float(row["mse_ms"]),
            float(row["rmse"])**2 * ms
        )
