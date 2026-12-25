import csv
from tempfile import TemporaryDirectory

import numpy as np

from gbm import gbm_paths
from jump_study import export_jumps
from risk_study import summarize


def read_study():
    with TemporaryDirectory() as folder:
        path = export_jumps(
            folder,
            count=500
        )

        with path.open(
            encoding="utf-8",
            newline=""
        ) as f:
            return list(csv.DictReader(f))


def test_jump_grid():
    rows = read_study()

    assert len(rows) == 10

    assert len({
        (r["intensity"], r["jump_mean"])
        for r in rows
    }) == 10

    assert all(
        float(r["cvar95"]) >= float(r["var95"])
        for r in rows
    )


def test_jump_baseline():
    row = read_study()[0]

    paths = gbm_paths(
        100,
        0.07,
        0.2,
        1,
        500,
        seed=42,
        steps_per_year=12
    )

    keys = [
        "var95",
        "cvar95",
        "downside_deviation",
        "loss_probability",
        "mean_max_dd",
        "p95_max_dd"
    ]

    np.testing.assert_allclose(
        [float(row[k]) for k in keys],
        summarize(paths)
    )


def test_jump_repeatability():
    assert read_study() == read_study()
