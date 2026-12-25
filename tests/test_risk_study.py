import csv
from tempfile import TemporaryDirectory

import numpy as np

from risk_study import export_risk, summarize


def test_recovery():
    paths = np.array([
        [100, 50, 100],
        [100, 100, 100]
    ])

    np.testing.assert_allclose(
        summarize(paths),
        [0, 0, 0, 0, 0.25, 0.475]
    )


def test_terminal_loss():
    paths = np.array([
        [100, 80],
        [100, 110]
    ])

    np.testing.assert_allclose(
        summarize(paths),
        [
            0.2,
            0.2,
            np.sqrt(0.02),
            0.5,
            0.1,
            0.19
        ]
    )


def test_risk_export():
    with TemporaryDirectory() as folder:
        path = export_risk(
            folder,
            count=200
        )

        first = path.read_bytes()

        assert first == export_risk(
            folder,
            count=200
        ).read_bytes()

        with path.open(
            encoding="utf-8",
            newline=""
        ) as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 12

        for row in rows:
            assert (
                float(row["cvar95"])
                >= float(row["var95"])
            )

            assert (
                0 <= float(row["p95_max_dd"]) <= 1
            )
