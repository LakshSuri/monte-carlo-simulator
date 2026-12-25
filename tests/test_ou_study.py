import csv
from tempfile import TemporaryDirectory

from ou_study import export_ou


def read_rows(count=100):
    with TemporaryDirectory() as folder:
        path = export_ou(
            folder,
            count=count
        )

        with path.open(
            newline="",
            encoding="utf-8"
        ) as f:
            return list(csv.DictReader(f))


def test_ou_grid():
    rows = read_rows()

    assert len(rows) == 244

    assert {
        (float(r["speed"]), int(r["month"]))
        for r in rows
    } == {
        (k, m)
        for k in (0.25, 0.5, 1, 2)
        for m in range(61)
    }


def test_ou_initial_state():
    for r in read_rows():
        if r["month"] == "0":
            assert (
                float(r["sample_mean"])
                == float(r["exact_mean"])
                == 3
            )

            assert (
                float(r["sample_var"])
                == float(r["exact_var"])
                == 0
            )


def test_ou_accuracy():
    for r in read_rows(20000):
        assert abs(
            float(r["sample_mean"])
            - float(r["exact_mean"])
        ) < 0.025

        assert abs(
            float(r["sample_var"])
            - float(r["exact_var"])
        ) < 0.025


def test_ou_repeatable():
    assert read_rows() == read_rows()
