import csv
from tempfile import TemporaryDirectory

from experiments import export_study


def test_export_structure():
    with TemporaryDirectory() as folder:
        path = export_study(
            folder,
            (64, 256),
            repeats=5
        )

        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 6

        assert {
            (int(r["outcomes"]), r["method"])
            for r in rows
        } == {
            (n, m)
            for n in (64, 256)
            for m in (
                "ordinary",
                "antithetic",
                "control"
            )
        }

        assert all(float(r["rmse"]) > 0 for r in rows)


def test_repeatable_export():
    with TemporaryDirectory() as folder:
        first = export_study(
            folder,
            (64,),
            repeats=5
        ).read_bytes()

        assert first == export_study(
            folder,
            (64,),
            repeats=5
        ).read_bytes()
