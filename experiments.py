"""Export a reproducible comparison of terminal mean estimators."""

import csv
from pathlib import Path

from convergence import convergence


def export_study(
    folder,
    counts=(64, 256, 1024, 4096, 16384),
    repeats=100
):
    """Generate the convergence research dataset."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    output = folder / "convergence.csv"

    args = (100, 0.07, 0.2, 2)
    seed = 42

    rows = convergence(
        *args,
        counts,
        repeats=repeats,
        seed=seed
    )

    methods = (
        "ordinary",
        "antithetic",
        "control"
    )

    with output.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(
            f,
            lineterminator="\n"
        )

        writer.writerow([
            "start",
            "annual_return",
            "volatility",
            "years",
            "seed",
            "repeats",
            "outcomes",
            "method",
            "rmse"
        ])

        for count, *errors in rows:
            for method, error in zip(
                methods,
                errors,
                strict=True
            ):
                writer.writerow([
                    *args,
                    seed,
                    repeats,
                    count,
                    method,
                    error
                ])

    return output


if __name__ == "__main__":
    print(export_study("results/data"))
