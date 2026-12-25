"""Export timing and accuracy for the convergence study."""

import csv
import platform
from pathlib import Path

import numpy as np

from efficiency import efficiency


def export_efficiency(
    folder,
    counts=(64, 256, 1024, 4096, 16384),
    repeats=100
):
    """Generate the computational efficiency research dataset."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    output = folder / "efficiency.csv"

    args = (100, 0.07, 0.2, 2)
    seed = 42

    env = (
        platform.system(),
        platform.machine(),
        platform.python_version(),
        np.__version__
    )

    rows = []

    for n in counts:
        results = efficiency(
            *args,
            n,
            repeats=repeats,
            seed=seed
        )

        for name, metrics in results.items():
            method = name.removesuffix("_mean")

            rows.append([
                *args,
                seed,
                repeats,
                n,
                method,
                *metrics,
                *env
            ])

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
            "rmse",
            "median_ms",
            "mse_ms",
            "os",
            "arch",
            "python",
            "numpy"
        ])

        writer.writerows(rows)

    return output


if __name__ == "__main__":
    print(export_efficiency("results/data"))
