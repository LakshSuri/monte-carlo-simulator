"""One-year buy-and-hold returns with equal initial weights."""

import csv
from pathlib import Path

import numpy as np

from multi_asset import multi_paths


def export_correlation(folder, count=50000, seed=42):
    """Generate the multi-asset correlation research dataset."""

    if type(count) is not int or count < 3:
        raise ValueError("Use at least three paths")

    output = Path(folder) / "correlation.csv"

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    rate, vol = 0.07, 0.2

    for rho in (-0.9, -0.5, 0, 0.5, 0.9):

        paths = multi_paths(
            [100, 100],
            [rate, rate],
            [vol, vol],
            [[1, rho], [rho, 1]],
            1,
            count,
            seed=seed,
            steps_per_year=1
        )

        growth = paths[:, -1] / paths[:, 0]

        observed = np.corrcoef(
            np.log(growth).T
        )[0, 1]

        returns = growth.mean(axis=1) - 1

        # Exact lognormal variance and covariance factors.
        variance = np.expm1(vol**2)
        covariance = np.expm1(rho * vol**2)

        exact = (1 + rate) * np.sqrt(
            (variance + covariance) / 2
        )

        rows.append([
            count,
            seed,
            rate,
            vol,
            rho,
            observed,
            returns.mean(),
            returns.std(ddof=1),
            exact
        ])

    with output.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(
            f,
            lineterminator="\n"
        )

        writer.writerow([
            "count",
            "seed",
            "rate",
            "vol",
            "target_log_corr",
            "sample_log_corr",
            "mean_return",
            "sample_sd",
            "exact_sd"
        ])

        writer.writerows(rows)

    return output


if __name__ == "__main__":
    print(export_correlation("results/data"))
