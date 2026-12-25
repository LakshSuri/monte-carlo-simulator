"""Compare monthly OU simulations with exact moments."""

import csv
import math
from pathlib import Path

from ou import ou_paths


def export_ou(folder, count=20000, seed=42):
    """Generate the mean-reversion research dataset."""

    if type(count) is not int or count < 2:
        raise ValueError("Use at least two paths")

    output = Path(folder) / "mean_reversion.csv"

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    start, level, sigma = 3.0, 1.0, 0.5

    rows = []

    for speed in (0.25, 0.5, 1.0, 2.0):

        paths = ou_paths(
            start,
            level,
            speed,
            sigma,
            5,
            count,
            seed=seed,
            steps_per_year=12
        )

        for month, values in enumerate(paths.T):
            t = month / 12

            mean = (
                level
                + (start - level)
                * math.exp(-speed * t)
            )

            var = (
                -sigma**2
                * math.expm1(-2 * speed * t)
                / (2 * speed)
            )

            rows.append([
                start,
                level,
                sigma,
                speed,
                count,
                seed,
                month,
                math.log(2) / speed,
                values.mean(),
                mean,
                values.var(ddof=1),
                var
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
            "start",
            "level",
            "sigma",
            "speed",
            "count",
            "seed",
            "month",
            "half_life_years",
            "sample_mean",
            "exact_mean",
            "sample_var",
            "exact_var"
        ])

        writer.writerows(rows)

    return output


if __name__ == "__main__":
    print(export_ou("results/data"))
