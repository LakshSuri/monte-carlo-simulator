"""One-year sensitivity to jump frequency and mean log jump size."""

import csv
from pathlib import Path

from jump_diffusion import jump_paths
from risk_study import summarize


def export_jumps(folder, count=20000, seed=42):
    """Generate the jump-diffusion sensitivity dataset."""

    output = Path(folder) / "jump_sensitivity.csv"

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    scenarios = [(0, 0, 0)]

    scenarios.extend(
        (rate, mu, 0.15)
        for rate in (0.5, 1, 2)
        for mu in (-0.05, -0.10, -0.20)
    )

    rows = []

    for rate, mu, std in scenarios:

        paths = jump_paths(
            100,
            0.07,
            0.2,
            1,
            count,
            seed=seed,
            intensity=rate,
            jump_mean=mu,
            jump_std=std,
            steps_per_year=12
        )

        rows.append([
            100,
            0.07,
            0.2,
            1,
            12,
            count,
            seed,
            rate,
            mu,
            std,
            paths[:, -1].mean(),
            *summarize(paths)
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
            "annual_return",
            "volatility",
            "years",
            "steps_per_year",
            "count",
            "seed",
            "intensity",
            "jump_mean",
            "jump_std",
            "mean_end",
            "var95",
            "cvar95",
            "downside_deviation",
            "loss_probability",
            "mean_max_dd",
            "p95_max_dd"
        ])

        writer.writerows(rows)

    return output


if __name__ == "__main__":
    print(export_jumps("results/data"))
