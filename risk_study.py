"""Compare terminal losses and monthly drawdowns under GBM."""

import csv
from pathlib import Path

import numpy as np

from drawdown import maximum_drawdown
from gbm import gbm_paths
from risk import risk_metrics


def summarize(paths):
    """Calculate terminal risk and path-dependent drawdown metrics."""

    returns = paths[:, -1] / paths[:, 0] - 1

    dd = maximum_drawdown(paths)

    return (
        *risk_metrics(returns, confidence=0.95),
        np.mean(returns < 0),
        dd.mean(),
        np.quantile(dd, 0.95)
    )


def export_risk(folder, count=20000, seed=42):
    """Generate the risk and drawdown research dataset."""

    output = Path(folder) / "risk_drawdown.csv"

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    for years in (1, 3, 5):
        for vol in (0.1, 0.2, 0.3, 0.4):

            paths = gbm_paths(
                100,
                0.07,
                vol,
                years,
                count,
                seed=seed,
                steps_per_year=12
            )

            rows.append([
                100,
                0.07,
                vol,
                years,
                12,
                count,
                seed,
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
    print(export_risk("results/data"))
