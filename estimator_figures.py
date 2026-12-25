"""Visualize Monte Carlo estimator accuracy and efficiency."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

DATA = Path("results/data")
OUTPUT = Path("results/figures")

METHODS = {
    "ordinary": ("Ordinary Monte Carlo", "#2563EB", "o"),
    "antithetic": ("Antithetic variates", "#059669", "s"),
    "control": ("Control variates", "#D97706", "^"),
}


def read_data(filename):
    with (DATA / filename).open(
        encoding="utf-8",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def draw_chart(rows, metric, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(10, 6))

    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    for method, settings in METHODS.items():
        label, color, marker = settings

        subset = sorted(
            [
                row for row in rows
                if row["method"] == method
            ],
            key=lambda row: int(row["outcomes"])
        )

        x = [int(row["outcomes"]) for row in subset]
        y = [float(row[metric]) for row in subset]

        ax.plot(
            x,
            y,
            label=label,
            color=color,
            marker=marker,
            markersize=7,
            linewidth=2.2
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")

    ticks = sorted({
        int(row["outcomes"])
        for row in rows
    })

    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{int(x):,}")
    )

    ax.set_title(
        title,
        fontsize=17,
        fontweight="bold",
        loc="left",
        pad=18,
        color="#0F172A"
    )

    ax.set_xlabel("Simulated outcomes", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    ax.grid(
        True,
        which="major",
        color="#CBD5E1",
        linewidth=0.8
    )

    ax.grid(
        True,
        which="minor",
        axis="y",
        alpha=0.15
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        frameon=False,
        fontsize=10
    )

    fig.tight_layout()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return path


def generate_figures():
    convergence = read_data("convergence.csv")
    efficiency = read_data("efficiency.csv")

    return [
        draw_chart(
            convergence,
            "rmse",
            "Monte Carlo Estimator Convergence",
            "Root mean squared error",
            "convergence.png"
        ),
        draw_chart(
            efficiency,
            "median_ms",
            "Computational Runtime",
            "Median runtime (milliseconds)",
            "runtime.png"
        ),
        draw_chart(
            efficiency,
            "mse_ms",
            "Accuracy-Adjusted Computational Cost",
            "Mean squared error × milliseconds",
            "efficiency.png"
        )
    ]


if __name__ == "__main__":
    for path in generate_figures():
        print(path)
