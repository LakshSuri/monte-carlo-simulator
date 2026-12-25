"""Visualize correlation and mean-reversion experiments."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

DATA = Path("results/data")
OUTPUT = Path("results/figures")

COLORS = ["#2563EB", "#059669", "#D97706", "#7C3AED"]


def read_data(filename):
    with (DATA / filename).open(
        encoding="utf-8",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def create_chart(title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(10, 6))

    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    ax.set_title(
        title,
        fontsize=17,
        fontweight="bold",
        loc="left",
        pad=18,
        color="#0F172A"
    )

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    ax.grid(
        True,
        color="#CBD5E1",
        linewidth=0.8,
        alpha=0.7
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return fig, ax


def save_chart(fig, ax, filename):
    OUTPUT.mkdir(parents=True, exist_ok=True)

    ax.legend(
        frameon=False,
        fontsize=9,
        ncol=2
    )

    fig.tight_layout()

    path = OUTPUT / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return path


def correlation_chart(rows):
    fig, ax = create_chart(
        "Portfolio Volatility and Asset Correlation",
        "Target log-return correlation",
        "Portfolio return standard deviation"
    )

    rows = sorted(
        rows,
        key=lambda r: float(r["target_log_corr"])
    )

    x = [float(r["target_log_corr"]) for r in rows]

    ax.plot(
        x,
        [float(r["exact_sd"]) for r in rows],
        color="#2563EB",
        linewidth=2.5,
        label="Analytical benchmark"
    )

    ax.scatter(
        x,
        [float(r["sample_sd"]) for r in rows],
        color="#D97706",
        edgecolors="white",
        linewidths=1.2,
        s=95,
        zorder=4,
        label="Monte Carlo estimate"
    )

    ax.set_xticks(x)
    ax.set_xlim(-1, 1)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1))

    return save_chart(fig, ax, "correlation.png")


def ou_chart(rows, statistic):
    if statistic not in ("mean", "var"):
        raise ValueError("Unknown statistic")

    is_mean = statistic == "mean"

    title = (
        "Mean Reversion Across Adjustment Speeds"
        if is_mean
        else "Variance Convergence Across Adjustment Speeds"
    )

    ylabel = (
        "Expected process value"
        if is_mean
        else "Process variance"
    )

    fig, ax = create_chart(
        title,
        "Time (years)",
        ylabel
    )

    for speed, color in zip(
        (0.25, 0.5, 1, 2),
        COLORS
    ):
        subset = sorted(
            [
                r for r in rows
                if float(r["speed"]) == speed
            ],
            key=lambda r: int(r["month"])
        )

        x = [int(r["month"]) / 12 for r in subset]

        exact = [
            float(r[f"exact_{statistic}"])
            for r in subset
        ]

        sample = [
            float(r[f"sample_{statistic}"])
            for r in subset
        ]

        ax.plot(
            x,
            exact,
            color=color,
            linewidth=2.2,
            label=f"κ = {speed:g} theoretical"
        )

        ax.scatter(
            x[::4],
            sample[::4],
            color=color,
            edgecolors="white",
            linewidths=0.6,
            s=32,
            zorder=4,
            label=f"κ = {speed:g} simulated"
        )

    if is_mean:
        ax.axhline(
            float(rows[0]["level"]),
            color="#64748B",
            linestyle=":",
            linewidth=1.5,
            label="Long-run mean"
        )
    else:
        ax.set_ylim(bottom=0)

    ax.set_xlim(0, 5)

    filename = (
        "mean_reversion.png"
        if is_mean
        else "variance_convergence.png"
    )

    return save_chart(fig, ax, filename)


def generate_figures():
    correlation = read_data("correlation.csv")
    ou = read_data("mean_reversion.csv")

    return [
        correlation_chart(correlation),
        ou_chart(ou, "mean"),
        ou_chart(ou, "var")
    ]


if __name__ == "__main__":
    for path in generate_figures():
        print(path)
