"""Visualize simulated tail risk and drawdown sensitivity."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

DATA = Path("results/data")
OUTPUT = Path("results/figures")

COLORS = ["#2563EB", "#059669", "#D97706"]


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

    ax.yaxis.set_major_formatter(PercentFormatter(1))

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

    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()

    path = OUTPUT / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return path


def tail_risk(rows):
    fig, ax = create_chart(
        "Tail Risk Across Volatility Levels",
        "Annual volatility",
        "Terminal loss"
    )

    for year, color in zip((1, 3, 5), COLORS):
        subset = sorted(
            [r for r in rows if int(r["years"]) == year],
            key=lambda r: float(r["volatility"])
        )

        x = [float(r["volatility"]) for r in subset]

        for metric, label, style, marker in [
            ("var95", "VaR", "-", "o"),
            ("cvar95", "Expected shortfall", "--", "s")
        ]:
            ax.plot(
                x,
                [float(r[metric]) for r in subset],
                color=color,
                linestyle=style,
                marker=marker,
                linewidth=2.2,
                markersize=6,
                label=f"{year}Y {label} (95%)"
            )

    ax.set_xticks([0.1, 0.2, 0.3, 0.4])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(bottom=0)

    return save_chart(fig, ax, "tail_risk.png")


def drawdown_chart(rows):
    fig, ax = create_chart(
        "Maximum Drawdown Sensitivity",
        "Annual volatility",
        "Maximum drawdown"
    )

    for year, color in zip((1, 3, 5), COLORS):
        subset = sorted(
            [r for r in rows if int(r["years"]) == year],
            key=lambda r: float(r["volatility"])
        )

        x = [float(r["volatility"]) for r in subset]

        for metric, label, style in [
            ("mean_max_dd", "Mean", "-"),
            ("p95_max_dd", "95th percentile", "--")
        ]:
            ax.plot(
                x,
                [float(r[metric]) for r in subset],
                color=color,
                linestyle=style,
                marker="o",
                linewidth=2.2,
                markersize=6,
                label=f"{year}Y {label}"
            )

    ax.set_xticks([0.1, 0.2, 0.3, 0.4])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(bottom=0)

    return save_chart(fig, ax, "drawdown.png")


def jump_chart(rows):
    fig, ax = create_chart(
        "Jump-Diffusion Tail Risk",
        "Expected jumps per year",
        "Expected shortfall (95%)"
    )

    baseline = next(
        r for r in rows
        if float(r["intensity"]) == 0
    )

    for mean, color in zip(
        (-0.05, -0.10, -0.20),
        COLORS
    ):
        subset = sorted(
            [
                r for r in rows
                if float(r["jump_mean"]) == mean
            ],
            key=lambda r: float(r["intensity"])
        )

        subset = [baseline] + subset

        ax.plot(
            [float(r["intensity"]) for r in subset],
            [float(r["cvar95"]) for r in subset],
            color=color,
            marker="o",
            linewidth=2.2,
            markersize=7,
            label=f"Mean log jump = {mean:.0%}"
        )

    ax.set_xticks([0, 0.5, 1, 2])

    ax.axhline(
        float(baseline["cvar95"]),
        color="#64748B",
        linestyle=":",
        linewidth=1.5,
        label="No-jump baseline"
    )

    return save_chart(fig, ax, "jump_sensitivity.png")


def generate_figures():
    risk = read_data("risk_drawdown.csv")
    jumps = read_data("jump_sensitivity.csv")

    return [
        tail_risk(risk),
        drawdown_chart(risk),
        jump_chart(jumps)
    ]


if __name__ == "__main__":
    for path in generate_figures():
        print(path)
